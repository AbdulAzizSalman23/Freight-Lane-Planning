#!/usr/bin/env python3
"""
Freight lane planning: delay predictability audit, ETA intervals, buffers and lane contribution
===============================================================================================

Dataset : "Logistics Operations Database (2022-2024)" by yogape on Kaggle
          (synthetic Class 8 trucking company, 14 CSV tables).

*** SYNTHETIC DATA: every finding describes a SIMULATED trucking operation, not real-world
*** freight performance. Do not present results as real-world evidence.

Questions this script answers
-----------------------------
  1. Is delivery delay predictable at dispatch time?      (audit + threshold/bootstrap sensitivity)
  2. How long will a trip take and how uncertain is that?  (ETA model + split-conformal-style intervals,
                                                            compared with a distance baseline)
  3. How much buffer reaches a target on-time rate?        (quantiles fitted on train, checked on test)
  4. What is the estimated contribution after fuel per     (lane table with CIs, quote model with
     lane and can it be predicted at quote time?            rolling-origin validation, fuel-cost checks)
  5. Can the data be trusted?                              (duplicates, orphans, join losses, ranges,
                                                            dates, fuel, categories, generator checks)

Design rules
------------
* Dispatch-time discipline: model features are limited to information available before dispatch
  (see FEATURE_AVAILABILITY, also written into the report). Encoders are fitted on training rows only.
* Chronological splits by whole dispatch DATES (60/20/20 train/calibration/test): every trip of a date goes to the
  same split and the date ranges are checked not to overlap. Nothing is shuffled.
* Categorical variables are one-hot encoded by a scikit-learn pipeline fitted on training rows only
  (OneHotEncoder(handle_unknown='ignore')), so unseen categories cannot crash or leak.
* The quote model is a genuine pre-dispatch model: its target uses expected fuel (quoted miles / expected MPG)
  and the quoted distance, never realised fuel use or distance. Realised contribution appears only in a
  separate, labelled retrospective view.
* Interval coverage, buffer rates and bootstrap CIs are EMPIRICAL results on one chronological
  test period. No formal guarantee is claimed because the data are time-ordered.
* "Contribution after fuel" = revenue + fuel surcharge + accessorials - fuel cost. It is NOT profit.
* Robustness: bad inputs stop with a clear error (DataError, exit code 2); small samples skip the
  affected analysis with a stated reason; JSON output is standards-compliant (no NaN/Infinity).

Usage
-----
    python freight_lane_planning.py --data-dir ./logistics_data --out ./results
    python freight_lane_planning.py --data-dir ./logistics_data --quick          # fast smoke run
    python freight_lane_planning.py --data-dir ./logistics_data \
        --generator-script ./data_gen.py       # copies the generator's delay/detention lines into the report

Needs: pandas, numpy, scipy, scikit-learn, matplotlib. Required CSVs in --data-dir:
loads, trips, delivery_events, routes, fuel_purchases, facilities.
Optional (referential checks only): drivers, trucks, trailers.
"""
from __future__ import annotations

import argparse
import json
import logging
import math
import sys
import warnings
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from scipy import stats  # noqa: E402
from sklearn.compose import ColumnTransformer  # noqa: E402
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor  # noqa: E402
from sklearn.impute import SimpleImputer  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import accuracy_score, mean_absolute_error, r2_score, roc_auc_score  # noqa: E402
from sklearn.pipeline import Pipeline  # noqa: E402
from sklearn.preprocessing import OneHotEncoder, StandardScaler  # noqa: E402

log = logging.getLogger("freight")

DISCLAIMER = ("SYNTHETIC DATA: these findings describe a simulated trucking operation, "
              "not real-world freight performance.")

# Minimum sample sizes. Below these the affected analysis is skipped with a reason.
MIN_TRIPS = 500          # whole run stops below this
MIN_TRAIN = 200
MIN_CALIB = 100
MIN_TEST = 200
MIN_GROUP = 50           # per coverage / quartile / month group
MIN_LANE_TRIPS = 30

DISPATCH_NUM = ["typical_distance_miles", "base_rate_per_mile", "fuel_surcharge_rate",
                "typical_transit_days", "weight_lbs", "pieces", "month", "dow"]
CATEGORICAL = ["load_type", "booking_type"]
POST_TRIP = ["actual_duration_hours", "idle_time_hours", "del_detention_minutes", "pu_detention_minutes",
             "actual_distance_miles", "average_mpg", "fuel_gallons_used", "pu_delay_h"]
CPM = "contribution_per_quoted_mile"  # RETROSPECTIVE (realised fuel use), descriptive only
ID_VARS = {"route_id", "del_facility_id", "pu_facility_id", "driver_id", "truck_id"}

FEATURE_AVAILABILITY = [
    ("typical_distance_miles, base_rate_per_mile, fuel_surcharge_rate, typical_transit_days", "Quote / booking",
     "Route attributes from the routes table, assumed to be the rate card at booking. Static in this data; "
     "with real data confirm they are not revised after the fact."),
    ("weight_lbs, pieces, load_type, booking_type", "Booking",
     "Load attributes, assumed known when the load is booked."),
    ("month, dow", "Calendar", "Derived from dispatch_date (date only, no time of day)."),
    ("fuel_price_asof", "Dispatch",
     "Trailing 30-day mean of purchases dated before the dispatch day (lagged one day, no back-fill). "
     "Used in the quote model only."),
    ("revenue, fuel_surcharge", "Booking",
     "Booked price, used only to build the quote TARGET (never as features). accessorial_charges are excluded from the "
     "quote target because they are realised after the trip."),
    ("driver_id, truck_id", "Dispatch (assumed)",
     "Used only in association tests and the MPG comparison, never as delay or ETA features."),
    ("scheduled delivery time (sched_hour)", "NOT known at dispatch",
     "See the schedule check in section 6: if the schedule equals pickup + realised duration it carries "
     "post-trip information. Used only descriptively."),
    ("actual_duration_hours, idle_time_hours, detention_minutes, actual_distance_miles, average_mpg, "
     "fuel_gallons_used, pu_delay_h", "After the trip",
     "Used only in the post-trip diagnostic (section 1), and fuel_gallons_used / accessorials only in the "
     "retrospective lane view (section 4b). Never in the quote model."),
]


class DataError(Exception):
    """Input data is missing, malformed or too small to analyse."""


@dataclass
class Config:
    seed: int = 42
    n_boot: int = 1000
    n_perm: int = 1000
    delay_bounds: tuple[float, float] = (-3.0, 6.0)       # theoretical bounds from the public generator
    detention_bounds: tuple[float, float] = (-30.0, 240.0)  # max(0, uniform(lo, hi)) per the generator
    thresholds: tuple[float, ...] = (0.0, 0.5, 1.0, 2.0, 3.0)
    primary_threshold: float = 1.0
    block_days: float = 7.0
    n_folds: int = 5
    alpha: float = 0.10
    generator_script: Path | None = None
    sources: dict = field(default_factory=dict)


REQUIRED = {
    "loads": ["load_id", "route_id", "load_date", "load_type", "weight_lbs", "pieces", "revenue",
              "fuel_surcharge", "accessorial_charges", "booking_type"],
    "trips": ["trip_id", "load_id", "driver_id", "truck_id", "dispatch_date", "actual_distance_miles",
              "actual_duration_hours", "fuel_gallons_used", "average_mpg"],
    "events": ["load_id", "trip_id", "event_type", "facility_id", "scheduled_datetime", "actual_datetime",
               "detention_minutes"],
    "routes": ["route_id", "typical_distance_miles", "base_rate_per_mile", "fuel_surcharge_rate",
               "typical_transit_days"],
    "fuel": ["trip_id", "purchase_date", "gallons", "price_per_gallon"],
    "facilities": ["facility_id", "city"],
}
FILES = {"loads": "loads.csv", "trips": "trips.csv", "events": "delivery_events.csv",
         "routes": "routes.csv", "fuel": "fuel_purchases.csv", "facilities": "facilities.csv"}
DATE_COLS = {"loads": ("load_date",), "trips": ("dispatch_date",),
             "events": ("scheduled_datetime", "actual_datetime"), "fuel": ("purchase_date",)}


# ----------------------------------------------------------------------------
# Generic helpers
# ----------------------------------------------------------------------------
def sanitize(o):
    """Recursively convert to standards-compliant JSON types: NaN/inf become null."""
    if isinstance(o, dict):
        return {str(k): sanitize(v) for k, v in o.items()}
    if isinstance(o, (list, tuple, set)):
        return [sanitize(v) for v in o]
    if isinstance(o, np.ndarray):
        return sanitize(o.tolist())
    if isinstance(o, (bool, np.bool_)):
        return bool(o)
    if isinstance(o, (int, np.integer)):
        return int(o)
    if isinstance(o, (float, np.floating)):
        return float(o) if math.isfinite(o) else None
    if isinstance(o, (pd.Timestamp, pd.Period)):
        return str(o)
    if o is None or isinstance(o, str):
        return o
    return str(o)


def skipped(reason: str) -> dict:
    log.warning("  skipped: %s", reason)
    return {"skipped": reason}


def pct(x) -> str:
    return "n/a" if x is None or not np.isfinite(x) else f"{100 * x:.1f}%"


def num(x, nd=3) -> str:
    if x is None or not np.isfinite(x):
        return "n/a" if x is None or np.isnan(x) else "infinite"
    return f"{x:.{nd}f}"


def safe_auc(y, p):
    """ROC-AUC, or None when it is undefined (one class in y, or non-finite scores)."""
    y, p = np.asarray(y), np.asarray(p, dtype=float)
    if len(y) == 0 or len(np.unique(y)) < 2 or not np.isfinite(p).all():
        return None
    return float(roc_auc_score(y, p))


def reg_metrics(y, p) -> dict:
    y, p = np.asarray(y, float), np.asarray(p, float)
    ok = np.isfinite(y) & np.isfinite(p)
    if ok.sum() < 2:
        return {"mae": None, "rmse": None, "r2": None, "n": int(ok.sum())}
    y, p = y[ok], p[ok]
    r2 = float(r2_score(y, p)) if np.var(y) > 0 else None
    return {"mae": float(mean_absolute_error(y, p)), "rmse": float(np.sqrt(np.mean((y - p) ** 2))),
            "r2": r2, "n": int(ok.sum())}


# ----------------------------------------------------------------------------
# Loading, validation and joining
# ----------------------------------------------------------------------------
def _read(d: Path, key: str) -> pd.DataFrame:
    path = d / FILES[key]
    if not path.exists():
        raise DataError(f"Missing required file: {path}")
    try:
        df = pd.read_csv(path)
    except Exception as e:  # noqa: BLE001
        raise DataError(f"Could not read {path}: {e}") from e
    missing = [c for c in REQUIRED[key] if c not in df.columns]
    if missing:
        raise DataError(f"{FILES[key]} is missing required columns: {missing}")
    if df.empty:
        raise DataError(f"{FILES[key]} has no rows")
    for c in DATE_COLS.get(key, ()):
        # Timestamps in this dataset mix values with and without fractional seconds -> format="mixed"
        df[c] = pd.to_datetime(df[c], format="mixed", errors="coerce")
    return df


def load_tables(d: Path) -> dict[str, pd.DataFrame]:
    return {k: _read(d, k) for k in FILES}


def load_optional_ids(d: Path) -> dict[str, set]:
    """Optional entity tables, used only for referential-integrity checks."""
    out = {}
    for name, col in [("drivers", "driver_id"), ("trucks", "truck_id"), ("trailers", "trailer_id")]:
        p = d / f"{name}.csv"
        if p.exists():
            try:
                s = pd.read_csv(p, usecols=[col])[col]
                out[col] = set(s.dropna().astype(str))
            except Exception:  # noqa: BLE001
                log.warning("Optional file %s exists but has no usable %s column", p.name, col)
    return out


def _merge(left, right, on, name, join_log, validate):
    n_l, n_r = len(left), len(right)
    try:
        out = left.merge(right, on=on, how="inner", validate=validate)
    except pd.errors.MergeError as e:
        raise DataError(f"Join '{name}' violates {validate}: {e}. See data_quality.json (duplicates).") from e
    join_log.append({"join": name, "left_rows": n_l, "right_rows": n_r, "rows_after": len(out),
                     "left_rows_lost": n_l - len(out)})
    return out


def build_trip_table(t: dict[str, pd.DataFrame]) -> tuple[pd.DataFrame, dict]:
    """One row per trip. Record counts are logged before/after every join."""
    ev = t["events"]
    types = set(ev["event_type"].dropna().unique())
    if not {"Pickup", "Delivery"} <= types:
        raise DataError(f"delivery_events.event_type must contain 'Pickup' and 'Delivery', found {sorted(types)}")
    pick = ev[ev.event_type == "Pickup"].drop(columns="event_type").add_prefix("pu_")
    pick = pick.rename(columns={"pu_load_id": "load_id", "pu_trip_id": "trip_id"})
    deliv = ev[ev.event_type == "Delivery"].drop(columns="event_type").add_prefix("del_")
    deliv = deliv.rename(columns={"del_load_id": "load_id", "del_trip_id": "trip_id"})

    jl: list[dict] = []
    df = t["trips"]
    jl.append({"join": "start: trips", "left_rows": len(df), "right_rows": None, "rows_after": len(df),
               "left_rows_lost": 0})
    df = _merge(df, t["loads"], "load_id", "trips -> loads", jl, "one_to_one")
    df = _merge(df, t["routes"], "route_id", "-> routes", jl, "many_to_one")
    df = _merge(df, pick, ["load_id", "trip_id"], "-> pickup events", jl, "one_to_one")
    df = _merge(df, deliv, ["load_id", "trip_id"], "-> delivery events", jl, "one_to_one")

    df["delay_h"] = (df["del_actual_datetime"] - df["del_scheduled_datetime"]).dt.total_seconds() / 3600
    df["pu_delay_h"] = (df["pu_actual_datetime"] - df["pu_scheduled_datetime"]).dt.total_seconds() / 3600

    positive_finite = lambda c: np.isfinite(df[c]) & (df[c] > 0)  # noqa: E731
    checks = {
        "typical_distance_miles": positive_finite("typical_distance_miles"),
        "actual_distance_miles": positive_finite("actual_distance_miles"),
        "actual_duration_hours": positive_finite("actual_duration_hours"),
        "delay_h": np.isfinite(df["delay_h"]),
        "dispatch_date": df["dispatch_date"].notna(),
    }
    valid = np.logical_and.reduce(list(checks.values()))
    info = {"join_log": jl, "n_invalid": int((~valid).sum()),
            "invalid_by_reason": {k: int((~v).sum()) for k, v in checks.items()}}
    df = df[valid].copy()
    if len(df) < MIN_TRIPS:
        raise DataError(f"Only {len(df)} valid trips after joining and cleaning; need at least {MIN_TRIPS}.")

    df["month"] = df["dispatch_date"].dt.month
    df["dow"] = df["dispatch_date"].dt.day_of_week
    df["sched_hour"] = df["del_scheduled_datetime"].dt.hour
    df = df.sort_values(["dispatch_date", "trip_id"], kind="mergesort").reset_index(drop=True)
    return df, info


def add_fuel_price(df: pd.DataFrame, fuel: pd.DataFrame) -> pd.DataFrame:
    """Trailing 30-day mean diesel price, lagged one day so it is known at dispatch.
    No back-fill: trips dispatched before any earlier purchase get NaN and are excluded from section 4."""
    f = fuel.dropna(subset=["purchase_date", "price_per_gallon"])
    f = f[np.isfinite(f["price_per_gallon"]) & (f["price_per_gallon"] > 0)]
    if f.empty:
        df["fuel_price_asof"] = np.nan
        return df
    daily = f.set_index("purchase_date")["price_per_gallon"].resample("D").mean()
    daily = daily.rolling(30, min_periods=1).mean().shift(1)
    df["fuel_price_asof"] = daily.reindex(df["dispatch_date"].dt.normalize()).to_numpy()
    return df


def chrono_split(df: pd.DataFrame, fractions=(0.6, 0.2, 0.2)):
    """Split by whole dispatch DATES (df must be sorted by dispatch_date). All trips of a date go to the same
    split. Raises DataError unless latest train date < first calibration date and latest calibration date <
    first test date."""
    days = df["dispatch_date"].dt.normalize()
    u = np.sort(days.unique())
    if len(u) < 10:
        raise DataError(f"Only {len(u)} distinct dispatch dates; need at least 10 for a date-based split.")
    i1, i2 = int(len(u) * fractions[0]), int(len(u) * (fractions[0] + fractions[1]))
    groups = {"train": u[:i1], "calibration": u[i1:i2], "test": u[i2:]}
    idx = tuple(np.flatnonzero(days.isin(g).to_numpy()) for g in groups.values())
    info: dict = {}
    for (name, g), ix in zip(groups.items(), idx):
        info[name] = {"first_date": str(pd.Timestamp(g[0]).date()), "last_date": str(pd.Timestamp(g[-1]).date()),
                      "n_dates": int(len(g)), "n_trips": int(len(ix))}
    tr, ca, te = groups.values()
    info["ordering_ok"] = bool(tr[-1] < ca[0] and ca[-1] < te[0])
    if not info["ordering_ok"]:
        raise DataError("Date-based split is not strictly chronological.")
    return idx, info


def clean_frame(df: pd.DataFrame, numeric, categorical=()) -> pd.DataFrame:
    """Model inputs: numeric columns with inf -> NaN, categorical columns as strings (NaN -> 'nan')."""
    X = df[list(numeric) + list(categorical)].copy()
    X[list(numeric)] = X[list(numeric)].astype(float).replace([np.inf, -np.inf], np.nan)
    for c in categorical:
        X[c] = X[c].astype(str)
    return X


def make_pipeline_for(estimator, numeric, categorical, scale: bool) -> Pipeline:
    """Preprocessing + estimator in ONE pipeline. Imputer, scaler and OneHotEncoder are all fitted on the rows
    passed to .fit() (the training period); unseen categories encode as all zeros."""
    num_steps = [("impute", SimpleImputer(strategy="median"))] + ([("scale", StandardScaler())] if scale else [])
    pre = ColumnTransformer([
        ("num", Pipeline(num_steps), list(numeric)),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), list(categorical)),
    ], remainder="drop")
    return Pipeline([("prep", pre), ("model", estimator)])


def make_classifiers(seed: int, numeric, categorical) -> dict:
    return {
        "logistic_regression": make_pipeline_for(LogisticRegression(max_iter=2000), numeric, categorical, True),
        "hist_gradient_boosting": make_pipeline_for(
            HistGradientBoostingClassifier(max_iter=150, learning_rate=0.05, random_state=seed),
            numeric, categorical, False),
    }


def make_regressor(seed: int, numeric, categorical, max_iter: int = 200) -> Pipeline:
    return make_pipeline_for(HistGradientBoostingRegressor(max_iter=max_iter, learning_rate=0.05, random_state=seed),
                             numeric, categorical, False)


# ----------------------------------------------------------------------------
# Statistical helpers
# ----------------------------------------------------------------------------
def block_len_from_days(dates: pd.Series, n: int, days: float) -> int:
    """Trips per `days` days, from the actual dispatch frequency of this sample."""
    span = max(1, (dates.max() - dates.min()).days + 1)
    return int(max(1, round(days * n / span)))


def block_bootstrap_auc_ci(y, p, block_len: int, n_boot: int, seed: int, circular: bool = False) -> dict:
    """95% percentile CI for AUC from a moving-block bootstrap.
    Non-circular by default: blocks never wrap from the end of the test period to its start.
    block_len=1 is the ordinary i.i.d. bootstrap. Conditional on this test period only."""
    y, p = np.asarray(y), np.asarray(p, float)
    n = len(y)
    res = {"ci": None, "valid_resamples": 0, "requested": n_boot, "block_len": int(block_len),
           "circular": circular}
    if n < 20 or safe_auc(y, p) is None:
        res["note"] = "interval unavailable: test set too small, single class or non-finite scores"
        return res
    L = int(min(max(1, block_len), n))
    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(n / L))
    offs = np.arange(L)[None, :]
    aucs = []
    for _ in range(n_boot):
        starts = rng.integers(0, n if circular else n - L + 1, n_blocks)[:, None]
        i = ((starts + offs) % n).ravel()[:n] if circular else (starts + offs).ravel()[:n]
        a = safe_auc(y[i], p[i])
        if a is not None:
            aucs.append(a)
    res["valid_resamples"] = len(aucs)
    if len(aucs) < max(20, n_boot // 2):
        res["note"] = "interval unavailable: too few valid resamples"
        return res
    res["ci"] = [float(np.percentile(aucs, 2.5)), float(np.percentile(aucs, 97.5))]
    return res


def association_tests(df: pd.DataFrame, cols, y: np.ndarray, n_perm: int, block_len: int, seed: int) -> dict:
    """Pearson chi-square statistic of delay vs a categorical variable (levels x 2), with two
    permutation p-values:
      * iid: delay labels shuffled at random (assumes exchangeable trips);
      * time_aware: delay series circularly shifted by a random offset (keeps its autocorrelation,
        breaks its alignment with the variable).
    The more conservative (larger) p-value is the one used for significance. Exploratory, all trips."""
    yf = y.astype(float)
    n = len(yf)
    p1 = yf.mean()
    if not 0 < p1 < 1:
        return {"skipped": "delay indicator has a single class; chi-square statistic is undefined"}
    specs, out, extras = [], {}, {}
    for c in cols:
        if c not in df.columns:
            continue
        codes, uniques = pd.factorize(df[c].fillna("__missing__").astype(str))
        k0 = len(uniques)
        counts0 = np.bincount(codes, minlength=k0).astype(float)
        # Levels whose expected count in the rarer class is below 5 are merged into one "other" level
        rare = counts0 * min(p1, 1 - p1) < 5
        extras[c] = (k0, float(counts0[rare].sum() / counts0.sum()))
        if rare.any():
            keep = ~rare
            new_ix = np.cumsum(keep) - 1
            codes = np.where(keep[codes], new_ix[codes], int(keep.sum()))
        k = int(codes.max()) + 1
        if k < 2:
            out[c] = {"skipped": "variable is constant (or all levels too sparse to test)"}
            continue
        counts = np.bincount(codes, minlength=k).astype(float)
        exp1, denom = counts * p1, counts * p1 * (1 - p1)  # denom > 0 because 0 < p1 < 1 and counts >= 1
        obs = float(np.sum((np.bincount(codes, weights=yf, minlength=k) - exp1) ** 2 / denom))
        specs.append((c, codes, k, exp1, denom, obs, float(min(exp1.min(), (counts - exp1).min()))))
    rng = np.random.default_rng(seed)
    lo = min(block_len, n // 4) if n >= 8 else 1
    exceed_iid = np.zeros(len(specs))
    exceed_ts = np.zeros(len(specs))
    stat = lambda codes, k, exp1, denom, yy: np.sum(  # noqa: E731
        (np.bincount(codes, weights=yy, minlength=k) - exp1) ** 2 / denom)
    for _ in range(n_perm):
        y_iid = rng.permutation(yf)
        y_ts = np.roll(yf, int(rng.integers(lo, max(lo + 1, n - lo))))
        for j, (_, codes, k, exp1, denom, obs, _) in enumerate(specs):
            exceed_iid[j] += stat(codes, k, exp1, denom, y_iid) >= obs
            exceed_ts[j] += stat(codes, k, exp1, denom, y_ts) >= obs
    for j, (c, _, k, _, _, _, mn) in enumerate(specs):
        p_iid = float((1 + exceed_iid[j]) / (1 + n_perm))
        p_ts = float((1 + exceed_ts[j]) / (1 + n_perm))
        out[c] = {"p_iid_permutation": p_iid, "p_time_aware_shift": p_ts, "p_used": max(p_iid, p_ts),
                  "levels_original": extras[c][0], "levels_tested": k, "share_of_trips_in_merged_levels": extras[c][1],
                  "min_expected_cell_count": mn,
                  "id_variable": c in ID_VARS}
    return out


def ks_uniform_estimated_endpoints(x, n_sim: int, seed: int):
    """KS test against uniform(min, max) where min and max are ESTIMATED from the same sample. The standard KS
    p-value is invalid then, so the p-value comes from a parametric bootstrap: simulate uniform samples of the same
    size, re-estimate their endpoints, recompute the statistic. Exploratory; it cannot prove uniformity."""
    x = np.asarray(x, float)
    lo, hi = float(x.min()), float(x.max())
    if len(x) < 50 or hi <= lo:
        return None
    stat = float(stats.kstest(x, "uniform", args=(lo, hi - lo)).statistic)
    rng = np.random.default_rng(seed)
    sims = np.empty(n_sim)
    for i in range(n_sim):
        z = rng.uniform(lo, hi, len(x))
        sims[i] = stats.kstest(z, "uniform", args=(z.min(), z.max() - z.min())).statistic
    return {"statistic": stat, "p_value": float((1 + (sims >= stat).sum()) / (1 + n_sim)), "n_sim": int(n_sim),
            "endpoints_h": [lo, hi]}


def autocorrelation(x: np.ndarray, lag: int):
    x = np.asarray(x, float)
    x = x - x.mean()
    denom = float(np.dot(x, x))
    if len(x) <= lag or denom == 0:
        return None
    return float(np.dot(x[:-lag], x[lag:]) / denom)


def extract_generator_evidence(path: Path | None, limit: int = 30):
    """Verbatim lines of the generator script that draw delays, durations, detention, idle time or revenue."""
    if path is None:
        return None
    if not path.exists():
        raise DataError(f"--generator-script not found: {path}")
    keys = ("delay", "detention", "idle", "revenue", "schedul", "duration")
    rows = []
    for i, line in enumerate(path.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
        low = line.lower()
        if ("uniform" in low or "random" in low) and any(k in low for k in keys):
            rows.append({"line": i, "text": line.strip()})
    return rows[:limit]


# ----------------------------------------------------------------------------
# 1. Delay predictability audit
# ----------------------------------------------------------------------------
def eval_classifiers(df: pd.DataFrame, numeric, y: np.ndarray, tr, te, block_len: int, cfg: Config,
                     circular: bool = False) -> tuple[dict, dict]:
    out, preds = {}, {}
    if len(np.unique(y[tr])) < 2:
        return {}, {}
    X = clean_frame(df, numeric, CATEGORICAL)
    for name, model in make_classifiers(cfg.seed, numeric, CATEGORICAL).items():
        model.fit(X.iloc[tr], y[tr])
        p = model.predict_proba(X.iloc[te])[:, 1]
        boot = block_bootstrap_auc_ci(y[te], p, block_len, cfg.n_boot, cfg.seed, circular)
        out[name] = {"accuracy": float(accuracy_score(y[te], (p >= 0.5).astype(int))),
                     "roc_auc": safe_auc(y[te], p), "bootstrap": boot}
        preds[name] = p
    return out, preds


def audit_delay(df: pd.DataFrame, idx, cfg: Config) -> dict:
    tr, ca, te = idx
    if len(tr) < MIN_TRAIN or len(te) < MIN_TEST:
        return skipped(f"need >= {MIN_TRAIN} training and >= {MIN_TEST} test trips")
    d = df["delay_h"].to_numpy()
    lo, hi = cfg.delay_bounds
    thr = cfg.primary_threshold
    y = (d > thr).astype(int)
    L = block_len_from_days(df["dispatch_date"].iloc[te], len(te), cfg.block_days)

    def dist(i):
        return {"n": int(len(i)), "delayed_share": float(y[i].mean()) if len(i) else None}

    majority = int(y[tr].mean() >= 0.5)
    res: dict = {
        "threshold_h": thr,
        "class_distribution": {"train": dist(tr), "calibration": dist(ca), "test": dist(te),
                               "all_trips": dist(np.arange(len(df)))},
        "majority_class_from_training": majority,
        "majority_baseline_test_accuracy": float(accuracy_score(y[te], np.full(len(te), majority))),
        "bootstrap_block_len_trips": L,
        "bootstrap_block_basis": f"about {cfg.block_days:g} days at {len(te) / max(1, (df['dispatch_date'].iloc[te].max() - df['dispatch_date'].iloc[te].min()).days + 1):.0f} trips/day in the test period",
        "settings": {"n_boot": cfg.n_boot, "n_perm": cfg.n_perm},
    }

    # --- Distribution of delay: exploratory ---------------------------------
    dd = {"observed_range_h": [float(d.min()), float(d.max())], "assumed_bounds_h": [lo, hi],
          "within_assumed_bounds": bool(d.min() >= lo - 1e-6 and d.max() <= hi + 1e-6),
          "share_tied_values": float(1 - len(np.unique(d)) / len(d)),
          "share_delayed_if_uniform_on_bounds": float(np.clip((hi - thr) / (hi - lo), 0, 1))}
    if len(d) >= 50:
        ks = stats.kstest(d, "uniform", args=(lo, hi - lo))
        dd["ks_all_trips"] = {"statistic": float(ks.statistic), "p_value": float(ks.pvalue)}
        dd["ks_estimated_endpoints_parametric_bootstrap"] = ks_uniform_estimated_endpoints(
            d, max(100, cfg.n_boot // 2), cfg.seed)
        dd["ks_p_by_time_quarter"] = [float(stats.kstest(b, "uniform", args=(lo, hi - lo)).pvalue)
                                      for b in np.array_split(d, 4) if len(b) >= 50]
    lags = {str(k): autocorrelation(d, k) for k in (1, 10, 100)}
    band = 1.96 / math.sqrt(len(d))
    dd["autocorrelation_by_lag_trips"] = lags
    dd["autocorrelation_95pct_band"] = band
    dd["autocorrelation_outside_band"] = [k for k, v in lags.items() if v is not None and abs(v) > band]
    res["delay_distribution_exploratory"] = dd

    # --- Models: dispatch-only vs deliberately leaky -------------------------
    feature_sets = {"dispatch_time_features": DISPATCH_NUM,
                    "with_post_trip_leaky_features": DISPATCH_NUM + POST_TRIP}
    res["models"] = {}
    for fs, num_cols in feature_sets.items():
        m, _ = eval_classifiers(df, num_cols, y, tr, te, L, cfg)
        for k, v in m.items():
            ci = v["bootstrap"]["ci"]
            v["auc_ci_contains_0.5"] = None if ci is None or v["roc_auc"] is None else bool(ci[0] <= 0.5 <= ci[1])
            res["models"][f"{fs} + {k}"] = v
    aucs = {k: v["roc_auc"] for k, v in res["models"].items() if v["roc_auc"] is not None}
    for tag, prefix in [("best_auc_with_post_trip_features", "with_post_trip_leaky_features")]:
        vals = [v for k, v in aucs.items() if k.startswith(prefix)]
        res[tag] = max(vals) if vals else None
    # Model selection uses the calibration period only; the test AUC of the selected model is then
    # reported once. (Earlier versions chose the model by test AUC, which is not independent.)
    cal_aucs: dict = {}
    if len(ca) >= MIN_CALIB and len(np.unique(y[tr])) == 2 and len(np.unique(y[ca])) == 2:
        Xc = clean_frame(df, DISPATCH_NUM, CATEGORICAL)
        for name, model in make_classifiers(cfg.seed, DISPATCH_NUM, CATEGORICAL).items():
            model.fit(Xc.iloc[tr], y[tr])
            a_cal = safe_auc(y[ca], model.predict_proba(Xc.iloc[ca])[:, 1])
            if a_cal is not None:
                cal_aucs[f"dispatch_time_features + {name}"] = a_cal
    res["calibration_auc_dispatch_models"] = cal_aucs
    dispatch_test = {k: v for k, v in aucs.items() if k.startswith("dispatch_time_features")}
    if cal_aucs:
        selected = max(cal_aucs, key=cal_aucs.get)
        res["model_selection_basis"] = "calibration-period ROC-AUC"
    elif dispatch_test:
        selected = sorted(dispatch_test)[0]
        res["model_selection_basis"] = "first model by name (calibration AUC unavailable)"
    else:
        selected = None
        res["model_selection_basis"] = None
    res["selected_dispatch_model"] = selected
    res["best_dispatch_model"] = selected  # kept for older readers of results.json
    res["best_auc_dispatch_features_only"] = dispatch_test.get(selected) if selected else None

    # --- Sensitivity to the delay threshold (dispatch features only) ---------
    sens = []
    for t_h in cfg.thresholds:
        yt = (d > t_h).astype(int)
        m, _ = eval_classifiers(df, DISPATCH_NUM, yt, tr, te, L, cfg)
        sens.append({"threshold_h": t_h, "train_delayed_share": float(yt[tr].mean()),
                     "test_delayed_share": float(yt[te].mean()), "models": m})
    res["threshold_sensitivity"] = sens

    # --- Sensitivity of the AUC CI to the bootstrap design -------------------
    hgb, Xd_te = None, None
    if len(np.unique(y[tr])) == 2:
        Xd = clean_frame(df, DISPATCH_NUM, CATEGORICAL)
        hgb = make_classifiers(cfg.seed, DISPATCH_NUM, CATEGORICAL)["hist_gradient_boosting"].fit(Xd.iloc[tr], y[tr])
        Xd_te = Xd.iloc[te]
    rows = []
    if hgb is not None:
        p = hgb.predict_proba(Xd_te)[:, 1]
        for label, bl in [("1 (i.i.d.)", 1), (f"{max(1, L // 2)} (~half)", max(1, L // 2)),
                          (f"{L} (primary)", L), (f"{2 * L} (double)", 2 * L)]:
            for circ in (False, True):
                b = block_bootstrap_auc_ci(y[te], p, bl, cfg.n_boot, cfg.seed, circ)
                width = None if b["ci"] is None else b["ci"][1] - b["ci"][0]
                rows.append({"block_len": label, "circular": circ, "ci": b["ci"], "width": width,
                             "valid_resamples": b["valid_resamples"]})
    res["bootstrap_sensitivity_hist_gradient_boosting"] = rows

    # --- Exploratory associations on all trips -------------------------------
    cat_cols = ["route_id", "del_facility_id", "pu_facility_id", "driver_id", "truck_id",
                "load_type", "booking_type", "dow", "month", "sched_hour"]
    perm = association_tests(df, cat_cols, y, cfg.n_perm, L, cfg.seed)
    res["categorical_association_tests"] = perm
    if "skipped" not in perm:
        tested = {k: v for k, v in perm.items() if "p_used" in v}
        res["bonferroni_threshold_categorical"] = 0.05 / max(1, len(tested))
        res["significant_categorical_after_bonferroni"] = [
            k for k, v in tested.items() if v["p_used"] < 0.05 / max(1, len(tested))]

    sp = {}
    for c in DISPATCH_NUM + POST_TRIP:
        if c not in df.columns:
            continue
        v = df[c].to_numpy(float)
        ok = np.isfinite(v) & np.isfinite(d)
        if ok.sum() >= 50 and np.nanstd(v[ok]) > 0:
            r, pv = stats.spearmanr(v[ok], d[ok])
            if np.isfinite(r):
                sp[c] = {"rho": float(r), "p_value": float(pv), "n": int(ok.sum())}
    res["spearman_with_delay"] = sp
    if sp:
        best = max(sp, key=lambda k: abs(sp[k]["rho"]))
        thr_b = 0.05 / len(sp)
        res["spearman_bonferroni_threshold"] = thr_b
        res["strongest_spearman"] = {"variable": best, **sp[best], "survives_bonferroni": bool(sp[best]["p_value"] < thr_b)}
    return res


# ----------------------------------------------------------------------------
# 2. ETA model with split-conformal-style intervals
# ----------------------------------------------------------------------------
def conformal_q(scores: np.ndarray, alpha: float) -> float:
    """Split-conformal quantile of absolute log residuals. If the required order statistic
    exceeds the calibration size the quantile is +infinity (the interval is unbounded)."""
    n = len(scores)
    k = int(math.ceil((n + 1) * (1 - alpha)))
    if n == 0 or k > n:
        return float("inf")
    return float(np.sort(scores)[k - 1])


def interval_stats(actual, pred, q, alpha) -> dict:
    lo, hi = pred * np.exp(-q), pred * np.exp(q)
    covered = (actual >= lo) & (actual <= hi)
    width = hi - lo
    score = width + (2 / alpha) * np.maximum(lo - actual, 0) + (2 / alpha) * np.maximum(actual - hi, 0)
    return {"lower": lo, "upper": hi, "covered": covered, "width": width, "score": score}


def eta_conformal(df: pd.DataFrame, idx, cfg: Config):
    tr, ca, te = idx
    if len(tr) < MIN_TRAIN or len(ca) < MIN_CALIB or len(te) < MIN_TEST:
        return skipped(f"need >= {MIN_TRAIN} train, >= {MIN_CALIB} calibration and >= {MIN_TEST} test trips"), None
    alpha = cfg.alpha
    X = clean_frame(df, DISPATCH_NUM, CATEGORICAL)
    actual = df["actual_duration_hours"].to_numpy(float)
    y_log = np.log(actual)

    hpm = float((df["actual_duration_hours"] / df["typical_distance_miles"]).iloc[tr].median())
    if not (np.isfinite(hpm) and hpm > 0):
        return skipped("baseline hours-per-mile is not positive and finite"), None
    base = (df["typical_distance_miles"] * hpm).to_numpy(float)
    gbm = make_regressor(cfg.seed, DISPATCH_NUM, CATEGORICAL).fit(X.iloc[tr], y_log[tr])
    pred = np.exp(gbm.predict(X))

    out_models = {}
    parts = {}
    for name, p in [("baseline_distance_x_median_speed", base), ("gradient_boosting", pred)]:
        q = conformal_q(np.abs(y_log[ca] - np.log(p[ca])), alpha)
        s_te = interval_stats(actual[te], p[te], q, alpha)
        s_ca = interval_stats(actual[ca], p[ca], q, alpha)
        parts[name] = (q, s_te)
        out_models[name] = {
            "half_width_log": q,
            "calibration_period_coverage_in_sample": float(s_ca["covered"].mean()),
            "test_coverage": float(s_te["covered"].mean()),
            "test_mean_width_h": float(np.mean(s_te["width"])),
            "test_median_relative_width": float(np.median(s_te["width"] / p[te])),
            "test_mean_interval_score": float(np.mean(s_te["score"])),
            "mae_h": float(mean_absolute_error(actual[te], p[te])),
            "r2": float(r2_score(actual[te], p[te])) if np.var(actual[te]) > 0 else None,
        }

    q, s = parts["gradient_boosting"]
    out = df.iloc[te][["typical_distance_miles", "dispatch_date", "load_type"]].copy()
    out["actual"], out["pred"] = actual[te], pred[te]
    out["lower"], out["upper"], out["covered"], out["width"] = s["lower"], s["upper"], s["covered"], s["width"]
    out["month"] = out["dispatch_date"].dt.to_period("M").astype(str)
    out["week"] = out["dispatch_date"].dt.to_period("W").astype(str)

    def grouped(col, min_n=MIN_GROUP):
        g = out.groupby(col, observed=True).agg(n=("covered", "size"), coverage=("covered", "mean"),
                                                mean_width_h=("width", "mean"))
        return [{"group": str(k), "n": int(r.n), "coverage": float(r.coverage), "mean_width_h": float(r.mean_width_h)}
                for k, r in g.iterrows() if r.n >= min_n]

    notes = []
    if len(out) >= 4 * MIN_GROUP:
        out["dist_bucket"] = pd.qcut(out["typical_distance_miles"], 4, duplicates="drop")
    else:
        out["dist_bucket"] = "all"
        notes.append("distance quartiles skipped: test period too small")
    by_month, by_week = grouped("month"), grouped("week")
    wk = np.array([r["coverage"] for r in by_week])
    gbm_m, base_m = out_models["gradient_boosting"], out_models["baseline_distance_x_median_speed"]
    useful = []
    if math.isfinite(gbm_m["half_width_log"]):
        useful.append(f"The 90% interval spans about {num(100 * gbm_m['test_median_relative_width'], 0)}% of the "
                      f"predicted duration (median).")
        ratio = gbm_m["test_mean_interval_score"] / base_m["test_mean_interval_score"]
        useful.append("Compared with the distance-only baseline, the interval score is "
                      f"{num(ratio, 3)}x ({'a meaningful gain' if ratio < 0.95 else 'no meaningful gain'}; lower is better).")
    else:
        useful.append("The calibration set is too small for a finite interval.")
    res = {
        "target_coverage": 1 - alpha,
        "models": out_models,
        "coverage_by_month": by_month,
        "coverage_by_week_summary": {
            "weeks_with_enough_trips": int(len(wk)),
            "min": float(wk.min()) if len(wk) else None,
            "p05": float(np.percentile(wk, 5)) if len(wk) else None,
            "weeks_more_than_5pp_below_target": int((wk < 1 - alpha - 0.05).sum()) if len(wk) else None},
        "coverage_by_distance_quartile": grouped("dist_bucket"),
        "coverage_by_load_type": grouped("load_type"),
        "usefulness": useful, "notes": notes,
        "coverage_note": "Empirical coverage on one chronological test period. No finite-sample guarantee "
                         "is claimed because the data are time-ordered.",
    }
    return res, out


# ----------------------------------------------------------------------------
# 3. Service-level buffers
# ----------------------------------------------------------------------------
def buffer_table(df: pd.DataFrame, idx) -> dict:
    tr, _, te = idx
    if len(tr) < MIN_TRAIN or len(te) < MIN_TEST:
        return skipped("not enough trips for a train/test buffer check")
    levels = [0.80, 0.90, 0.95, 0.99]
    d = df["delay_h"]
    q_train = {lvl: float(max(0.0, d.iloc[tr].quantile(lvl))) for lvl in levels}
    return {
        "buffer_hours_for_target_on_time_rate": {str(k): v for k, v in q_train.items()},
        "empirical_on_time_rate_on_test_period": {str(l): float((d.iloc[te] <= q_train[l]).mean()) for l in levels},
        "descriptive_on_time_rate_by_fixed_buffer_all_trips": {f"{b}h": float((d <= b).mean()) for b in range(7)},
    }


# ----------------------------------------------------------------------------
# 4. Lane contribution after fuel
# ----------------------------------------------------------------------------
def add_contribution(df: pd.DataFrame) -> pd.DataFrame:
    """RETROSPECTIVE realised contribution after fuel per quoted mile. Uses actual fuel used, so it is a
    descriptive outcome, never a quote-time target."""
    df = df.copy()
    gal, price = df["fuel_gallons_used"], df["fuel_price_asof"]
    valid_fuel = np.isfinite(gal) & (gal > 0) & np.isfinite(price) & (price > 0)
    df["revenue_total"] = df["revenue"] + df["fuel_surcharge"] + df["accessorial_charges"].fillna(0)
    df["fuel_cost"] = (gal * price).where(valid_fuel)
    df["contribution"] = df["revenue_total"] - df["fuel_cost"]
    cpm = (df["contribution"] / df["typical_distance_miles"]).replace([np.inf, -np.inf], np.nan)
    df[CPM] = cpm.where(np.isfinite(cpm))
    return df


QUOTE_TARGET_DEFINITION = (
    "expected contribution after fuel per QUOTED mile = (revenue + fuel surcharge) / quoted miles - trailing fuel "
    "price / expected MPG. Expected MPG is the training-period mean. Quoted miles are the route's typical distance. "
    "Accessorial charges are excluded (not known at quote). No realised distance or fuel use is used.")


def quote_target(df: pd.DataFrame, mpg: float) -> pd.Series:
    """Pre-dispatch target built only from quote-time information (expected fuel, quoted distance)."""
    price = df["fuel_price_asof"]
    price = price.where(np.isfinite(price) & (price > 0))
    y = (df["revenue"] + df["fuel_surcharge"]) / df["typical_distance_miles"] - price / mpg
    return y.where(np.isfinite(y))


def quote_predictions(df: pd.DataFrame, train, test, seed: int):
    """Fit and predict the pre-dispatch quote model. Everything learned (encoders, MPG, lane means, model)
    comes from `train` rows only. Returns None when there is not enough usable data."""
    mpg_s = df["average_mpg"].iloc[train]
    mpg_s = mpg_s[np.isfinite(mpg_s) & (mpg_s > 0)]
    if mpg_s.empty:
        return None
    mpg_train = float(mpg_s.mean())
    y = quote_target(df, mpg_train).to_numpy()
    train, test = train[np.isfinite(y[train])], test[np.isfinite(y[test])]
    if len(train) < MIN_TRAIN or len(test) < MIN_TEST:
        return None
    d = df.assign(expected_fuel_cost_per_quoted_mile=df["fuel_price_asof"] / mpg_train)
    numeric = DISPATCH_NUM + ["fuel_price_asof", "expected_fuel_cost_per_quoted_mile"]
    X = clean_frame(d, numeric, CATEGORICAL)
    model = make_regressor(seed, numeric, CATEGORICAL, 150).fit(X.iloc[train], y[train])
    lane_mean = pd.Series(y[train]).groupby(df["route_id"].iloc[train].to_numpy()).mean()
    p_lane = df["route_id"].iloc[test].map(lane_mean).fillna(y[train].mean()).to_numpy()
    return {"y_test": y[test], "mpg_train": mpg_train, "n_train": int(len(train)), "n_test": int(len(test)),
            "preds": {"global_mean": np.full(len(test), y[train].mean()), "lane_mean": p_lane,
                      "gradient_boosting": model.predict(X.iloc[test])}}


def fuel_cost_checks(df: pd.DataFrame, fuel: pd.DataFrame, ok: np.ndarray, idx) -> dict:
    """Is the trailing-average fuel price a defensible approximation, and is a global MPG adequate?"""
    res: dict = {}
    f = fuel[np.isfinite(fuel["price_per_gallon"]) & (fuel["price_per_gallon"] > 0)]
    trip_price = f.groupby("trip_id")["price_per_gallon"].mean()
    tp = df["trip_id"].map(trip_price)
    both = tp.notna() & df["fuel_price_asof"].notna()
    res["share_trips_with_linked_purchase"] = float(tp.notna().mean())
    if both.sum() >= MIN_GROUP:
        diff = tp[both] - df.loc[both, "fuel_price_asof"]
        a_, b_ = tp[both], df.loc[both, "fuel_price_asof"]
        res["trip_linked_vs_trailing_price"] = {
            "n": int(both.sum()),
            "corr": float(np.corrcoef(a_, b_)[0, 1]) if a_.std() > 0 and b_.std() > 0 else None,
            "mean_abs_diff_usd_per_gal": float(diff.abs().mean()),
            "mean_diff_usd_per_gal": float(diff.mean()),
            "contribution_per_mile_mean_diff_usd": float(
                (-(df.loc[both, "fuel_gallons_used"] * diff) / df.loc[both, "typical_distance_miles"]).mean()),
        }
    else:
        res["trip_linked_vs_trailing_price"] = skipped("too few trips with both a linked purchase and a trailing price")
    res["conclusion"] = ("Fuel cost uses a purchase-price PROXY (trailing 30-day average of fleet purchases), not fuel "
                         "purchases matched to each trip, because purchases are not tied to the trip's fuel use in a "
                         "usable way (see section 6).")
    tr, ca, te = (a[ok[a]] for a in idx)
    train = np.concatenate([tr, ca])
    if len(te) >= MIN_TEST and len(train) >= MIN_TRAIN:
        mpg_g = float(df["average_mpg"].iloc[train].mean())
        truck_mpg = df.iloc[train].groupby("truck_id")["average_mpg"].mean()
        mpg_t = df.iloc[te]["truck_id"].map(truck_mpg).fillna(mpg_g).to_numpy()
        price = df["fuel_price_asof"].iloc[te].to_numpy()
        target = (df["fuel_gallons_used"].iloc[te] * df["fuel_price_asof"].iloc[te]
                  / df["typical_distance_miles"].iloc[te]).to_numpy()
        res["mpg_assumption_test"] = {
            "global_training_mean_mpg": mpg_g,
            "mae_fuel_cost_per_quoted_mile_global_mpg": float(np.nanmean(np.abs(target - price / mpg_g))),
            "mae_fuel_cost_per_quoted_mile_truck_mpg": float(np.nanmean(np.abs(target - price / mpg_t))),
            "trucks_with_history": int(truck_mpg.size)}
    else:
        res["mpg_assumption_test"] = skipped("not enough trips")
    return res


def lane_contribution(df: pd.DataFrame, fuel: pd.DataFrame, idx, cfg: Config):
    """Section 4a: pre-dispatch quote model (expected fuel). Section 4b: retrospective lane view (realised fuel).
    Contribution after fuel only (NOT profit)."""
    df = add_contribution(df)
    ok = df[CPM].notna().to_numpy()
    tr, ca, te = idx
    res: dict = {"quote_target_definition": QUOTE_TARGET_DEFINITION,
                 "retrospective_trips_excluded": int((~ok).sum()),
                 "trips_with_no_prior_fuel_price": int(df["fuel_price_asof"].isna().sum())}
    if ok.sum() < MIN_TRIPS:
        return skipped("too few trips with a defined contribution"), None, None
    res["retrospective_mean_contribution_per_quoted_mile"] = float(np.nanmean(df[CPM]))

    # --- 4a. Quote model: single chronological split (train + calibration -> test) ------------------------
    qp = quote_predictions(df, np.concatenate([tr, ca]), te, cfg.seed)
    if qp is None:
        res["quote_model_test"] = skipped("not enough trips with a defined quote target")
    else:
        res["quote_model_test"] = {"mpg_training_mean": qp["mpg_train"], "n_train": qp["n_train"], "n_test": qp["n_test"],
                                   "metrics": {k: reg_metrics(qp["y_test"], p) for k, p in qp["preds"].items()}}

    # --- 4a. Rolling-origin validation, expanding window ---------------------------------------------------
    days = df["dispatch_date"].dt.normalize()
    u = np.sort(days.unique())
    cut = np.linspace(0, len(u), cfg.n_folds + 2).astype(int)  # fold edges fall on whole dispatch dates
    folds = []
    for i in range(1, cfg.n_folds + 1):
        trn = np.flatnonzero(days.isin(u[:cut[i]]).to_numpy())
        tst = np.flatnonzero(days.isin(u[cut[i]:cut[i + 1]]).to_numpy())
        r = quote_predictions(df, trn, tst, cfg.seed)
        if r is None:
            continue
        folds.append({"fold": i, "train_n": r["n_train"], "test_n": r["n_test"],
                      "models": {k: reg_metrics(r["y_test"], p) for k, p in r["preds"].items()}})
    if len(folds) >= 2:
        summary = {}
        for m in folds[0]["models"]:
            maes = np.array([f["models"][m]["mae"] for f in folds], float)
            summary[m] = {"mean_mae": float(maes.mean()), "sd_mae": float(maes.std(ddof=1))}
        res["rolling_origin"] = {"folds": folds, "mae_summary": summary}
    else:
        res["rolling_origin"] = skipped("fewer than two usable folds")

    # --- 4b. Retrospective lane table with uncertainty (all valid trips; descriptive) ----------------------
    v = df[ok]
    g = v.groupby("route_id")[CPM].agg(["mean", "std", "count"])
    g = g[g["count"] >= MIN_LANE_TRIPS].copy()
    if len(g):
        se = g["std"] / np.sqrt(g["count"])
        tcrit = stats.t.ppf(0.975, g["count"] - 1)
        g["ci_low"], g["ci_high"] = g["mean"] - tcrit * se, g["mean"] + tcrit * se
        if "origin_city" in df.columns:
            g = g.join(df.drop_duplicates("route_id").set_index("route_id")[
                ["origin_city", "destination_city", "typical_distance_miles", "base_rate_per_mile"]])
        g = g.sort_values("mean", ascending=False)
        top = g.iloc[0]
        res["lane_ci_summary"] = {
            "lanes_with_enough_trips": int(len(g)),
            "lanes_whose_ci_overlaps_top_lane_ci": int((g["ci_high"] >= top["ci_low"]).sum()) - 1,
            "median_ci_width_usd_per_mile": float((g["ci_high"] - g["ci_low"]).median()),
            "note": "t-based 95% CIs treat trips within a lane as independent; time dependence is not modelled."}
        res["highest_estimated_lanes"] = g.head(5).reset_index().round(3).to_dict("records")
        res["lowest_estimated_lanes"] = g.tail(5).reset_index().round(3).to_dict("records")
    else:
        res["lane_ci_summary"] = skipped(f"no lane has {MIN_LANE_TRIPS}+ valid trips")

    half = len(df) // 2
    g1 = df.iloc[:half].groupby("route_id")[CPM].agg(["mean", "count"])
    g2 = df.iloc[half:].groupby("route_id")[CPM].agg(["mean", "count"])
    lanes = g1.add_suffix("_h1").join(g2.add_suffix("_h2"), how="inner")
    lanes = lanes[(lanes["count_h1"] >= MIN_LANE_TRIPS) & (lanes["count_h2"] >= MIN_LANE_TRIPS)]
    res["lane_count_split_half"] = int(len(lanes))
    if len(lanes) >= 5 and lanes["mean_h1"].nunique() > 1 and lanes["mean_h2"].nunique() > 1:
        rho, p = stats.spearmanr(lanes["mean_h1"], lanes["mean_h2"])
        res["split_half_spearman"], res["split_half_spearman_p"] = float(rho), float(p)
    else:
        res["split_half_spearman"] = None
        res["split_half_note"] = f"Too few lanes (need at least 5 with {MIN_LANE_TRIPS}+ trips in both halves, and variation)."

    res["fuel_cost_checks"] = fuel_cost_checks(df, fuel, ok, idx)
    res["caveat"] = ("Contribution after fuel = revenue + fuel surcharge (+ accessorials in the retrospective view) - fuel "
                     "cost. It is not profit: driver pay, maintenance, insurance and overhead are excluded. Fuel cost is "
                     "estimated with a purchase-price proxy (trailing average), not fuel purchases matched to each trip. "
                     "Values are modelled estimates, not a financial result. Lanes are ranked by estimated contribution "
                     "after fuel, never described as 'most profitable'.")
    return res, lanes, g if len(g) else None


# ----------------------------------------------------------------------------
# 5/6. Data quality
# ----------------------------------------------------------------------------
KEYS = {"loads": "load_id", "trips": "trip_id", "events": "event_id", "fuel": "fuel_purchase_id",
        "routes": "route_id", "facilities": "facility_id"}
NUMERIC = {"loads": ["weight_lbs", "pieces", "revenue", "fuel_surcharge", "accessorial_charges"],
           "trips": ["actual_distance_miles", "actual_duration_hours", "fuel_gallons_used", "average_mpg",
                     "idle_time_hours"],
           "routes": ["typical_distance_miles", "base_rate_per_mile", "fuel_surcharge_rate", "typical_transit_days"],
           "events": ["detention_minutes"], "fuel": ["gallons", "price_per_gallon"]}


def data_quality_raw(t: dict[str, pd.DataFrame], optional: dict[str, set]) -> dict:
    """Checks on the raw tables, run BEFORE joining so problems are reported even if a join fails."""
    q: dict = {"rows": {k: int(len(v)) for k, v in t.items()}}

    dup = {}
    for tab, key in KEYS.items():
        if key in t[tab].columns:
            dup[f"{tab}.{key}"] = int(t[tab][key].duplicated(keep=False).sum())
    ev = t["events"]
    dup["events (trip_id, event_type)"] = int(ev.duplicated(["trip_id", "event_type"], keep=False).sum())
    fcols = [c for c in ("trip_id", "purchase_date", "gallons", "price_per_gallon") if c in t["fuel"].columns]
    dup["fuel exact duplicate rows (trip, date, gallons, price)"] = int(t["fuel"].duplicated(fcols, keep=False).sum())
    q["duplicates_rows_involved"] = dup

    orphans = {}

    def orphan(child, ccol, parent_vals, label):
        s = child[ccol].dropna().astype(str)
        orphans[label] = int((~s.isin(parent_vals)).sum())

    orphan(t["trips"], "load_id", set(t["loads"]["load_id"].astype(str)), "trips.load_id -> loads")
    orphan(t["loads"], "route_id", set(t["routes"]["route_id"].astype(str)), "loads.route_id -> routes")
    orphan(t["events"], "trip_id", set(t["trips"]["trip_id"].astype(str)), "events.trip_id -> trips")
    orphan(t["events"], "load_id", set(t["loads"]["load_id"].astype(str)), "events.load_id -> loads")
    orphan(t["events"], "facility_id", set(t["facilities"]["facility_id"].astype(str)), "events.facility_id -> facilities")
    orphan(t["fuel"], "trip_id", set(t["trips"]["trip_id"].astype(str)), "fuel.trip_id -> trips")
    for col, label in [("driver_id", "trips.driver_id -> drivers"), ("truck_id", "trips.truck_id -> trucks"),
                       ("trailer_id", "trips.trailer_id -> trailers")]:
        if col in optional and col in t["trips"].columns:
            orphan(t["trips"], col, optional[col], label)
        else:
            orphans[label] = None  # reference table not supplied
    q["orphaned_references"] = orphans
    q["orphan_note"] = "None = reference table not supplied, check not run."

    ev_tr = set(ev.loc[ev.event_type == "Pickup", "trip_id"]), set(ev.loc[ev.event_type == "Delivery", "trip_id"])
    trips_ids = set(t["trips"]["trip_id"])
    q["trips_without_pickup_event"] = int(len(trips_ids - ev_tr[0]))
    q["trips_without_delivery_event"] = int(len(trips_ids - ev_tr[1]))

    q["missing_share_by_table"] = {
        tab: {c: float(v) for c, v in df.isna().mean().items() if v > 0} for tab, df in t.items()}
    q["unparsed_dates"] = {f"{tab}.{c}": int(t[tab][c].isna().sum()) for tab, cols in DATE_COLS.items() for c in cols}

    num = {}
    for tab, cols in NUMERIC.items():
        for c in cols:
            if c in t[tab].columns:
                s = pd.to_numeric(t[tab][c], errors="coerce")
                num[f"{tab}.{c}"] = {"non_numeric_or_missing": int(s.isna().sum()),
                                     "infinite": int(np.isinf(s).sum()),
                                     "negative": int((s < 0).sum()), "zero": int((s == 0).sum())}
    q["numeric_validity"] = num
    q["numeric_note"] = "Zero can be legitimate (accessorials, idle time, detention); negative usually is not."

    cat = {}
    for tab, col in [("loads", "load_type"), ("loads", "booking_type"), ("events", "event_type"),
                     ("trips", "trip_status"), ("loads", "load_status")]:
        if col in t[tab].columns:
            s = t[tab][col].dropna().astype(str)
            norm = s.str.strip().str.lower()
            vc = s.value_counts()
            cat[f"{tab}.{col}"] = {
                "levels": {k: int(v) for k, v in vc.head(15).items()},
                "n_levels": int(vc.size),
                "case_or_whitespace_variants": int(s.nunique() - norm.nunique()),
                "levels_under_0.1pct": [k for k, v in vc.items() if v / len(s) < 0.001]}
    q["categories"] = cat

    f = t["fuel"]
    p = pd.to_numeric(f["price_per_gallon"], errors="coerce")
    fq: dict = {"missing_price": int(p.isna().sum()), "price_non_positive": int((p <= 0).sum()),
                "gallons_non_positive": int((pd.to_numeric(f["gallons"], errors="coerce") <= 0).sum())}
    pv = p.dropna()
    if len(pv) > 10:
        med = pv.median()
        mad = (pv - med).abs().median()
        fq["price_range"] = [float(pv.min()), float(pv.max())]
        fq["price_robust_outliers_gt_5_mad"] = int(((pv - med).abs() > 5 * 1.4826 * mad).sum()) if mad > 0 else 0
    q["fuel"] = fq
    return q


def data_quality_joined(df: pd.DataFrame, t: dict[str, pd.DataFrame], info: dict, cfg: Config) -> dict:
    q: dict = {"join_log": info["join_log"], "rows_dropped_invalid": info["n_invalid"],
               "rows_dropped_by_reason": info["invalid_by_reason"]}
    q["constant_columns"] = [c for c in ["load_status", "trip_status"] if c in df.columns and df[c].nunique() == 1]
    q["null_share_driver_truck_trailer"] = {c: float(df[c].isna().mean())
                                            for c in ["driver_id", "truck_id", "trailer_id"] if c in df.columns}

    disp = df["dispatch_date"].dt.normalize()
    viol = lambda m: float(m.mean())  # noqa: E731
    q["date_consistency_violation_share"] = {
        "pickup_actual_after_delivery_actual": viol(df["pu_actual_datetime"] > df["del_actual_datetime"]),
        "pickup_scheduled_after_delivery_scheduled": viol(df["pu_scheduled_datetime"] > df["del_scheduled_datetime"]),
        "delivery_scheduled_before_actual_pickup": viol(df["del_scheduled_datetime"] < df["pu_actual_datetime"]),
        "dispatch_day_after_scheduled_pickup": viol(disp > df["pu_scheduled_datetime"]),
        "dispatch_before_load_date": viol(df["dispatch_date"] < df["load_date"]),
        "note": "dispatch_date and load_date carry no time of day, so same-day comparisons use the date only.",
    }
    bucket = pd.qcut(df["typical_distance_miles"], 4, duplicates="drop")
    q["delivery_before_pickup_share_by_distance_quartile"] = {
        str(k): float(v) for k, v in (df["del_actual_datetime"] < df["pu_actual_datetime"]).groupby(bucket, observed=True).mean().items()}

    # Purchases vs the trips they are linked to
    f = t["fuel"].merge(df[["trip_id", "dispatch_date", "del_actual_datetime"]], on="trip_id", how="inner")
    q["fuel_timing"] = {
        "linked_purchases": int(len(f)),
        "share_trips_with_any_purchase": float(df["trip_id"].isin(t["fuel"]["trip_id"]).mean()),
        "purchases_per_linked_trip": float(len(f) / max(1, f["trip_id"].nunique())),
        "share_purchased_before_dispatch_day": float((f["purchase_date"].dt.normalize() < f["dispatch_date"].dt.normalize()).mean()) if len(f) else None,
        "share_purchased_after_delivery_plus_1d": float((f["purchase_date"] > f["del_actual_datetime"] + pd.Timedelta(days=1)).mean()) if len(f) else None,
    }
    bought = t["fuel"].groupby("trip_id")["gallons"].sum()
    j = df.set_index("trip_id")["fuel_gallons_used"].to_frame().join(bought.rename("purchased"), how="inner")
    q["corr_trip_fuel_vs_purchased_gallons"] = float(j.corr().iloc[0, 1]) if len(j) > 2 else None

    # Observed facts about facilities and the schedule (descriptive)
    fac = t["facilities"].set_index("facility_id")["city"]
    q["delivery_facility_city_differs_from_event_city_share"] = float(
        (df["del_facility_id"].map(fac) != df["del_location_city"]).mean()) if "del_location_city" in df.columns else None
    sched_gap = (df["del_scheduled_datetime"] - df["pu_actual_datetime"]).dt.total_seconds() / 3600
    diff = (sched_gap - df["actual_duration_hours"]).abs()
    q["schedule_vs_realised_duration"] = {"max_abs_difference_hours": float(diff.max()),
                                          "share_within_1_minute": float((diff < 1 / 60).mean())}

    # Generator-based hypotheses: evidence comes from the generator's draw, not from assumptions about real freight
    lo, hi = cfg.detention_bounds
    det = df["del_detention_minutes"].to_numpy(float)
    nz = det[det > 0]
    g: dict = {"basis": "Public generator script: detention = max(0, uniform(lo, hi)) minutes (parameters in Config). "
                        "Verify against the script (--generator-script copies the actual lines into the report).",
               "assumed_bounds": [lo, hi]}
    expect_zero = (-lo) / (hi - lo)
    g["expected_zero_share_range"] = [expect_zero, expect_zero + 1 / (hi - lo)]  # upper end if values are truncated to integers
    g["observed_zero_share"] = float((det == 0).mean())
    g["observed_max_minutes"] = float(det.max())
    vmax = int(hi) - 1
    if len(nz) >= 600 and vmax >= 12:
        sup = np.arange(1, vmax + 1)
        groups = np.array_split(sup, 6)
        obs = np.array([np.isin(np.round(nz), grp).sum() for grp in groups], float)
        exp = np.array([len(grp) for grp in groups], float)
        exp = exp / exp.sum() * obs.sum()
        chi = stats.chisquare(obs, exp)
        g["nonzero_values_uniform_chi2"] = {"statistic": float(chi.statistic), "p_value": float(chi.pvalue),
                                            "bins": 6, "note": "integer minutes on 1.." + str(vmax)}
    q["detention_generator_check"] = g
    return q


# ----------------------------------------------------------------------------
# Figures
# ----------------------------------------------------------------------------
def _tag(fig):
    fig.text(0.99, 0.005, "Synthetic data: simulated trucking operation", ha="right", va="bottom",
             fontsize=7, color="#666666")


def make_figures(df, a, eta_out, e, lanes, buf, split, cfg: Config, out_dir: Path):
    plt.rcParams.update({"figure.dpi": 130, "axes.spines.top": False, "axes.spines.right": False})
    blue, red, green, grey = "#4C72B0", "#C44E52", "#55A868", "#999999"

    # Figure 1: delay. Panels: distribution (all trips), descriptive buffer curve, test AUC by threshold.
    fig, ax = plt.subplots(1, 3, figsize=(14, 3.8))
    ax[0].hist(df["delay_h"], bins=60, color=blue, alpha=0.85, density=True)
    ax[0].axvline(cfg.primary_threshold, color=red, ls="--", label=f"'delayed' > {cfg.primary_threshold:g} h")
    ax[0].set(title="Delay distribution (all trips, descriptive)", xlabel="actual - scheduled delivery (hours)",
              ylabel="density (per hour)")
    ax[0].legend(frameon=False, loc="lower center")
    if "skipped" not in buf:
        xs = np.arange(0, 7)
        fx = buf["descriptive_on_time_rate_by_fixed_buffer_all_trips"]
        ax[1].plot(xs, [fx[f"{b}h"] * 100 for b in xs], marker="o", color=blue)
    ax[1].set(title="On-time rate vs fixed buffer (all trips, descriptive)", xlabel="buffer added to schedule (hours)",
              ylabel="trips on time (%)")
    if "skipped" not in a:
        for k, (name, col) in enumerate([("logistic_regression", green), ("hist_gradient_boosting", blue)]):
            xs, ys, lo_, hi_ = [], [], [], []
            for s_ in a["threshold_sensitivity"]:
                m = s_["models"].get(name)
                if m and m["roc_auc"] is not None and m["bootstrap"]["ci"]:
                    xs.append(s_["threshold_h"] + 0.04 * (k - 0.5)); ys.append(m["roc_auc"])
                    lo_.append(m["roc_auc"] - m["bootstrap"]["ci"][0]); hi_.append(m["bootstrap"]["ci"][1] - m["roc_auc"])
            if xs:
                ax[2].errorbar(xs, ys, yerr=[lo_, hi_], fmt="o", color=col, capsize=3, label=name.replace("_", " "))
        ax[2].axhline(0.5, color=grey, ls="--", label="no skill (0.5)")
        ax[2].set(title="Test AUC by threshold (95% CI)", xlabel="'delayed' threshold (hours late)",
                  ylabel="ROC-AUC (unitless)", ylim=(0.45, 0.65))
        ax[2].legend(frameon=False, fontsize=8)
    fig.tight_layout(); _tag(fig); fig.savefig(out_dir / "fig_delay.png"); plt.close(fig)

    # Figure 2: ETA. Scatter with y = x reference; intervals drawn only for a small random sample of trips.
    if eta_out is not None and "skipped" not in e:
        fig, ax = plt.subplots(1, 3, figsize=(14, 3.8))
        s_ = eta_out.sample(min(1500, len(eta_out)), random_state=cfg.seed)
        hit = s_["covered"].to_numpy()
        ax[0].scatter(s_["pred"][hit], s_["actual"][hit], s=4, color=blue, alpha=0.45, label="inside 90% interval")
        ax[0].scatter(s_["pred"][~hit], s_["actual"][~hit], s=6, color=red, alpha=0.8, label="outside interval")
        sub = s_.sample(min(120, len(s_)), random_state=cfg.seed)
        up = sub["upper"].replace(np.inf, np.nan)
        ax[0].vlines(sub["pred"], sub["lower"], up, color=grey, alpha=0.35, lw=0.8, label="interval (120 sampled trips)")
        lim = [0, float(max(s_["pred"].max(), s_["actual"].max()))]
        ax[0].plot(lim, lim, color="#333333", ls="--", lw=1, label="actual = predicted")
        ax[0].set(title="ETA, test period: actual vs predicted", xlabel="predicted duration (hours)",
                  ylabel="actual duration (hours)")
        ax[0].legend(frameon=False, fontsize=7, loc="upper left")
        mo = e["coverage_by_month"]
        if mo:
            ax[1].plot(range(len(mo)), [m["coverage"] * 100 for m in mo], marker="o", color=blue, label="test months")
            ax[1].axhline(100 * e["target_coverage"], color=red, ls="--", label="target")
            ax[1].set_xticks(range(len(mo)), [m["group"] for m in mo], rotation=45)
            ax[1].set(title="Empirical coverage by month (test period)", xlabel="dispatch month (YYYY-MM)",
                      ylabel="trips inside interval (%)", ylim=(70, 100))
            ax[1].legend(frameon=False)
        names = list(e["models"])
        xs = np.arange(len(names))
        ax[2].bar(xs - 0.2, [100 * e["models"][n]["calibration_period_coverage_in_sample"] for n in names], 0.4,
                  color=grey, label="calibration (in-sample)")
        ax[2].bar(xs + 0.2, [100 * e["models"][n]["test_coverage"] for n in names], 0.4, color=blue, label="test (out-of-sample)")
        ax[2].axhline(100 * e["target_coverage"], color=red, ls="--")
        ax[2].set_xticks(xs, ["distance baseline", "gradient boosting"][:len(names)])
        ax[2].set(title="Coverage: calibration vs test", ylabel="trips inside interval (%)", ylim=(0, 115))
        ax[2].legend(frameon=False, fontsize=8, loc="upper center", ncol=2)
        fig.tight_layout(); _tag(fig); fig.savefig(out_dir / "fig_eta.png"); plt.close(fig)

    # Figure 3: retrospective lane stability (descriptive)
    if lanes is not None and len(lanes):
        fig, ax = plt.subplots(figsize=(5.4, 4.4))
        ax.scatter(lanes["mean_h1"], lanes["mean_h2"], s=16, color=blue)
        lim = [min(lanes["mean_h1"].min(), lanes["mean_h2"].min()), max(lanes["mean_h1"].max(), lanes["mean_h2"].max())]
        ax.plot(lim, lim, color=grey, ls="--")
        ax.set(title="Retrospective lane contribution after fuel:\nfirst vs second half (descriptive)",
               xlabel="first half (USD per quoted mile)", ylabel="second half (USD per quoted mile)")
        fig.tight_layout(); _tag(fig); fig.savefig(out_dir / "fig_lanes.png"); plt.close(fig)


# ----------------------------------------------------------------------------
# Report
# ----------------------------------------------------------------------------
def write_report(R: dict, path: Path):
    a, e, b, l, qr, qj = R["delay_audit"], R["eta"], R["buffers"], R["lanes"], R["dq_raw"], R["dq_joined"]
    L: list[str] = ["# Freight lane planning: results", "", f"> **{DISCLAIMER}**", "",
                    "Auto-generated by `freight_lane_planning.py`. Numbers below come from this run only. "
                    "Association tests are exploratory (all trips); model metrics use the chronological test period only.", ""]
    sp = R["split"]
    L += ["## Data split and how to read the metrics",
          f"- Split by whole dispatch dates (60/20/20): train {sp['train']['first_date']} to {sp['train']['last_date']} "
          f"({sp['train']['n_trips']:,} trips), calibration {sp['calibration']['first_date']} to {sp['calibration']['last_date']} "
          f"({sp['calibration']['n_trips']:,}), test {sp['test']['first_date']} to {sp['test']['last_date']} ({sp['test']['n_trips']:,}). "
          f"Latest train date is before the first calibration date and the latest calibration date is before the first test date: {sp['ordering_ok']}.",
          "- **Out-of-sample:** model metrics, interval coverage, buffer on-time rates and AUC intervals on the test period.",
          "- **In-sample by construction:** calibration-period coverage (the interval quantile is taken from those residuals).",
          "- **Descriptive (all trips, nothing held out):** association tests, correlations, fixed-buffer on-time rates, "
          "lane tables, split-half stability and data-quality statistics.", ""]
    ci_txt = lambda ci: "n/a" if ci is None else f"{ci[0]:.3f} to {ci[1]:.3f}"  # noqa: E731

    # ---- 1
    L += ["## 1. Is delay predictable?"]
    if "skipped" in a:
        L += [f"Skipped: {a['skipped']}"]
    else:
        cd = a["class_distribution"]
        dd = a["delay_distribution_exploratory"]
        L += [
            f"- 'Delayed' = more than {a['threshold_h']:g} h late (a project choice; see threshold sensitivity below).",
            f"- Class distribution (share delayed): train {pct(cd['train']['delayed_share'])} (n={cd['train']['n']:,}), "
            f"calibration {pct(cd['calibration']['delayed_share'])}, test {pct(cd['test']['delayed_share'])} "
            f"(n={cd['test']['n']:,}).",
            f"- Baseline: always predict the training-period majority class ({a['majority_class_from_training']}); "
            f"test accuracy {pct(a['majority_baseline_test_accuracy'])}.",
            f"- Dispatch-time model selected on the calibration period: {a.get('selected_dispatch_model')} "
            f"(basis: {a.get('model_selection_basis')}); its test ROC-AUC is "
            f"{num(a['best_auc_dispatch_features_only'])}, evaluated once. "
            "Models using post-trip information are shown separately as a diagnostic.", "",
            "### Delay distribution (exploratory)"]
        ks = dd.get("ks_all_trips")
        L += [f"- Observed delay range {dd['observed_range_h'][0]:.2f} to {dd['observed_range_h'][1]:.2f} h; "
              f"assumed generator bounds {dd['assumed_bounds_h'][0]:g} to {dd['assumed_bounds_h'][1]:g} h "
              f"(source: public generator script, verify with `--generator-script`); within bounds: {dd['within_assumed_bounds']}. "
              f"A uniform delay on those bounds implies {pct(dd['share_delayed_if_uniform_on_bounds'])} delayed."]
        if ks:
            L += [f"- KS test against uniform on the assumed bounds: statistic {ks['statistic']:.4f}, p = {ks['p_value']:.3f}; "
                  f"p-values by time quarter: {', '.join(f'{p:.2f}' for p in dd['ks_p_by_time_quarter'])}. "
                  f"Exploratory: the test assumes independent, continuous observations; {pct(dd['share_tied_values'])} of values are tied. "
                  "This is a distribution check against assumed bounds; it does not prove how delays were generated."]
        kb = dd.get("ks_estimated_endpoints_parametric_bootstrap")
        if kb:
            L += [f"- If the endpoints are NOT taken from the generator but estimated from these data "
                  f"({kb['endpoints_h'][0]:.2f} to {kb['endpoints_h'][1]:.2f} h), the standard KS p-value is invalid, so a parametric "
                  f"bootstrap ({kb['n_sim']} simulated samples) is used: statistic {kb['statistic']:.4f}, p = {kb['p_value']:.3f}. "
                  "A large p-value means no detectable departure from uniform; it does not prove the delays are uniformly random."]
        ac = dd["autocorrelation_by_lag_trips"]
        L += [f"- Autocorrelation of delay in dispatch order (lags in trips): "
              + ", ".join(f"{k}: {num(v, 4)}" for k, v in ac.items())
              + f" (95% band +/-{dd['autocorrelation_95pct_band']:.4f}; outside band: {dd['autocorrelation_outside_band'] or 'none'}). "
              "Order within a dispatch day follows trip_id, a proxy for time.", "",
              "### Dispatch-time models (operational candidates; out-of-sample, test period)",
              "| Model | Accuracy | ROC-AUC | 95% CI (non-circular block bootstrap) | CI contains 0.5 |", "|---|---|---|---|---|"]
        hdr = ["| Model | Accuracy | ROC-AUC | 95% CI (non-circular block bootstrap) | CI contains 0.5 |", "|---|---|---|---|---|"]
        row = lambda k, v: (f"| {k} | {pct(v['accuracy'])} | {num(v['roc_auc'])} | {ci_txt(v['bootstrap']['ci'])} | "
                            f"{v['auc_ci_contains_0.5']} |")
        L += [row(k, v) for k, v in a["models"].items() if k.startswith("dispatch_time_features")]
        L += ["", "### Diagnostic only: models using post-trip information (NOT available at dispatch)",
              "These columns are only known after the trip. The table shows whether leaking them would help; it is not an "
              "operational model and must not be quoted as predictive performance.", ""] + hdr
        L += [row(k, v) for k, v in a["models"].items() if not k.startswith("dispatch_time_features")]
        L += ["", f"Bootstrap: blocks of {a['bootstrap_block_len_trips']} trips ({a['bootstrap_block_basis']}), "
                  f"{a['settings']['n_boot']} resamples, blocks do not wrap around the test period. "
                  "The intervals are conditional on this test period and these resampling assumptions.", "",
              "### Sensitivity to the delay threshold (dispatch-time features)",
              "| Threshold (h) | Delayed share train / test | Logistic AUC (CI) | Gradient boosting AUC (CI) |", "|---|---|---|---|"]
        for s in a["threshold_sensitivity"]:
            cells = []
            for name in ("logistic_regression", "hist_gradient_boosting"):
                m = s["models"].get(name)
                cells.append("n/a" if not m else f"{num(m['roc_auc'])} ({ci_txt(m['bootstrap']['ci'])})")
            L.append(f"| {s['threshold_h']:g} | {pct(s['train_delayed_share'])} / {pct(s['test_delayed_share'])} | "
                     f"{cells[0]} | {cells[1]} |")
        L += ["", "### Sensitivity of the AUC interval to the bootstrap design (gradient boosting, dispatch features)",
              "| Block length (trips) | Circular | 95% CI | Width |", "|---|---|---|---|"]
        for r in a["bootstrap_sensitivity_hist_gradient_boosting"]:
            L.append(f"| {r['block_len']} | {r['circular']} | {ci_txt(r['ci'])} | {num(r['width'], 4)} |")
        L += ["", "### Association with delay (exploratory, all trips; not out-of-sample discoveries)"]
        perm = a["categorical_association_tests"]
        if "skipped" in perm:
            L += [f"- Skipped: {perm['skipped']}"]
        else:
            tested = {k: v for k, v in perm.items() if "p_used" in v}
            if tested:
                sm = min(tested, key=lambda k: tested[k]["p_used"])
                L += [f"- Permutation chi-square tests vs {len(tested)} categorical variables, using the larger of the "
                      f"i.i.d. and time-aware (circular shift) p-values: smallest p = {tested[sm]['p_used']:.3f} ({sm}); "
                      f"Bonferroni threshold {a['bonferroni_threshold_categorical']:.4f}; significant after correction: "
                      f"{a['significant_categorical_after_bonferroni'] or 'none'}. Levels whose expected count in the rarer class "
                      "is below 5 are merged into one 'other' level before testing; route, driver, truck and facility IDs "
                      "have many levels and are treated as exploratory only, not as reliable evidence."]
                hi_card = [f"{k} ({v['levels_original']} -> {v['levels_tested']} levels, {pct(v['share_of_trips_in_merged_levels'])} of trips merged)"
                           for k, v in tested.items() if v["levels_original"] != v["levels_tested"]]
                if hi_card:
                    L += ["- Merged sparse levels: " + "; ".join(hi_card) + "."]
        if "strongest_spearman" in a:
            s = a["strongest_spearman"]
            L += [f"- Strongest Spearman correlation with signed delay: {s['variable']}, rho = {s['rho']:.4f}, "
                  f"p = {s['p_value']:.3f} (Bonferroni threshold {a['spearman_bonferroni_threshold']:.4f}; survives: "
                  f"{s['survives_bonferroni']})."]

    # ---- 2
    L += ["", "## 2. ETA with split-conformal-style intervals"]
    if "skipped" in e:
        L += [f"Skipped: {e['skipped']}"]
    else:
        L += [f"- Target coverage {pct(e['target_coverage'])}. {e['coverage_note']}", "",
              "| Model | Cal. coverage (in-sample) | Test coverage | Mean width (h) | Median width / prediction | Interval score | MAE (h) | R2 |",
              "|---|---|---|---|---|---|---|---|"]
        for k, m in e["models"].items():
            L.append(f"| {k} | {pct(m['calibration_period_coverage_in_sample'])} | {pct(m['test_coverage'])} | "
                     f"{num(m['test_mean_width_h'], 2)} | {pct(m['test_median_relative_width'])} | "
                     f"{num(m['test_mean_interval_score'], 2)} | {num(m['mae_h'], 2)} | {num(m['r2'])} |")
        L += ["", "Calibration coverage is in-sample by construction (the quantile is taken from those residuals). "
                  "Lower interval score is better.", ""]
        L += [f"- {u}" for u in e["usefulness"]]
        w = e["coverage_by_week_summary"]
        L += [f"- Weekly coverage ({w['weeks_with_enough_trips']} weeks with {MIN_GROUP}+ trips): min {pct(w['min'])}, "
              f"5th percentile {pct(w['p05'])}; weeks more than 5 points below target: {w['weeks_more_than_5pp_below_target']}.",
              "", "| Group | n | Coverage | Mean width (h) |", "|---|---|---|---|"]
        for title, rows in [("month", e["coverage_by_month"]), ("distance quartile", e["coverage_by_distance_quartile"]),
                            ("load type", e["coverage_by_load_type"])]:
            for r in rows:
                L.append(f"| {title}: {r['group']} | {r['n']:,} | {pct(r['coverage'])} | {num(r['mean_width_h'], 2)} |")
        L += [f"- Note: {n}" for n in e["notes"]]

    # ---- 3
    L += ["", "## 3. Buffers for on-time targets"]
    if "skipped" in b:
        L += [f"Skipped: {b['skipped']}"]
    else:
        L += ["| Target on-time rate | Buffer (h), fitted on training period | Empirical on test period |", "|---|---|---|"]
        for lvl, hrs in b["buffer_hours_for_target_on_time_rate"].items():
            L.append(f"| {pct(float(lvl))} | {hrs:.2f} | {pct(b['empirical_on_time_rate_on_test_period'][lvl])} |")
        L += ["", "Descriptive on-time rate for fixed buffers, over all trips (nothing fitted, not out-of-sample): "
              + ", ".join(f"{k}: {pct(v)}" for k, v in b["descriptive_on_time_rate_by_fixed_buffer_all_trips"].items()) + "."]

    # ---- 4
    L += ["", "## 4. Contribution after fuel (not profit)"]
    if "skipped" in l:
        L += [f"Skipped: {l['skipped']}"]
    else:
        L += ["### 4a. Pre-dispatch quote model (out-of-sample)",
              f"- Target: {l['quote_target_definition']}"]
        qm = l["quote_model_test"]
        if "skipped" in qm:
            L += [f"- Skipped: {qm['skipped']}"]
        else:
            L += [f"- Train + calibration trips {qm['n_train']:,}, test trips {qm['n_test']:,}; expected MPG (training mean) "
                  f"{qm['mpg_training_mean']:.2f}.", "", "| Model | MAE (USD/quoted mile) | RMSE | R2 |", "|---|---|---|---|"]
            for k, v in qm["metrics"].items():
                L.append(f"| {k} | {num(v['mae'])} | {num(v['rmse'])} | {num(v['r2'])} |")
            L += ["", "The target is built partly from rate-card fields that are also model inputs, so a high R2 mostly reflects "
                      "the rate card. Judge the gradient-boosting model against the lane-mean baseline, not against zero."]
        ro = l["rolling_origin"]
        L += ["", f"Rolling-origin validation (expanding window, {len(ro.get('folds', []))} folds, out-of-sample):"]
        if "skipped" in ro:
            L += [f"Skipped: {ro['skipped']}"]
        else:
            L += ["", "| Model | MAE mean | MAE sd across folds |", "|---|---|---|"]
            for k, v in ro["mae_summary"].items():
                L.append(f"| {k} | {num(v['mean_mae'])} | {num(v['sd_mae'])} |")

        L += ["", "### 4b. Retrospective lane view (descriptive; uses realised fuel use and accessorials, so it is not a quote)",
              f"- Mean realised contribution after fuel {num(l['retrospective_mean_contribution_per_quoted_mile'])} USD per quoted mile. "
              f"{l['retrospective_trips_excluded']} trips excluded for lacking a defined value "
              f"({l['trips_with_no_prior_fuel_price']} with no earlier fuel-price history; no back-filling)."]
        ci = l["lane_ci_summary"]
        if "skipped" in ci:
            L += [f"- Lane table skipped: {ci['skipped']}"]
        else:
            L += [f"- {ci['lanes_with_enough_trips']} lanes with {MIN_LANE_TRIPS}+ trips; median 95% CI width "
                  f"{num(ci['median_ci_width_usd_per_mile'])} USD/mile; {ci['lanes_whose_ci_overlaps_top_lane_ci']} other lane(s) "
                  f"have a CI overlapping the highest-estimated lane. {ci['note']}", "",
                  "| Lane | Mean (USD/quoted mile) | 95% CI | Trips |", "|---|---|---|---|"]
            for tag, rows in [("highest estimated", l["highest_estimated_lanes"]), ("lowest estimated", l["lowest_estimated_lanes"])]:
                for r in rows:
                    nm = f"{r.get('origin_city', '')} to {r.get('destination_city', '')}" if "origin_city" in r else r["route_id"]
                    L.append(f"| {tag}: {nm} | {r['mean']:.3f} | {r['ci_low']:.3f} to {r['ci_high']:.3f} | {int(r['count']):,} |")
        if l.get("split_half_spearman") is None:
            L += [f"- Split-half lane stability not computed: {l.get('split_half_note')}"]
        else:
            L += [f"- Split-half Spearman correlation of lane contribution ({l['lane_count_split_half']} lanes): "
                  f"{l['split_half_spearman']:.3f} (p = {l['split_half_spearman_p']:.2g}). Lane rates are fixed attributes of "
                  "the routes table, so a stable ranking is expected here; treat it as a check, not a discovery."]
        fc = l["fuel_cost_checks"]
        L += ["", "### 4c. Fuel-cost approximation checks (descriptive)",
              f"- Trips with a linked fuel purchase: {pct(fc['share_trips_with_linked_purchase'])}."]
        tl = fc["trip_linked_vs_trailing_price"]
        if "skipped" not in tl:
            L += [f"- Trip-linked purchase price vs trailing 30-day average (n={tl['n']:,}): correlation {num(tl['corr'])}, "
                  f"mean absolute difference {num(tl['mean_abs_diff_usd_per_gal'])} USD/gal, effect on contribution "
                  f"{num(tl['contribution_per_mile_mean_diff_usd'])} USD per quoted mile on average."]
        L += [f"- {fc['conclusion']}"]
        mp = fc["mpg_assumption_test"]
        if "skipped" not in mp:
            L += [f"- MPG assumption on the test period: MAE of fuel cost per quoted mile {num(mp['mae_fuel_cost_per_quoted_mile_global_mpg'], 4)} "
                  f"with the global training mean ({mp['global_training_mean_mpg']:.2f} mpg) vs "
                  f"{num(mp['mae_fuel_cost_per_quoted_mile_truck_mpg'], 4)} with training-period truck-level means "
                  f"({mp['trucks_with_history']} trucks)."]
        L += ["", f"_{l['caveat']}_"]

    # ---- 5 feature availability
    L += ["", "## 5. Which columns are known when", "| Feature(s) | Known at | Basis / assumption |", "|---|---|---|"]
    for f, w, why in FEATURE_AVAILABILITY:
        L.append(f"| {f} | {w} | {why} |")

    # ---- 6 data quality
    L += ["", "## 6. Data quality", "### Record counts"]
    L += [f"- Rows per raw table: " + ", ".join(f"{k} {v:,}" for k, v in qr["rows"].items()) + "."]
    L += ["", "| Join | Left rows | Right rows | Rows after | Left rows lost |", "|---|---|---|---|---|"]
    for j in qj["join_log"]:
        L.append(f"| {j['join']} | {j['left_rows']:,} | {'' if j['right_rows'] is None else format(j['right_rows'], ',')} | "
                 f"{j['rows_after']:,} | {j['left_rows_lost']:,} |")
    L += ["", f"- Rows dropped for non-positive or non-finite distance/duration/delay: {qj['rows_dropped_invalid']:,} "
              f"({qj['rows_dropped_by_reason']}).",
          f"- Trips without a pickup event: {qr['trips_without_pickup_event']:,}; without a delivery event: {qr['trips_without_delivery_event']:,}.",
          "", "### Duplicates and referential integrity",
          "- Rows involved in duplicate keys: " + ", ".join(f"{k}: {v:,}" for k, v in qr["duplicates_rows_involved"].items()) + ".",
          "- Orphaned references: " + ", ".join(f"{k}: {'not checked' if v is None else format(v, ',')}"
                                               for k, v in qr["orphaned_references"].items()) + ".",
          "", "### Missing values and invalid numbers"]
    for tab, cols in qr["missing_share_by_table"].items():
        L.append(f"- {tab}: " + (", ".join(f"{c} {pct(v)}" for c, v in cols.items()) if cols else "no missing values") + ".")
    bad = {k: v for k, v in qr["numeric_validity"].items() if v["negative"] or v["infinite"] or v["non_numeric_or_missing"]}
    L += ["- Numeric columns with negative, infinite or missing values: "
          + (", ".join(f"{k} (neg {v['negative']}, inf {v['infinite']}, missing {v['non_numeric_or_missing']})" for k, v in bad.items()) or "none")
          + f". {qr['numeric_note']}",
          "", "### Dates and fuel"]
    dv = qj["date_consistency_violation_share"]
    L += ["- Date-order violations: " + ", ".join(f"{k.replace('_', ' ')} {pct(v)}" for k, v in dv.items() if k != "note") + f". {dv['note']}"]
    L += ["- Share of trips with delivery recorded before pickup, by route-distance quartile: "
          + ", ".join(f"{k}: {pct(v)}" for k, v in qj["delivery_before_pickup_share_by_distance_quartile"].items())
          + ". Pickup and delivery times are drawn independently in the generator (see its lines above), which can order them "
          "impossibly when the drive time is short."]
    ft = qj["fuel_timing"]
    fq = qr["fuel"]
    L += [f"- Fuel purchases: missing price {fq['missing_price']:,}, non-positive price {fq['price_non_positive']:,}, "
          f"non-positive gallons {fq['gallons_non_positive']:,}; price range {fq.get('price_range')}; "
          f"robust outliers (>5 MAD) {fq.get('price_robust_outliers_gt_5_mad')}.",
          f"- {pct(ft['share_trips_with_any_purchase'])} of trips have a linked purchase ({ft['purchases_per_linked_trip']:.2f} per linked trip); "
          f"purchased before dispatch day {pct(ft['share_purchased_before_dispatch_day'])}, more than 1 day after delivery "
          f"{pct(ft['share_purchased_after_delivery_plus_1d'])}.",
          f"- Correlation between trip fuel used and fuel purchased for that trip: {num(qj['corr_trip_fuel_vs_purchased_gallons'])}.",
          "", "### Categories"]
    for k, v in qr["categories"].items():
        L.append(f"- {k}: {v['levels']} (case/whitespace variants {v['case_or_whitespace_variants']}; "
                 f"levels under 0.1%: {v['levels_under_0.1pct'] or 'none'}).")
    sc = qj["schedule_vs_realised_duration"]
    L += ["", "### Observed structure of the data",
          f"- Constant columns: {qj['constant_columns']}. Null shares: " + ", ".join(f"{k} {pct(v)}" for k, v in qj["null_share_driver_truck_trailer"].items()) + ".",
          f"- Scheduled delivery equals actual pickup + realised duration (within 1 minute): {pct(sc['share_within_1_minute'])} "
          f"(max difference {sc['max_abs_difference_hours']:.3f} h). If this is ~100% the schedule contains the realised drive time.",
          f"- Delivery facility city differs from the delivery event city: {pct(qj['delivery_facility_city_differs_from_event_city_share'])} "
          "(do not use facility as a geographic variable)."]
    g = qj["detention_generator_check"]
    L += [f"- Delivery detention vs the generator hypothesis. {g['basis']}", f"  Expected zero share "
          f"{pct(g['expected_zero_share_range'][0])} to {pct(g['expected_zero_share_range'][1])}, observed {pct(g['observed_zero_share'])}; "
          f"observed maximum {g['observed_max_minutes']:.0f} min (upper bound {g['assumed_bounds'][1]:g})."]
    L[-2] = L[-2].rstrip()
    if "nonzero_values_uniform_chi2" in g:
        c = g["nonzero_values_uniform_chi2"]
        L += [f"- Chi-square test that non-zero detention is uniform ({c['bins']} bins, {c['note']}): p = {c['p_value']:.3f}. "
              "This tests the generator hypothesis; it is not a statement about real-world dwell times."]
    ge = R.get("generator_evidence")
    L += ["", "### Generator source lines"]
    if ge is None:
        L += ["Not supplied. Pass `--generator-script data_gen.py` to copy the lines that draw delay, detention, idle time and "
              "revenue into this report, so the assumptions above can be checked against the source."]
    else:
        L += ["```"] + [f"{r['line']}: {r['text']}" for r in ge] + ["```"]

    L += ["", "## Limits",
          "- Synthetic data: results describe this simulation, not real trucking operations.",
          "- Contribution after fuel excludes driver pay, maintenance, insurance and overhead; it is not profit.",
          "- Interval, buffer and AUC-interval figures are empirical results on one chronological test period, not guarantees.",
          "- Association tests and correlations use all trips and are descriptive.",
          "- Generator bounds are taken from the public generator script; verify them (see above)."]
    path.write_text("\n".join(L) + "\n", encoding="utf-8")


# ----------------------------------------------------------------------------
def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", type=Path, required=True, help="folder with the Kaggle CSV files")
    ap.add_argument("--out", type=Path, default=Path("results"), help="output folder")
    ap.add_argument("--delay-bounds", type=float, nargs=2, default=(-3.0, 6.0), metavar=("LO", "HI"))
    ap.add_argument("--detention-bounds", type=float, nargs=2, default=(-30.0, 240.0), metavar=("LO", "HI"))
    ap.add_argument("--generator-script", type=Path, default=None, help="path to the generator's data_gen.py")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--n-perm", type=int, default=1000)
    ap.add_argument("--quick", action="store_true", help="200 bootstrap / permutation resamples (smoke test)")
    return ap.parse_args(argv)


def run(args) -> int:
    cfg = Config(seed=args.seed, n_boot=200 if args.quick else args.n_boot, n_perm=200 if args.quick else args.n_perm,
                 delay_bounds=tuple(args.delay_bounds), detention_bounds=tuple(args.detention_bounds),
                 generator_script=args.generator_script)
    args.out.mkdir(parents=True, exist_ok=True)
    warnings.filterwarnings("ignore", category=FutureWarning)
    log.info(DISCLAIMER)

    tables = load_tables(args.data_dir)
    optional = load_optional_ids(args.data_dir)
    dq_raw = data_quality_raw(tables, optional)
    (args.out / "data_quality_raw.json").write_text(json.dumps(sanitize(dq_raw), indent=2, allow_nan=False), encoding="utf-8")

    df, info = build_trip_table(tables)
    df = add_fuel_price(df, tables["fuel"])
    idx, split_info = chrono_split(df)
    log.info("trips: %s (dropped invalid: %s) | train %s calib %s test %s", f"{len(df):,}", info["n_invalid"],
             f"{len(idx[0]):,}", f"{len(idx[1]):,}", f"{len(idx[2]):,}")

    R: dict = {"dataset_disclaimer": DISCLAIMER, "config": {k: v for k, v in vars(cfg).items() if k != "sources"},
               "dq_raw": dq_raw, "split": split_info, "generator_evidence": extract_generator_evidence(cfg.generator_script)}
    log.info("1/6 delay audit");            R["delay_audit"] = audit_delay(df, idx, cfg)
    log.info("2/6 ETA intervals");          R["eta"], eta_out = eta_conformal(df, idx, cfg)
    log.info("3/6 buffers");                R["buffers"] = buffer_table(df, idx)
    log.info("4/6 lane contribution");      R["lanes"], lanes, lane_tab = lane_contribution(df, tables["fuel"], idx, cfg)
    log.info("5/6 data quality (joined)");  R["dq_joined"] = data_quality_joined(df, tables, info, cfg)
    log.info("6/6 figures and report")
    make_figures(df, R["delay_audit"], eta_out, R["eta"], lanes, R["buffers"], split_info, cfg, args.out)
    clean = sanitize(R)
    (args.out / "results.json").write_text(json.dumps(clean, indent=2, allow_nan=False), encoding="utf-8")
    write_report(R, args.out / "report.md")
    log.info("wrote results.json, report.md, data_quality_raw.json and figures to %s", args.out.resolve())
    return 0


def main(argv=None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    try:
        return run(parse_args(argv))
    except DataError as e:
        log.error("DATA ERROR: %s", e)
        return 2


if __name__ == "__main__":
    sys.exit(main())
