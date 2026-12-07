"""Edge-case tests for freight_lane_planning.py. Run: python -m pytest tests -q"""
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import freight_lane_planning as f  # noqa: E402


def test_safe_auc_single_class_is_none():
    assert f.safe_auc([1, 1, 1], [0.2, 0.5, 0.9]) is None
    assert f.safe_auc([0, 1, 0, 1], [0.1, 0.9, 0.2, 0.8]) == 1.0
    assert f.safe_auc([0, 1], [np.nan, 0.5]) is None


def test_bootstrap_unavailable_instead_of_crashing():
    out = f.block_bootstrap_auc_ci(np.ones(100), np.random.rand(100), 10, 50, 0)
    assert out["ci"] is None and "note" in out
    out = f.block_bootstrap_auc_ci(np.array([0, 1] * 5), np.random.rand(10), 3, 50, 0)  # too small
    assert out["ci"] is None


def test_bootstrap_blocks_do_not_wrap_when_non_circular():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 400)
    out = f.block_bootstrap_auc_ci(y, rng.random(400), 50, 100, 1, circular=False)
    assert out["ci"] is not None and out["valid_resamples"] == 100


def test_conformal_quantile_infinite_when_calibration_too_small():
    assert math.isinf(f.conformal_q(np.arange(5.0), alpha=0.05))   # k = 6 > n = 5
    assert f.conformal_q(np.arange(1, 101.0), alpha=0.10) == 91.0   # k = ceil(101 * 0.9) = 91


def test_sanitize_makes_standards_compliant_json():
    obj = {"a": float("nan"), "b": np.inf, "c": np.float64(1.5), "d": [np.int64(2), -np.inf], "e": np.bool_(True)}
    text = json.dumps(f.sanitize(obj), allow_nan=False)
    assert json.loads(text) == {"a": None, "b": None, "c": 1.5, "d": [2, None], "e": True}


def test_association_tests_single_class_target_is_skipped():
    df = pd.DataFrame({"x": list("abab") * 50})
    out = f.association_tests(df, ["x"], np.zeros(200, int), 20, 10, 0)
    assert "skipped" in out


def test_association_tests_detects_real_association():
    rng = np.random.default_rng(1)
    x = rng.choice(["a", "b"], 4000)
    y = ((x == "a") & (rng.random(4000) < 0.8)).astype(int)
    out = f.association_tests(pd.DataFrame({"x": x}), ["x"], y, 100, 50, 0)
    assert out["x"]["p_used"] < 0.05


def test_fuel_price_never_uses_future_information():
    fuel = pd.DataFrame({"purchase_date": pd.to_datetime(["2024-01-02", "2024-01-03", "2024-01-10"]),
                         "price_per_gallon": [3.0, 4.0, 100.0]})
    df = pd.DataFrame({"dispatch_date": pd.to_datetime(["2024-01-01", "2024-01-03", "2024-01-04"])})
    out = f.add_fuel_price(df, fuel)["fuel_price_asof"]
    assert np.isnan(out[0])                    # nothing known before the first purchase: no back-fill
    assert out[1] == 3.0                       # sees only 2024-01-02
    assert out[2] == pytest.approx(3.5)        # the 100.0 purchase on 2024-01-10 is never used


def test_one_hot_pipeline_fitted_on_training_rows_ignores_unseen_categories():
    df = pd.DataFrame({"n": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0], "c": ["a", "a", "b", "a", "b", "z"]})
    y = np.array([0, 1, 0, 1, 0, 1])
    pipe = f.make_pipeline_for(f.LogisticRegression(), ["n"], ["c"], scale=True)
    X = f.clean_frame(df, ["n"], ["c"])
    pipe.fit(X.iloc[:5], y[:5])                       # 'z' only appears in the held-out row
    enc = pipe.named_steps["prep"].named_transformers_["cat"]
    assert [list(c) for c in enc.categories_] == [["a", "b"]]
    assert pipe.predict_proba(X.iloc[5:]).shape == (1, 2)   # unseen level does not crash


def test_clean_frame_turns_infinity_into_nan():
    X = f.clean_frame(pd.DataFrame({"n": [1.0, np.inf]}), ["n"])
    assert np.isnan(X["n"].iloc[1])


def test_chrono_split_keeps_each_date_in_one_split_and_orders_them():
    days = np.repeat(pd.date_range("2024-01-01", periods=50), 7)
    df = pd.DataFrame({"dispatch_date": days})
    (tr, ca, te), info = f.chrono_split(df)
    d = df["dispatch_date"]
    assert not (set(d.iloc[tr]) & set(d.iloc[ca])) and not (set(d.iloc[ca]) & set(d.iloc[te]))
    assert d.iloc[tr].max() < d.iloc[ca].min() and d.iloc[ca].max() < d.iloc[te].min()
    assert info["ordering_ok"] and info["train"]["n_dates"] == 30 and info["test"]["n_dates"] == 10
    with pytest.raises(f.DataError):
        f.chrono_split(df.iloc[:35])                  # only 5 distinct dates


def test_quote_target_uses_expected_fuel_not_realised_fuel():
    df = pd.DataFrame({"revenue": [1000.0], "fuel_surcharge": [100.0], "typical_distance_miles": [500.0],
                       "fuel_price_asof": [4.0], "fuel_gallons_used": [999.0], "actual_distance_miles": [9999.0],
                       "accessorial_charges": [500.0]})
    y = f.quote_target(df, mpg=5.0)
    assert y.iloc[0] == pytest.approx(1100 / 500 - 4.0 / 5.0)   # realised gallons, distance and accessorials ignored
    assert np.isnan(f.quote_target(df.assign(fuel_price_asof=-1.0), 5.0).iloc[0])


def test_retrospective_contribution_rejects_invalid_fuel():
    df = pd.DataFrame({"revenue": [1000.0] * 3, "fuel_surcharge": [0.0] * 3, "accessorial_charges": [0.0] * 3,
                       "typical_distance_miles": [500.0] * 3, "fuel_gallons_used": [80.0, -5.0, np.inf],
                       "fuel_price_asof": [4.0, 4.0, 4.0]})
    out = f.add_contribution(df)[f.CPM]
    assert np.isfinite(out.iloc[0]) and out.iloc[1:].isna().all()


def test_association_tests_merge_sparse_levels_or_skip_when_nothing_testable():
    rng = np.random.default_rng(3)
    ids = np.array([f"id{i}" for i in rng.integers(0, 3000, 6000)])      # ~2 trips per level: nothing testable
    y = rng.integers(0, 2, 6000)
    out = f.association_tests(pd.DataFrame({"x": ids}), ["x"], y, 50, 20, 0)
    assert "skipped" in out["x"]
    mixed = np.where(rng.random(6000) < 0.5, "big_a", np.where(rng.random(6000) < 0.5, "big_b", ids))
    r = f.association_tests(pd.DataFrame({"x": mixed}), ["x"], y, 50, 20, 0)["x"]
    assert r["levels_tested"] < r["levels_original"] and r["levels_tested"] >= 3
    assert 0 < r["share_of_trips_in_merged_levels"] < 1


def _tiny_tables(n=600):
    ids = [f"T{i}" for i in range(n)]
    d0 = pd.Timestamp("2024-01-01")
    trips = pd.DataFrame({"trip_id": ids, "load_id": [f"L{i}" for i in range(n)], "driver_id": "D1", "truck_id": "K1",
                          "dispatch_date": [d0 + pd.Timedelta(days=i // 10) for i in range(n)],
                          "actual_distance_miles": 500, "actual_duration_hours": 10.0, "fuel_gallons_used": 80.0,
                          "average_mpg": 6.0})
    loads = pd.DataFrame({"load_id": trips.load_id, "route_id": "R1", "load_date": trips.dispatch_date,
                          "load_type": "Dry Van", "weight_lbs": 20000, "pieces": 5, "revenue": 1000.0,
                          "fuel_surcharge": 100.0, "accessorial_charges": 0, "booking_type": "Spot"})
    routes = pd.DataFrame({"route_id": ["R1"], "typical_distance_miles": [500], "base_rate_per_mile": [2.0],
                           "fuel_surcharge_rate": [0.2], "typical_transit_days": [1]})
    rows = []
    for kind, off in [("Pickup", 0), ("Delivery", 10)]:
        s = trips.dispatch_date + pd.Timedelta(hours=8 + off)
        rows.append(pd.DataFrame({"event_id": [f"{kind}{i}" for i in range(n)], "load_id": trips.load_id,
                                  "trip_id": trips.trip_id, "event_type": kind, "facility_id": "F1",
                                  "scheduled_datetime": s, "actual_datetime": s, "detention_minutes": 0}))
    fuel = pd.DataFrame({"trip_id": ids, "purchase_date": trips.dispatch_date, "gallons": 80.0, "price_per_gallon": 4.0})
    fac = pd.DataFrame({"facility_id": ["F1"], "city": ["X"]})
    return {"loads": loads, "trips": trips, "events": pd.concat(rows), "routes": routes, "fuel": fuel, "facilities": fac}


def test_build_trip_table_logs_joins_and_drops_invalid():
    t = _tiny_tables()
    t["trips"].loc[0, "actual_duration_hours"] = -1
    df, info = f.build_trip_table(t)
    assert info["n_invalid"] == 1 and len(df) == 599
    assert [j["join"] for j in info["join_log"]][0] == "start: trips"


def test_duplicate_keys_raise_clear_error():
    t = _tiny_tables()
    t["loads"] = pd.concat([t["loads"], t["loads"].iloc[:1]])
    with pytest.raises(f.DataError, match="violates one_to_one"):
        f.build_trip_table(t)


def test_too_few_trips_raises():
    with pytest.raises(f.DataError, match="need at least"):
        f.build_trip_table(_tiny_tables(100))


def test_missing_column_and_file_errors(tmp_path):
    with pytest.raises(f.DataError, match="Missing required file"):
        f.load_tables(tmp_path)
    t = _tiny_tables()
    t["loads"].drop(columns="revenue").to_csv(tmp_path / "loads.csv", index=False)
    with pytest.raises(f.DataError, match="missing required columns"):
        f._read(tmp_path, "loads")


def test_data_quality_counts_duplicates_and_orphans():
    t = _tiny_tables()
    t["fuel"].loc[0, "trip_id"] = "NOPE"
    t["trips"] = pd.concat([t["trips"], t["trips"].iloc[:2]])
    q = f.data_quality_raw(t, {})
    assert q["orphaned_references"]["fuel.trip_id -> trips"] == 1
    assert q["duplicates_rows_involved"]["trips.trip_id"] == 4
    assert q["orphaned_references"]["trips.driver_id -> drivers"] is None


def test_main_exits_2_on_bad_input(tmp_path):
    assert f.main(["--data-dir", str(tmp_path), "--out", str(tmp_path / "o")]) == 2


def test_end_to_end_on_tiny_constant_data_does_not_crash(tmp_path):
    """Constant delay/duration, one route: single-class labels, zero variance, tiny groups."""
    for k, df in _tiny_tables(800).items():
        df.to_csv(tmp_path / f.FILES[k], index=False)
    out = tmp_path / "out"
    assert f.main(["--data-dir", str(tmp_path), "--out", str(out), "--quick"]) == 0
    json.loads((out / "results.json").read_text(), parse_constant=lambda c: pytest.fail(f"non-standard JSON {c}"))
    assert "SYNTHETIC DATA" in (out / "report.md").read_text()


def test_parametric_bootstrap_ks_accepts_uniform_and_rejects_normal():
    rng = np.random.default_rng(5)
    ok = f.ks_uniform_estimated_endpoints(rng.uniform(-3, 6, 3000), 200, 0)
    bad = f.ks_uniform_estimated_endpoints(np.clip(rng.normal(1.5, 1.2, 3000), -3, 6), 200, 0)
    assert ok["p_value"] > 0.01 and bad["p_value"] < 0.01
    assert f.ks_uniform_estimated_endpoints(np.ones(100), 50, 0) is None


def test_dispatch_model_is_selected_on_calibration_not_test():
    """The reported dispatch-time model must be the calibration-AUC winner, whatever the test AUCs are."""
    rng = np.random.default_rng(1)
    t = _tiny_tables(3000)
    n = len(t["trips"])
    ev = t["events"].copy().reset_index(drop=True)
    m = (ev.event_type == "Delivery").to_numpy()
    delay = pd.to_timedelta(np.round(rng.uniform(-3, 6, m.sum()) * 3600).astype("int64"), unit="s")
    ev["actual_datetime"] = ev["actual_datetime"].astype("datetime64[s]")
    ev.loc[m, "actual_datetime"] = (ev.loc[m, "scheduled_datetime"].to_numpy().astype("datetime64[s]")
                                    + delay.to_numpy().astype("timedelta64[s]"))
    t["events"] = ev
    t["trips"]["actual_distance_miles"] = rng.integers(100, 900, n)
    t["trips"]["idle_time_hours"] = rng.uniform(0, 3, n)
    df, _ = f.build_trip_table(t)
    df = f.add_fuel_price(df, t["fuel"])
    idx, _ = f.chrono_split(df)
    cfg = f.Config(seed=42, n_boot=50, n_perm=50, delay_bounds=(-3, 6), detention_bounds=(0, 300), generator_script=None)
    r = f.audit_delay(df, idx, cfg)
    cal = r["calibration_auc_dispatch_models"]
    assert r["model_selection_basis"] == "calibration-period ROC-AUC"
    assert r["selected_dispatch_model"] == max(cal, key=cal.get)
    assert r["best_auc_dispatch_features_only"] == r["models"][r["selected_dispatch_model"]]["roc_auc"]
