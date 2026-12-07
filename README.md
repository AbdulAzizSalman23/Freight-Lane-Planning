# Freight lane planning: what can a synthetic trucking dataset actually predict?

> **Synthetic data.** Every result in this repository describes a *simulated* trucking operation (the Kaggle
> "Logistics Operations Database"), not real-world freight performance.

## In one paragraph

I started from the obvious question, "can we predict which deliveries will be late?", and tested it with a chronological
evaluation that uses only dispatch-time features. **At dispatch time, delay is not predictable in this dataset (test ROC-AUC 0.500, 95% CI 0.492 to 0.509).**
The generator draws delay as an independent uniform random number, so there is nothing to learn. The project therefore
asks the questions the data *can* answer: calibrated ETA intervals, buffers for on-time targets, a pre-dispatch quote model
validated over time, and a data-quality audit.

## Key results (from `results/report.md`, one run on the full dataset)

| Question | Result | How to read it |
|---|---|---|
| Is delay predictable at dispatch? | AUC 0.500 (logistic) and 0.500 (gradient boosting); every 95% block-bootstrap CI contains 0.5; accuracy 55.4% = majority baseline | No signal. Same at delay thresholds of 0, 0.5, 1, 2 and 3 h |
| Do post-trip columns help (diagnostic only)? | AUC 0.505 (0.496 to 0.511) and 0.501 | No, so the null is not a feature-selection problem |
| Is the delay distribution what the generator says? | KS vs uniform(-3, 6 h): p = 0.41; generator line 463 draws `uniform(-3, 6)` | Consistent with the source code; a large p-value is not proof |
| Is the delivery schedule usable? | Scheduled delivery = actual pickup + realised duration for 100.0% of trips | The schedule already contains the realised drive time, so it is not a dispatch-time quantity |
| ETA with 90% intervals | Test coverage 90.1%; weekly minimum 86.4%; mean width 6.4 h (about 26% of predicted duration); MAE 1.69 h | Intervals calibrated on the calibration split; coverage measured on the held-out test period (empirical, no guarantee). Gradient boosting is no better than a distance-only baseline (interval score ratio 1.001) |
| Buffer for an on-time target | 80% needs 4.23 h, 90% needs 5.12 h, 95% needs 5.56 h, 99% needs 5.92 h (test on-time rates 80.5%, 90.1%, 95.1%, 99.1%) | Restates the uniform delay distribution; a demonstration of the method |
| Pre-dispatch quote model (contribution after fuel per quoted mile) | MAE 0.355 (global mean), 0.169 (lane mean), 0.166 (gradient boosting) USD/mile; 5-fold rolling-origin MAE 0.166 ± 0.001 | Lane rate card explains almost everything; the gradient-boosting gain over the lane mean is tiny |
| Lane ranking | 58 lanes; first-half vs second-half Spearman 0.999 | Expected, because lane rates are fixed in the routes table. A sanity check, not a discovery |

## Method

- **Chronological splits by whole dispatch dates** (60/20/20): train 2022-01-01 to 2023-10-19, calibration to 2024-05-25, test to 2024-12-31. The script stops if the date ranges overlap.
- **No feature leakage.** Features are limited to quote/booking-time fields (`FEATURE_AVAILABILITY` in the code and section 5 of the report). Encoders, imputers and scalers are fitted on training rows only (`OneHotEncoder(handle_unknown="ignore")` inside a scikit-learn pipeline). The fuel price is a 30-day trailing mean lagged one day with no back-fill.
- **Pre-dispatch quote target.** Expected contribution after fuel per quoted mile = (revenue + fuel surcharge) / quoted miles - trailing fuel price / expected MPG. It uses no realised distance or fuel use.
- **Honest uncertainty.** Non-circular block bootstrap for AUC intervals (block = about one week of trips, with a sensitivity table), time-aware permutation tests, split-conformal-style intervals reported as *empirical* coverage.
- **Data audit.** Duplicates, orphaned references, join losses, missing values, invalid numbers, date ordering, fuel records, categories, and a check of the generator's own source lines.

## Data-quality findings

- No duplicate keys, no orphaned references, no rows lost in any join (85,410 trips).
- About 2% of trips have no driver, truck or trailer.
- **0.6% of trips record delivery before pickup** (0.2% for scheduled times). They are concentrated entirely in the shortest-distance quartile of routes (2.2% of those trips; 0.0% in the other three quartiles). The generator draws pickup and delivery times independently (lines 460 and 463), which orders them impossibly when the drive time is short. These trips are kept and reported, not hidden.
- Fuel purchases are not tied to trip fuel use (correlation 0.001), so fuel cost uses a purchase-price proxy: the trailing 30-day average price.

## Limitations

- Synthetic data: nothing here transfers directly to real freight.
- Contribution after fuel is **not profit**: driver pay, maintenance, insurance and overhead are excluded.
- Interval, buffer and AUC-interval figures are empirical results on one test period, not guarantees.
- Association tests use all trips and are exploratory.
- The dispatch-time model is selected on the calibration period (ROC-AUC); the test AUC is reported once, for the selected model. (An earlier version chose between the two candidates on test AUC; both scored 0.500, so no reported figure changed.)

## Run it

```bash
pip install -r requirements.txt
# 1. Download the CSVs from https://www.kaggle.com/datasets/yogape/logistics-operations-database into data/
#    needed: loads, trips, delivery_events, routes, fuel_purchases, facilities
#    optional (extra reference checks): drivers, trucks, trailers
# 2. Optional: put the generator script (github.com/Xyxtvs/logistics-operations-dataset) next to the project
python freight_lane_planning.py --data-dir data --out results --generator-script data_gen.py
python -m pytest tests -q
```

Add `--quick` for a fast smoke run. Outputs: `results/report.md`, `results.json`, `data_quality_raw.json` and three figures.

## Figures

![Delay](docs/fig_delay.png)
![ETA](docs/fig_eta.png)
![Lanes](docs/fig_lanes.png)

## Data and attribution

Dataset: "Logistics Operations Database" on Kaggle (yogape). Generator: github.com/Xyxtvs/logistics-operations-dataset.
Data files are not included in this repository; follow the dataset's licence on Kaggle.
