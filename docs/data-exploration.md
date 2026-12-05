# Phase 3 — Dataset acquisition and exploration

## Dataset identity and provenance

The supplied files are `processed_train.csv` and `processed_test.csv`. Their
row counts and core schema match the train/test split of Kaggle's
[Credit Card Transactions Fraud Detection Dataset](https://www.kaggle.com/datasets/kartik2112/fraud-detection),
which is described as simulated credit-card transactions generated with
Sparkov. The local files are processed derivatives, not the original Kaggle
files; their preprocessing source and exact feature lineage have not been
provided. Treat the dataset as synthetic and do not claim real-world fraud
performance.

The files were inspected in place; no dataset copy or download was made. Only
schema, row counts, label counts, time bounds, and aggregates over selected
non-identifier features were examined. No transaction rows or card identifiers
were printed.

## Dataset profile

| Split | Rows | Columns | Fraud | Fraud rate | Event-time range |
|---|---:|---:|---:|---:|---|
| Train | 1,296,675 | 23 | 7,506 | 0.5789% | 2019-01-01 00:00:18 to 2020-06-21 12:13:37 |
| Test | 555,719 | 23 | 2,145 | 0.3860% | 2020-06-21 12:14:25 to 2020-12-31 23:59:34 |

The test period follows the training period, so it is a useful temporal holdout
if it has not been used to fit transformations or choose features. Its lower
fraud prevalence must be reported; threshold and calibration decisions belong
on a validation partition carved from training data, not this final holdout.

The analyzed subset had no missing values in either split. It contained 14
transaction categories and 693 distinct merchant labels per split. Mean
transaction amount was 67.67 for non-fraud and 531.32 for fraud in training;
on test it was 67.61 and 528.36, respectively. These are descriptive dataset
statistics, not model results.

## Schema and feature policy

The observed target field is `is_fraud`. The schema includes timestamp, amount,
merchant/category, card identifier, customer-name/address-like fields,
coordinates, and several pre-engineered columns (`distance`, `age`,
`fraud_merchant_pct`, `is_weekend`, `day_period`, `Month_Sin`, `Month_Cos`).

- Do not use `fraud_merchant_pct` until its calculation is documented and proven
  to use only labels available before each transaction. Exclude it from all
  baseline features in the meantime.
- Do not model raw card identifiers, names, street/address fields, transaction
  IDs, or raw coordinates. If a synthetic card identifier is needed to form
  behavioral histories, convert it to a keyed pseudonymous profile key and
  never log or return the original.
- Treat `age`, `gender`, and location-derived features as sensitive or
  potentially proxying attributes. Exclude them from the initial classifier
  until provenance, necessity, and fairness checks are defined.
- Candidate baseline features are amount, timestamp-derived calendar
  features, and transaction category. Evaluate merchant labels separately
  because of their cardinality and possible generator-specific patterns.
- Recompute learned preprocessing and rolling behavior features from training
  data only. For each event, use strictly earlier transactions; do not use
  precomputed target-aware aggregates.

## Phase 3 verification and remaining checks

- Confirmed both CSVs exist and can be streamed with the installed pandas
  environment; no additional package installation was needed.
- Confirmed matching row counts, expected `is_fraud` labels, class imbalance,
  feature subset missingness, and a chronological train/test boundary.
- The exact processing lineage remains unknown. The initial feature pipeline
  therefore excludes `fraud_merchant_pct` and all unverified engineered
  columns; see [feature-engineering.md](./feature-engineering.md).
- Keep the test split untouched for final evaluation. Do not tune models,
  calibration, feature selection, or thresholds against it.

Phase 3 is complete for an initial data audit. Baseline training may proceed
with the documented allowlist and a validation split drawn only from the
training period.
