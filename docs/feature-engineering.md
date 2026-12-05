# Phase 4 — Preprocessing and feature engineering

## Objective

Create a deterministic, target-safe feature matrix for the supplied Sparkov
dataset derivative while excluding unverified engineered fields and
identifier-like attributes.

## Implemented files

- `src/fraud_detection/data/loader.py` reads only timestamp, amount, category,
  and `is_fraud`. It does not load card numbers, names, addresses, transaction
  IDs, coordinates, or `fraud_merchant_pct`.
- `src/fraud_detection/features/transaction.py` validates input values and
  returns a target-free feature matrix plus a separate binary label series.
- `tests/unit/test_transaction_features.py` covers allowlisting, temporal
  transforms, missing category handling, invalid inputs, and missing schema.

## Feature contract

The six output features are:

| Feature | Derivation |
|---|---|
| `amount_log1p` | `log1p(amt)` after finite, non-negative validation. |
| `hour_sin`, `hour_cos` | Cyclical encoding of hour and minute, preserving the daily wraparound. |
| `weekday_sin`, `weekday_cos` | Cyclical encoding of day of week. |
| `category` | Categorical input, with null values mapped to `__missing__`. |

`is_fraud` is returned separately as an integer target and is never part of the
feature matrix. Unknown extra columns are ignored by the feature builder; the
CSV loader also restricts columns at read time. This intentionally excludes
`fraud_merchant_pct` until its lineage is known. Learned preprocessing such as
scaling or category encoding has not yet been fitted; it belongs inside
training-only pipelines in the baseline-model phase.

## Verification

- Python 3.11.15 project environment configured; dependencies declared in
  `pyproject.toml` and pinned in `requirements.lock`.
- `python -m pytest -q`: **8 passed**.
- Full supplied training CSV smoke test: **1,296,675 rows**, six features, and
  7,506 positive labels processed without loading identifier columns.
- Pylance workspace diagnostics: no errors in the new Python modules or tests.

This phase is complete. Baseline training can proceed using this allowlist;
unverified engineered fields remain excluded.
