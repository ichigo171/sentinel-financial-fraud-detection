# Phase 5 — Supervised baseline comparison

## Experiment design

The three baselines were trained on the earlier 80% of the labeled training
period and evaluated on the later 20%. The split boundary was
2020-03-06 07:15:17 / 07:16:43; equal timestamps are kept together. The
provided test split was not read by the training command. Training used only
the six features in [feature-engineering.md](./feature-engineering.md).

Class imbalance was handled with `class_weight="balanced"` for Logistic
Regression, `balanced_subsample` for Random Forest, and training-fold-derived
`scale_pos_weight` for XGBoost. No resampling was used. The recorded PR-AUC
column is scikit-learn average precision. The saved metrics include both a
0.5 threshold and a threshold selected to maximize F1 on this validation
partition. Because the latter is selected and evaluated on the same partition,
its threshold-specific metrics are optimistic; they are not final test results.

## Observed validation results

Validation contained 259,335 rows and had a 0.5931% fraud prevalence.

| Model | Average precision | ROC-AUC | F1 at validation-selected threshold | Precision | Recall | False-positive rate |
|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 0.2111 | 0.9088 | 0.4077 | 0.3423 | 0.5039 | 0.5776% |
| Random Forest | 0.8373 | 0.9840 | 0.7852 | 0.8466 | 0.7321 | 0.0791% |
| XGBoost | 0.8122 | 0.9972 | 0.7641 | 0.7944 | 0.7360 | 0.1137% |

Random Forest had the highest average precision and F1 on this validation
partition; XGBoost had the highest ROC-AUC. This is a preliminary comparison,
not a selection for deployment. These strong results are on synthetic,
generator-derived data, and do not establish performance on real financial
transactions.

## Reproducibility and next checks

`reports/baseline_metrics.json` records the training CSV SHA-256, feature list,
package versions, split boundaries, thresholds, confusion matrices, and local
fit/scoring durations. Recreate the pinned environment with
`python -m pip install -r requirements.lock` followed by
`python -m pip install -e .`. Re-run the experiment with:

```powershell
.\.venv\Scripts\python.exe scripts\train_baselines.py `
  --train-csv "C:\path\to\processed_train.csv"
```

Next, review class-specific errors and compare the selected model on the
untouched chronological test split only after the experiment design is fixed.
Do not treat the validation-selected F1 threshold as calibrated probability or
as an operational alert threshold.
