# Phase 6 — Unsupervised anomaly detection

## Experiment design

Isolation Forest and Local Outlier Factor were fitted using training features
only; fraud labels were used only to calculate validation ranking metrics.
Isolation Forest used the full 1,037,340-row training partition. LOF used a
seeded 10,000-row sample with novelty detection enabled. Anomaly scores were
oriented so larger values mean more anomalous, and evaluated with ROC-AUC and
average precision; they are not probabilities.

DBSCAN was explored separately on a seeded 5,000-row training sample. Its
epsilon was set to the 90th percentile of the 10th-neighbor distances for that
sample. Labels were consulted only after clustering to describe fraud
enrichment in the noise points. This is an in-sample exploration, not a
validation detector or an online scoring method.

## Validation results

The temporal validation partition contains 259,335 rows with a fraud
prevalence of 0.5931%.

| Detector | Fit rows | ROC-AUC | Average precision |
|---|---:|---:|---:|
| Isolation Forest | 1,037,340 | 0.8062 | 0.0262 |
| Local Outlier Factor | 10,000 | 0.8528 | 0.0311 |

Both rank above the validation base rate, but their average precision is far
below the supervised baselines. They are experimental secondary signals, not
standalone fraud classifiers.

DBSCAN produced one cluster and marked 1.88% of its 5,000-row sample as noise.
Seven of the sample's 22 fraud labels were in that noise set. The result is
small-sample and training-only; DBSCAN is not carried into the online scoring
path because this experiment did not establish a reliable way to assign new
transactions.

## Verification and limitations

- Results are saved in `reports/anomaly_metrics.json`.
- Re-run with
  `.\.venv\Scripts\python.exe scripts\evaluate_anomaly.py --train-csv "C:\path\to\processed_train.csv"`.
- The supervised baselines were rerun after extracting their shared
  preprocessing code; their validation metrics were unchanged.
- The provided test split remains untouched.
- The dataset is synthetic. These results do not establish effectiveness on
  real card transactions or production traffic.
