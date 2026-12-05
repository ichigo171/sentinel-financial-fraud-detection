import argparse
from datetime import datetime, timezone
import hashlib
import json
import logging
from pathlib import Path
import platform
import time
from typing import Any

import joblib
import numpy as np
from sklearn.ensemble import IsolationForest

from fraud_detection.data.loader import load_labeled_transactions
from fraud_detection.features.preprocessing import build_preprocessor
from fraud_detection.features.transaction import (
    FEATURE_COLUMNS,
    build_transaction_features,
)
from fraud_detection.models.baselines import build_baseline_models
from fraud_detection.models.calibration import fit_temporal_sigmoid_calibrator
from fraud_detection.models.splitting import chronological_train_validation_split
from fraud_detection.scoring.evaluation import evaluate_calibrated_probabilities

LOGGER = logging.getLogger("fraud_detection.risk_training")
RANDOM_STATE = 42


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _dense(matrix):
    return matrix.toarray() if hasattr(matrix, "toarray") else np.asarray(matrix)


def train_risk_model(
    training_csv: Path,
    test_csv: Path,
    artifact_path: Path,
    report_path: Path,
) -> dict[str, Any]:
    dataset_hash = _sha256_file(training_csv)
    train_rows = load_labeled_transactions(training_csv)
    model_rows, calibration_rows = chronological_train_validation_split(train_rows)
    model_features, model_labels = build_transaction_features(model_rows)
    calibration_features, calibration_labels = build_transaction_features(
        calibration_rows
    )
    forest = build_baseline_models(model_labels.to_numpy())["random_forest"]

    fit_started = time.perf_counter()
    calibrated_model = fit_temporal_sigmoid_calibrator(
        forest,
        model_features,
        model_labels.to_numpy(),
        calibration_features,
        calibration_labels.to_numpy(),
    )
    fit_seconds = time.perf_counter() - fit_started
    fitted_forest = calibrated_model.calibrated_classifiers_[0].estimator
    preprocessor = fitted_forest.named_steps["preprocess"]
    classifier = fitted_forest.named_steps["classifier"]
    feature_names = preprocessor.get_feature_names_out().tolist()

    model_matrix = preprocessor.transform(model_features)
    anomaly_model = IsolationForest(
        n_estimators=200,
        max_samples="auto",
        contamination="auto",
        n_jobs=4,
        random_state=RANDOM_STATE,
    )
    anomaly_model.fit(model_matrix)
    training_anomaly_reference = np.sort(
        -anomaly_model.score_samples(model_matrix)
    )

    rng = np.random.default_rng(RANDOM_STATE)
    background_size = min(128, len(model_matrix))
    background_indices = rng.choice(
        len(model_matrix),
        size=background_size,
        replace=False,
    )
    shap_background = _dense(model_matrix[background_indices]).astype(
        np.float32,
        copy=False,
    )

    test_rows = load_labeled_transactions(test_csv)
    test_features, test_labels = build_transaction_features(test_rows)
    score_started = time.perf_counter()
    calibrated_probabilities = calibrated_model.predict_proba(test_features)[:, 1]
    raw_probabilities = fitted_forest.predict_proba(test_features)[:, 1]
    test_matrix = preprocessor.transform(test_features)
    raw_anomaly_scores = -anomaly_model.score_samples(test_matrix)
    anomaly_percentiles = (
        np.searchsorted(
            training_anomaly_reference,
            raw_anomaly_scores,
            side="right",
        )
        / len(training_anomaly_reference)
        * 100
    )
    test_score_seconds = time.perf_counter() - score_started

    report: dict[str, Any] = {
        "dataset": {
            "training_filename": training_csv.name,
            "training_sha256": dataset_hash,
            "test_filename": test_csv.name,
            "test_rows": len(test_rows),
        },
        "model": "Random Forest with temporal sigmoid calibration",
        "model_version": dataset_hash[:16],
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "feature_columns": list(FEATURE_COLUMNS),
        "transformed_feature_count": len(feature_names),
        "split": {
            "strategy": "chronological training/calibration/test",
            "model_training_rows": len(model_rows),
            "calibration_rows": len(calibration_rows),
            "test_rows": len(test_rows),
            "model_training_end": str(
                model_rows["trans_date_trans_time"].max()
            ),
            "calibration_start": str(
                calibration_rows["trans_date_trans_time"].min()
            ),
            "calibration_end": str(
                calibration_rows["trans_date_trans_time"].max()
            ),
            "test_start": str(test_rows["trans_date_trans_time"].min()),
        },
        "calibration": {
            "method": "sigmoid (Platt scaling)",
            "fit_partition": "later 20% of labeled training data",
            "test_metrics": evaluate_calibrated_probabilities(
                test_labels.to_numpy(),
                calibrated_probabilities,
            ),
            "raw_model_test_metrics": evaluate_calibrated_probabilities(
                test_labels.to_numpy(),
                raw_probabilities,
            ),
        },
        "anomaly": {
            "model": "Isolation Forest",
            "fit_rows": len(model_rows),
            "test_average_percentile": float(anomaly_percentiles.mean()),
        },
        "timing": {
            "model_fit_seconds": fit_seconds,
            "test_scoring_seconds": test_score_seconds,
            "hardware_note": "Local run; not a production throughput claim.",
        },
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
        },
        "risk_score_method": (
            "floor(100 * calibrated fraud probability); risk bands are fixed "
            "at 0-29, 30-59, 60-79, and 80-100. Anomaly and behavior scores "
            "remain separate contextual signals."
        ),
    }

    bundle = {
        "format_version": 1,
        "model_version": report["model_version"],
        "feature_columns": list(FEATURE_COLUMNS),
        "calibrated_model": calibrated_model,
        "fitted_forest": fitted_forest,
        "preprocessor": preprocessor,
        "anomaly_model": anomaly_model,
        "training_anomaly_reference": training_anomaly_reference,
        "shap_background": shap_background,
        "shap_feature_names": feature_names,
        "metrics": report,
        "dataset_sha256": dataset_hash,
    }
    artifact_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, artifact_path, compress=3)
    report["artifact"] = {
        "filename": artifact_path.name,
        "size_bytes": artifact_path.stat().st_size,
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    LOGGER.info(
        "Saved model %s; test average precision %.5f",
        report["model_version"],
        report["calibration"]["test_metrics"]["pr_auc_average_precision"],
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train and calibrate the selected risk model, then evaluate once on the final test split."
    )
    parser.add_argument("--train-csv", type=Path, required=True)
    parser.add_argument("--test-csv", type=Path, required=True)
    parser.add_argument(
        "--artifact",
        type=Path,
        default=Path("artifacts/fraud_model.joblib"),
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=Path("reports/risk_model_metrics.json"),
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    train_risk_model(
        args.train_csv,
        args.test_csv,
        args.artifact,
        args.report,
    )


if __name__ == "__main__":
    main()
