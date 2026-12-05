import argparse
import json
import logging
from pathlib import Path
from typing import Any

from fraud_detection.data.loader import load_labeled_transactions
from fraud_detection.features.preprocessing import build_preprocessor
from fraud_detection.features.transaction import (
    FEATURE_COLUMNS,
    build_transaction_features,
)
from fraud_detection.models.anomaly import compare_anomaly_detectors
from fraud_detection.models.splitting import chronological_train_validation_split

LOGGER = logging.getLogger("fraud_detection.anomaly")


def evaluate_anomaly_detectors(
    train_csv: Path,
    output_json: Path,
) -> dict[str, Any]:
    transactions = load_labeled_transactions(train_csv)
    training_rows, validation_rows = chronological_train_validation_split(
        transactions
    )
    train_features, train_labels = build_transaction_features(training_rows)
    validation_features, validation_labels = build_transaction_features(
        validation_rows
    )

    preprocessor = build_preprocessor(scale_numeric=True)
    training_matrix = preprocessor.fit_transform(train_features)
    validation_matrix = preprocessor.transform(validation_features)
    LOGGER.info(
        "Evaluating anomaly rankings: train=%s validation=%s",
        len(training_matrix),
        len(validation_matrix),
    )
    results = compare_anomaly_detectors(
        training_matrix,
        validation_matrix,
        validation_labels.to_numpy(),
        train_labels.to_numpy(),
    )
    report: dict[str, Any] = {
        "dataset_filename": train_csv.name,
        "feature_columns": list(FEATURE_COLUMNS),
        "split": {
            "strategy": "chronological",
            "training_rows": len(training_rows),
            "validation_rows": len(validation_rows),
            "training_end": str(training_rows["trans_date_trans_time"].max()),
            "validation_start": str(
                validation_rows["trans_date_trans_time"].min()
            ),
        },
        "validation_prevalence": float(validation_labels.mean()),
        "detectors": results,
    }
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate unsupervised anomaly detectors on a temporal holdout."
    )
    parser.add_argument("--train-csv", type=Path, required=True)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("reports/anomaly_metrics.json"),
    )
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    evaluate_anomaly_detectors(args.train_csv, args.output)


if __name__ == "__main__":
    main()
