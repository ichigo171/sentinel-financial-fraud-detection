import argparse
import hashlib
import json
import logging
import platform
import time
from importlib.metadata import version
from pathlib import Path
from typing import Any

from fraud_detection.data.loader import load_labeled_transactions
from fraud_detection.features.transaction import (
    FEATURE_COLUMNS,
    build_transaction_features,
)
from fraud_detection.models.baselines import build_baseline_models
from fraud_detection.models.evaluation import (
    evaluate_binary_scores,
    select_f1_threshold,
)
from fraud_detection.models.splitting import chronological_train_validation_split

LOGGER = logging.getLogger("fraud_detection.baselines")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def train_and_evaluate(train_csv: Path, output_json: Path) -> dict[str, Any]:
    transactions = load_labeled_transactions(train_csv)
    training_rows, validation_rows = chronological_train_validation_split(
        transactions
    )
    train_features, train_labels = build_transaction_features(training_rows)
    validation_features, validation_labels = build_transaction_features(
        validation_rows
    )
    models = build_baseline_models(train_labels.to_numpy())

    results: dict[str, Any] = {
        "dataset": {
            "filename": train_csv.name,
            "size_bytes": train_csv.stat().st_size,
            "sha256": sha256_file(train_csv),
        },
        "environment": {
            "python": platform.python_version(),
            "numpy": version("numpy"),
            "pandas": version("pandas"),
            "scikit_learn": version("scikit-learn"),
            "xgboost": version("xgboost"),
        },
        "feature_columns": list(FEATURE_COLUMNS),
        "split": {
            "strategy": "chronological",
            "validation_fraction": 0.2,
            "threshold_selection": "validation F1; selected-threshold metrics are not independent",
            "training_rows": len(training_rows),
            "validation_rows": len(validation_rows),
            "training_end": str(training_rows["trans_date_trans_time"].max()),
            "validation_start": str(
                validation_rows["trans_date_trans_time"].min()
            ),
        },
        "validation_prevalence": float(validation_labels.mean()),
        "models": {},
    }
    for name, model in models.items():
        LOGGER.info("Fitting %s on %s rows", name, len(train_features))
        fit_start = time.perf_counter()
        model.fit(train_features, train_labels)
        fit_seconds = time.perf_counter() - fit_start
        predict_start = time.perf_counter()
        scores = model.predict_proba(validation_features)[:, 1]
        predict_seconds = time.perf_counter() - predict_start
        selected_threshold = select_f1_threshold(
            validation_labels.to_numpy(),
            scores,
        )
        results["models"][name] = {
            "score_note": "Uncalibrated positive-class scores; not probabilities for operational use.",
            "fit_seconds": fit_seconds,
            "validation_score_seconds": predict_seconds,
            "threshold_0_5": evaluate_binary_scores(
                validation_labels.to_numpy(),
                scores,
                0.5,
            ),
            "validation_f1_threshold": evaluate_binary_scores(
                validation_labels.to_numpy(),
                scores,
                selected_threshold,
            ),
        }
        LOGGER.info(
            "%s validation PR-AUC/AP=%.5f, F1-selected threshold=%.5f",
            name,
            results["models"][name]["threshold_0_5"][
                "pr_auc_average_precision"
            ],
            selected_threshold,
        )

    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(
        json.dumps(results, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return results


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare supervised fraud baselines on a temporal validation split."
    )
    parser.add_argument("--train-csv", type=Path, required=True)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("reports/baseline_metrics.json"),
    )
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    train_and_evaluate(args.train_csv, args.output)


if __name__ == "__main__":
    main()
