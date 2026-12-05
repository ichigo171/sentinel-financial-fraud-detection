import argparse
import json
import logging
import os
from pathlib import Path
from typing import Any

import pandas as pd

from fraud_detection.data.profile_identity import (
    PROFILE_KEY_COLUMN,
    load_transactions_with_profile_keys,
)
from fraud_detection.features.behavioral import BehavioralProfileEngine
from fraud_detection.models.evaluation import evaluate_ranking_scores
from fraud_detection.models.splitting import chronological_train_validation_split

LOGGER = logging.getLogger("fraud_detection.behavioral")
EVENT_COLUMNS = (
    PROFILE_KEY_COLUMN,
    "trans_date_trans_time",
    "amt",
    "category",
)


SCORE_COMPONENTS = (
    "amount_deviation",
    "hour_deviation",
    "category_deviation",
    "frequency_deviation",
    "behavior_deviation_score",
)


def _process_history(
    engine: BehavioralProfileEngine,
    events: pd.DataFrame,
    *,
    collect_scores: bool,
) -> tuple[dict[str, list[float | None]], int]:
    assessments: dict[str, list[float | None]] = {
        name: [] for name in SCORE_COMPONENTS
    }
    cold_start_count = 0
    for profile_key, timestamp, amount, category in events.itertuples(
        index=False,
        name=None,
    ):
        if not collect_scores:
            engine.observe(
                profile_key,
                timestamp,
                amount,
                category,
            )
            continue
        assessment = engine.score_and_update(
            profile_key,
            timestamp,
            amount,
            category,
        )
        cold_start_count += int(assessment.cold_start)
        for name in SCORE_COMPONENTS:
            assessments[name].append(getattr(assessment, name))
    return assessments, cold_start_count


def evaluate_behavioral_profiles(
    train_csv: Path,
    output_json: Path,
    *,
    profile_hmac_secret: bytes,
) -> dict[str, Any]:
    transactions = load_transactions_with_profile_keys(
        train_csv,
        profile_hmac_secret,
    )
    training_rows, validation_rows = chronological_train_validation_split(
        transactions
    )
    timestamp_column = "trans_date_trans_time"
    training_rows = training_rows.copy()
    validation_rows = validation_rows.copy()
    training_rows[timestamp_column] = pd.to_datetime(
        training_rows[timestamp_column],
        format="mixed",
        utc=True,
    )
    validation_rows[timestamp_column] = pd.to_datetime(
        validation_rows[timestamp_column],
        format="mixed",
        utc=True,
    )
    training_rows = training_rows.sort_values(
        timestamp_column,
        kind="stable",
    )
    validation_rows = validation_rows.sort_values(
        timestamp_column,
        kind="stable",
    )

    engine = BehavioralProfileEngine()
    LOGGER.info("Warm profile history on %s training transactions", len(training_rows))
    _, training_cold_start_count = _process_history(
        engine,
        training_rows.loc[:, EVENT_COLUMNS],
        collect_scores=False,
    )

    LOGGER.info("Score %s validation transactions", len(validation_rows))
    component_scores, validation_cold_start_count = _process_history(
        engine,
        validation_rows.loc[:, EVENT_COLUMNS],
        collect_scores=True,
    )

    validation_labels = validation_rows["is_fraud"].to_numpy()
    aggregate_scores = pd.Series(
        component_scores["behavior_deviation_score"],
        dtype="float64",
    )
    aggregate_evaluable = aggregate_scores.notna().to_numpy()
    component_metrics: dict[str, Any] = {}
    for name, scores in component_scores.items():
        score_series = pd.Series(scores, dtype="float64")
        evaluable = score_series.notna().to_numpy()
        component_metrics[name] = (
            evaluate_ranking_scores(
                validation_labels[evaluable],
                score_series[evaluable].to_numpy(),
            )
            if evaluable.any()
            else None
        )
    report: dict[str, Any] = {
        "dataset_filename": train_csv.name,
        "profile_key": "HMAC-SHA256 of synthetic card ID; raw ID not retained",
        "profile_method": {
            "minimum_history": engine.min_history,
            "maximum_history": engine.max_history,
            "frequency_window_hours": 1,
            "components": [
                "two-sided empirical amount deviation",
                "historical hour rarity",
                "historical category rarity",
                "upper-tail rarity of prior one-hour transaction count",
            ],
            "aggregate": "maximum component deviation; an uncalibrated 0-100 index, not a probability",
        },
        "split": {
            "strategy": "chronological",
            "training_rows": len(training_rows),
            "validation_rows": len(validation_rows),
            "training_end": str(training_rows[timestamp_column].max()),
            "validation_start": str(validation_rows[timestamp_column].min()),
        },
        "training_cold_start_rate": (
            training_cold_start_count / len(training_rows)
        ),
        "validation_cold_start_rows": validation_cold_start_count,
        "validation_cold_start_rate": (
            validation_cold_start_count / len(validation_rows)
        ),
        "validation_evaluable_rows": int(aggregate_evaluable.sum()),
        "validation_coverage": float(aggregate_evaluable.mean()),
        "validation_prevalence": float(validation_labels.mean()),
        "validation_component_ranking_metrics": component_metrics,
        "profile_count": engine.profile_count,
        "limitations": [
            "The dataset and profile identifiers are synthetic; this does not establish real-customer behavior.",
            "The deviation index is not probability-calibrated and should not be combined with classifier probabilities yet.",
            "Profile metrics use labels only after behavior scores have been generated.",
        ],
    }
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate prequential customer behavior profiles."
    )
    parser.add_argument("--train-csv", type=Path, required=True)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("reports/behavioral_metrics.json"),
    )
    parser.add_argument(
        "--profile-key-env",
        default="BEHAVIOR_PROFILE_HMAC_KEY",
        help="Environment variable containing a local HMAC key of at least 32 bytes.",
    )
    args = parser.parse_args()

    secret_value = os.environ.get(args.profile_key_env)
    if secret_value is None:
        parser.error(
            f"Set {args.profile_key_env} locally; do not put the key in source control."
        )
    profile_hmac_secret = secret_value.encode("utf-8")

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    evaluate_behavioral_profiles(
        args.train_csv,
        args.output,
        profile_hmac_secret=profile_hmac_secret,
    )


if __name__ == "__main__":
    main()
