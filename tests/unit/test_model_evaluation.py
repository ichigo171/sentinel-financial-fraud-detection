import numpy as np
import pandas as pd
import pytest

from fraud_detection.models.evaluation import (
    evaluate_binary_scores,
    select_f1_threshold,
)
from fraud_detection.models.splitting import chronological_train_validation_split


def test_temporal_split_keeps_equal_timestamps_together() -> None:
    transactions = pd.DataFrame(
        {
            "trans_date_trans_time": [
                "2020-01-03",
                "2020-01-01",
                "2020-01-02",
                "2020-01-02",
            ],
            "is_fraud": [0, 0, 1, 0],
        },
        index=[8, 3, 5, 6],
    )

    training, validation = chronological_train_validation_split(
        transactions,
        validation_fraction=0.5,
    )

    assert pd.to_datetime(training["trans_date_trans_time"]).max() < pd.to_datetime(
        validation["trans_date_trans_time"]
    ).min()
    assert set(training.index).isdisjoint(validation.index)
    assert len(training) + len(validation) == len(transactions)


def test_validation_threshold_is_selected_by_f1() -> None:
    labels = np.array([0, 0, 1, 1])
    scores = np.array([0.1, 0.4, 0.35, 0.8])

    threshold = select_f1_threshold(labels, scores)

    metrics = evaluate_binary_scores(labels, scores, threshold)
    assert threshold == pytest.approx(0.35)
    assert metrics["recall"] == 1.0
    assert metrics["f1"] == pytest.approx(0.8)


def test_evaluation_reports_false_positive_rate_and_confusion_matrix() -> None:
    metrics = evaluate_binary_scores(
        np.array([0, 0, 0, 1]),
        np.array([0.1, 0.8, 0.2, 0.7]),
        threshold=0.5,
    )

    assert metrics["confusion_matrix"] == [[2, 1], [0, 1]]
    assert metrics["false_positive_rate"] == pytest.approx(1 / 3)
    assert metrics["pr_auc_average_precision"] == pytest.approx(0.5)


def test_evaluation_rejects_one_class_holdout() -> None:
    with pytest.raises(ValueError, match="both positive and negative"):
        evaluate_binary_scores(
            np.array([0, 0, 0]),
            np.array([0.1, 0.2, 0.3]),
            threshold=0.5,
        )
