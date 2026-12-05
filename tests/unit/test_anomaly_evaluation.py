import numpy as np
import pytest

from fraud_detection.models.evaluation import evaluate_ranking_scores


def test_ranking_metrics_accept_unbounded_anomaly_scores() -> None:
    metrics = evaluate_ranking_scores(
        np.array([0, 0, 1, 1]),
        np.array([-3.0, -1.0, 2.0, 5.0]),
    )

    assert metrics["roc_auc"] == 1.0
    assert metrics["pr_auc_average_precision"] == 1.0


def test_ranking_metrics_reject_non_finite_scores() -> None:
    with pytest.raises(ValueError, match="finite"):
        evaluate_ranking_scores(
            np.array([0, 1]),
            np.array([0.0, np.inf]),
        )
