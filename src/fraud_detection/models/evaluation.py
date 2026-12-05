import numpy as np
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)


def evaluate_ranking_scores(
    labels: np.ndarray,
    anomaly_scores: np.ndarray,
) -> dict[str, float]:
    """Evaluate rankings from raw anomaly scores without treating them as probabilities."""
    labels = np.asarray(labels)
    anomaly_scores = np.asarray(anomaly_scores, dtype=float)
    if (
        labels.ndim != 1
        or anomaly_scores.ndim != 1
        or len(labels) != len(anomaly_scores)
    ):
        raise ValueError("Labels and scores must be one-dimensional and equally sized")
    if len(labels) == 0 or not np.isin(labels, (0, 1)).all():
        raise ValueError("Labels must be non-empty binary values 0 or 1")
    if not np.isfinite(anomaly_scores).all():
        raise ValueError("Anomaly scores must be finite")
    if np.unique(labels).size != 2:
        raise ValueError("Evaluation requires both positive and negative labels")

    return {
        "roc_auc": float(roc_auc_score(labels, anomaly_scores)),
        "pr_auc_average_precision": float(
            average_precision_score(labels, anomaly_scores)
        ),
    }


def _validate_binary_scores(
    labels: np.ndarray,
    scores: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    labels = np.asarray(labels)
    scores = np.asarray(scores, dtype=float)
    if labels.ndim != 1 or scores.ndim != 1 or len(labels) != len(scores):
        raise ValueError("Labels and scores must be one-dimensional and equally sized")
    if len(labels) == 0 or not np.isin(labels, (0, 1)).all():
        raise ValueError("Labels must be non-empty binary values 0 or 1")
    if not np.isfinite(scores).all() or ((scores < 0) | (scores > 1)).any():
        raise ValueError("Scores must be finite values in [0, 1]")
    if np.unique(labels).size != 2:
        raise ValueError("Evaluation requires both positive and negative labels")
    return labels.astype("int8"), scores


def select_f1_threshold(labels: np.ndarray, scores: np.ndarray) -> float:
    """Choose a threshold by validation-set F1; do not use on the final test set."""
    labels, scores = _validate_binary_scores(labels, scores)
    precision, recall, thresholds = precision_recall_curve(labels, scores)
    if thresholds.size == 0:
        raise ValueError("Cannot select a threshold without score variation")

    f1_values = (
        2 * precision[:-1] * recall[:-1] / (precision[:-1] + recall[:-1] + 1e-12)
    )
    return float(thresholds[int(np.argmax(f1_values))])


def evaluate_binary_scores(
    labels: np.ndarray,
    scores: np.ndarray,
    threshold: float,
) -> dict[str, float | int | list[list[int]]]:
    labels, scores = _validate_binary_scores(labels, scores)
    if not np.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError("Threshold must be finite and in [0, 1]")

    predictions = (scores >= threshold).astype("int8")
    tn, fp, fn, tp = confusion_matrix(labels, predictions, labels=(0, 1)).ravel()
    return {
        "threshold": float(threshold),
        "precision": float(precision_score(labels, predictions, zero_division=0)),
        "recall": float(recall_score(labels, predictions, zero_division=0)),
        "f1": float(f1_score(labels, predictions, zero_division=0)),
        "roc_auc": float(roc_auc_score(labels, scores)),
        "pr_auc_average_precision": float(average_precision_score(labels, scores)),
        "false_positive_rate": float(fp / (fp + tn)),
        "confusion_matrix": [[int(tn), int(fp)], [int(fn), int(tp)]],
    }
