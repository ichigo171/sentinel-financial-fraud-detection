import numpy as np
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    log_loss,
    roc_auc_score,
)


def evaluate_calibrated_probabilities(
    labels: np.ndarray,
    probabilities: np.ndarray,
) -> dict[str, object]:
    labels = np.asarray(labels)
    probabilities = np.asarray(probabilities, dtype=float)
    if (
        labels.ndim != 1
        or probabilities.ndim != 1
        or len(labels) != len(probabilities)
    ):
        raise ValueError("Labels and probabilities must be one-dimensional and aligned")
    if len(labels) == 0 or not np.isin(labels, (0, 1)).all():
        raise ValueError("Labels must be non-empty binary values")
    if np.unique(labels).size != 2:
        raise ValueError("Evaluation requires both fraud and non-fraud labels")
    if (
        not np.isfinite(probabilities).all()
        or ((probabilities < 0) | (probabilities > 1)).any()
    ):
        raise ValueError("Probabilities must be finite values in [0, 1]")

    risk_scores = np.floor(probabilities * 100).astype(int)
    band_thresholds = {
        "medium_or_above": 30,
        "high_or_above": 60,
        "critical": 80,
    }
    band_metrics = {}
    for band_name, threshold in band_thresholds.items():
        predictions = (risk_scores >= threshold).astype("int8")
        tn, fp, fn, tp = confusion_matrix(
            labels,
            predictions,
            labels=(0, 1),
        ).ravel()
        band_metrics[band_name] = {
            "precision": float(tp / (tp + fp)) if tp + fp else 0.0,
            "recall": float(tp / (tp + fn)) if tp + fn else 0.0,
            "false_positive_rate": float(fp / (fp + tn)),
            "alert_count": int(predictions.sum()),
            "confusion_matrix": [[int(tn), int(fp)], [int(fn), int(tp)]],
        }

    calibration_bins = []
    bin_edges = np.linspace(0, 1, 11)
    for lower, upper in zip(bin_edges[:-1], bin_edges[1:]):
        mask = (
            (probabilities >= lower)
            & (probabilities < upper if upper < 1 else probabilities <= upper)
        )
        if mask.any():
            calibration_bins.append(
                {
                    "lower_bound": float(lower),
                    "upper_bound": float(upper),
                    "count": int(mask.sum()),
                    "mean_predicted_probability": float(probabilities[mask].mean()),
                    "observed_fraud_rate": float(labels[mask].mean()),
                }
            )

    return {
        "roc_auc": float(roc_auc_score(labels, probabilities)),
        "pr_auc_average_precision": float(
            average_precision_score(labels, probabilities)
        ),
        "brier_score": float(brier_score_loss(labels, probabilities)),
        "log_loss": float(log_loss(labels, probabilities)),
        "calibration_bins": calibration_bins,
        "risk_band_metrics": band_metrics,
        "risk_score_mean": float(risk_scores.mean()),
    }
