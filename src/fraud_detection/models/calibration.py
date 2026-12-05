import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.pipeline import Pipeline


def fit_temporal_sigmoid_calibrator(
    estimator: Pipeline,
    training_features,
    training_labels: np.ndarray,
    calibration_features,
    calibration_labels: np.ndarray,
) -> CalibratedClassifierCV:
    """Fit the estimator on the earlier segment and sigmoid calibration later."""
    training_labels = np.asarray(training_labels)
    calibration_labels = np.asarray(calibration_labels)
    if training_features.empty or calibration_features.empty:
        raise ValueError("Training and calibration partitions must be non-empty")
    if len(training_features) != len(training_labels):
        raise ValueError("Training features and labels must have equal lengths")
    if len(calibration_features) != len(calibration_labels):
        raise ValueError("Calibration features and labels must have equal lengths")
    if not np.isin(training_labels, (0, 1)).all() or not np.isin(
        calibration_labels,
        (0, 1),
    ).all():
        raise ValueError("Training and calibration labels must be binary")
    if np.unique(training_labels).size != 2 or np.unique(
        calibration_labels
    ).size != 2:
        raise ValueError("Both partitions must contain both fraud classes")

    features = pd.concat(
        [training_features, calibration_features],
        axis=0,
    )
    labels = np.concatenate([training_labels, calibration_labels])
    split = (
        np.arange(len(training_features)),
        np.arange(len(training_features), len(features)),
    )
    calibrated_model = CalibratedClassifierCV(
        estimator=estimator,
        method="sigmoid",
        cv=[split],
        ensemble=True,
    )
    return calibrated_model.fit(features, labels)
