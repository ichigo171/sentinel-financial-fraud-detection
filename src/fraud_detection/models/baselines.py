import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from fraud_detection.features.preprocessing import build_preprocessor

RANDOM_STATE = 42


def build_baseline_models(
    training_labels: np.ndarray,
) -> dict[str, Pipeline]:
    """Create comparable pipelines with all preprocessing fit on training data."""
    labels = np.asarray(training_labels)
    if labels.ndim != 1 or len(labels) == 0 or not np.isin(labels, (0, 1)).all():
        raise ValueError("Training labels must be a non-empty binary array")
    positive = int(np.count_nonzero(labels == 1))
    negative = int(np.count_nonzero(labels == 0))
    if positive == 0 or negative == 0:
        raise ValueError("Training labels must contain both classes")

    scale_pos_weight = negative / positive

    return {
        "logistic_regression": Pipeline(
            [
                ("preprocess", build_preprocessor(scale_numeric=True)),
                (
                    "classifier",
                    LogisticRegression(
                        class_weight="balanced",
                        max_iter=300,
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
        "random_forest": Pipeline(
            [
                ("preprocess", build_preprocessor(scale_numeric=False)),
                (
                    "classifier",
                    RandomForestClassifier(
                        n_estimators=100,
                        min_samples_leaf=2,
                        class_weight="balanced_subsample",
                        n_jobs=4,
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
        "xgboost": Pipeline(
            [
                ("preprocess", build_preprocessor(scale_numeric=False)),
                (
                    "classifier",
                    XGBClassifier(
                        n_estimators=150,
                        max_depth=6,
                        learning_rate=0.08,
                        subsample=0.8,
                        colsample_bytree=0.8,
                        reg_lambda=1.0,
                        scale_pos_weight=scale_pos_weight,
                        objective="binary:logistic",
                        eval_metric="aucpr",
                        tree_method="hist",
                        n_jobs=4,
                        random_state=RANDOM_STATE,
                        verbosity=0,
                    ),
                ),
            ]
        ),
    }
