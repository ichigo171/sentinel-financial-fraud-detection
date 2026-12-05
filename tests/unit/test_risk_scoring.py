import numpy as np
import pandas as pd
import pytest
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from fraud_detection.explainability.shap_explainer import ForestShapExplainer
from fraud_detection.models.calibration import fit_temporal_sigmoid_calibrator
from fraud_detection.scoring.evaluation import evaluate_calibrated_probabilities
from fraud_detection.scoring.risk import score_risk


@pytest.mark.parametrize(
    ("probability", "score", "band"),
    [
        (0.0, 0, "low"),
        (0.299, 29, "low"),
        (0.3, 30, "medium"),
        (0.599, 59, "medium"),
        (0.6, 60, "high"),
        (0.799, 79, "high"),
        (0.8, 80, "critical"),
        (1.0, 100, "critical"),
    ],
)
def test_probability_maps_to_documented_risk_band(
    probability: float,
    score: int,
    band: str,
) -> None:
    result = score_risk(probability)

    assert result.risk_score == score
    assert result.risk_band == band


@pytest.mark.parametrize("probability", [-0.01, 1.01, float("nan")])
def test_invalid_probability_is_rejected(probability: float) -> None:
    with pytest.raises(ValueError, match="in \\[0, 1\\]"):
        score_risk(probability)


def test_calibrator_fits_on_earlier_training_and_later_calibration_data() -> None:
    train_x = pd.DataFrame({"value": np.arange(20, dtype=float)})
    train_y = np.array([0, 1] * 10)
    calibration_x = pd.DataFrame({"value": np.arange(20, 40, dtype=float)})
    calibration_y = np.array([0, 1] * 10)
    estimator = Pipeline([("classifier", LogisticRegression())])

    calibrated = fit_temporal_sigmoid_calibrator(
        estimator,
        train_x,
        train_y,
        calibration_x,
        calibration_y,
    )
    probabilities = calibrated.predict_proba(calibration_x)[:, 1]

    assert np.isfinite(probabilities).all()
    assert ((probabilities >= 0) & (probabilities <= 1)).all()
    assert calibrated.calibrated_classifiers_[0].estimator.named_steps[
        "classifier"
    ].n_features_in_ == 1


def test_calibration_evaluation_reports_metrics_and_risk_bands() -> None:
    metrics = evaluate_calibrated_probabilities(
        np.array([0, 0, 1, 1]),
        np.array([0.1, 0.4, 0.7, 0.9]),
    )

    assert 0 <= metrics["brier_score"] <= 1
    assert metrics["roc_auc"] == 1.0
    assert metrics["risk_band_metrics"]["medium_or_above"]["alert_count"] == 3
    assert sum(
        item["count"] for item in metrics["calibration_bins"]
    ) == 4


def test_shap_explains_forest_output_without_claiming_calibration() -> None:
    features = pd.DataFrame(
        {
            "amount_log1p": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            "category": ["a", "a", "b", "b", "c", "c"],
        }
    )
    preprocessor = ColumnTransformer(
        [
            ("numeric", "passthrough", ["amount_log1p"]),
            (
                "category",
                OneHotEncoder(handle_unknown="ignore"),
                ["category"],
            ),
        ]
    )
    forest = Pipeline(
        [
            ("preprocess", preprocessor),
            ("classifier", RandomForestClassifier(n_estimators=5, random_state=1)),
        ]
    ).fit(features, np.array([0, 0, 0, 1, 1, 1]))
    transformed = preprocessor.transform(features)
    explainer = ForestShapExplainer(
        forest,
        transformed[:3],
        preprocessor.get_feature_names_out().tolist(),
    )

    explanation = explainer.explain(transformed[3:4])

    assert "Uncalibrated" in explanation["explained_output"]
    assert explanation["top_features"][0]["feature"] == "amount log1p"
    assert explanation["top_features"][0]["direction"] == "increased"
