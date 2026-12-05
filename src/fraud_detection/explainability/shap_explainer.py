from typing import Any

import numpy as np
import shap


class ForestShapExplainer:
    """Explain the forest's raw positive-class probability, not calibrated risk."""

    def __init__(
        self,
        forest_pipeline: Any,
        background: np.ndarray,
        feature_names: list[str],
    ) -> None:
        self._feature_names = feature_names
        self._explainer = shap.TreeExplainer(
            forest_pipeline.named_steps["classifier"],
            data=background,
            model_output="probability",
            feature_perturbation="interventional",
            feature_names=feature_names,
        )

    @staticmethod
    def _display_name(feature_name: str) -> str:
        if feature_name.startswith("numeric__"):
            return feature_name.removeprefix("numeric__").replace("_", " ")
        category_prefix = "category__category_"
        if feature_name.startswith(category_prefix):
            return f"merchant category: {feature_name.removeprefix(category_prefix)}"
        return feature_name.replace("__", " ").replace("_", " ")

    @staticmethod
    def _positive_class_values(values: Any) -> np.ndarray:
        if isinstance(values, list):
            if len(values) < 2:
                raise ValueError("SHAP output did not include a positive class")
            return np.asarray(values[1], dtype=float)
        array = np.asarray(values, dtype=float)
        if array.ndim == 3:
            if array.shape[-1] < 2:
                raise ValueError("SHAP output did not include a positive class")
            return array[:, :, 1]
        if array.ndim == 2:
            return array
        raise ValueError("Unexpected SHAP output dimensions")

    def explain(self, transformed_features: np.ndarray) -> dict[str, Any]:
        values = self._positive_class_values(
            self._explainer.shap_values(transformed_features)
        )
        if values.shape != (len(transformed_features), len(self._feature_names)):
            raise ValueError("SHAP feature values do not match the model feature schema")
        contributions = values[0]
        top_indices = np.argsort(np.abs(contributions))[::-1][:5]
        expected = np.asarray(self._explainer.expected_value, dtype=float).reshape(-1)
        baseline = float(expected[1] if expected.size > 1 else expected[0])
        return {
            "explained_output": (
                "Uncalibrated Random Forest positive-class probability; SHAP "
                "contributions are not calibrated fraud probabilities."
            ),
            "expected_value": baseline,
            "top_features": [
                {
                    "feature": self._display_name(self._feature_names[index]),
                    "contribution": float(contributions[index]),
                    "direction": (
                        "increased"
                        if contributions[index] > 0
                        else "decreased"
                        if contributions[index] < 0
                        else "no material change"
                    ),
                }
                for index in top_indices
            ],
        }
