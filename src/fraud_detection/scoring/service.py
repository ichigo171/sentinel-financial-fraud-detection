from datetime import datetime, timezone
import hashlib
import json
import threading
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from fraud_detection.data.profile_identity import pseudonymize_profile_id
from fraud_detection.explainability.shap_explainer import ForestShapExplainer
from fraud_detection.features.behavioral import BehavioralProfileEngine
from fraud_detection.features.transaction import (
    FEATURE_COLUMNS,
    build_inference_features,
)
from fraud_detection.scoring.risk import score_risk


class ScoringService:
    def __init__(
        self,
        bundle_path: Path,
        profile_hmac_secret: bytes,
        *,
        behavior_engine: BehavioralProfileEngine | None = None,
    ) -> None:
        if len(profile_hmac_secret) < 32:
            raise ValueError("Profile HMAC secret must contain at least 32 bytes")
        bundle = joblib.load(bundle_path)
        if not isinstance(bundle, dict) or bundle.get("format_version") != 1:
            raise ValueError("Model bundle has an unsupported format")
        required = {
            "model_version",
            "feature_columns",
            "calibrated_model",
            "fitted_forest",
            "preprocessor",
            "anomaly_model",
            "training_anomaly_reference",
            "shap_background",
            "shap_feature_names",
            "metrics",
        }
        missing = required.difference(bundle)
        if missing:
            raise ValueError(
                f"Model bundle is missing fields: {', '.join(sorted(missing))}"
            )
        if tuple(bundle["feature_columns"]) != FEATURE_COLUMNS:
            raise ValueError("Model bundle feature schema does not match this service")

        self._profile_hmac_secret = profile_hmac_secret
        self.model_version = str(bundle["model_version"])
        self.metrics = bundle["metrics"]
        self._calibrated_model = bundle["calibrated_model"]
        self._fitted_forest = bundle["fitted_forest"]
        self._preprocessor = bundle["preprocessor"]
        self._anomaly_model = bundle["anomaly_model"]
        self._anomaly_reference = np.asarray(
            bundle["training_anomaly_reference"],
            dtype=float,
        )
        if (
            self._anomaly_reference.ndim != 1
            or not len(self._anomaly_reference)
            or not np.isfinite(self._anomaly_reference).all()
        ):
            raise ValueError("Model bundle anomaly reference is invalid")
        self._explainer = ForestShapExplainer(
            self._fitted_forest,
            np.asarray(bundle["shap_background"], dtype=float),
            list(bundle["shap_feature_names"]),
        )
        self.behavior_engine = behavior_engine or BehavioralProfileEngine()
        self.profile_lock = threading.RLock()

    def profile_key(self, profile_id: str | None) -> str | None:
        if profile_id is None:
            return None
        return pseudonymize_profile_id(profile_id, self._profile_hmac_secret)

    def request_fingerprint(
        self,
        *,
        event_id: str,
        event_time: datetime,
        amount: float,
        currency: str,
        category: str,
        profile_id: str | None,
    ) -> str:
        body = {
            "event_id": event_id,
            "event_time": event_time.isoformat(),
            "amount": float(amount),
            "currency": currency,
            "category": category,
            "profile_key": self.profile_key(profile_id),
        }
        serialized = json.dumps(body, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(serialized.encode("utf-8")).hexdigest()

    def score_transaction(
        self,
        *,
        event_id: str,
        event_time: datetime,
        amount: float,
        currency: str,
        category: str,
        profile_id: str | None,
        source: str,
        fingerprint: str,
    ) -> dict[str, Any]:
        inference_row = pd.DataFrame(
            [
                {
                    "trans_date_trans_time": event_time,
                    "amt": amount,
                    "category": category,
                }
            ]
        )
        features = build_inference_features(inference_row)
        fraud_probability = float(
            self._calibrated_model.predict_proba(features)[0, 1]
        )
        risk = score_risk(fraud_probability)
        transformed = self._preprocessor.transform(features)
        anomaly_raw = float(-self._anomaly_model.score_samples(transformed)[0])
        anomaly_score = float(
            np.searchsorted(
                self._anomaly_reference,
                anomaly_raw,
                side="right",
            )
            / len(self._anomaly_reference)
            * 100
        )

        profile_key = self.profile_key(profile_id)
        assessment = (
            self.behavior_engine.score(
                profile_key,
                event_time,
                amount,
                category,
            )
            if profile_key is not None
            else None
        )
        behavior_components = (
            {
                "amount_deviation": assessment.amount_deviation,
                "hour_deviation": assessment.hour_deviation,
                "category_deviation": assessment.category_deviation,
                "frequency_deviation": assessment.frequency_deviation,
                "recent_transactions_1h": assessment.recent_transactions_1h,
                "history_count": assessment.history_count,
                "cold_start": assessment.cold_start,
            }
            if assessment is not None
            else {
                "amount_deviation": None,
                "hour_deviation": None,
                "category_deviation": None,
                "frequency_deviation": None,
                "recent_transactions_1h": 0,
                "history_count": 0,
                "cold_start": True,
            }
        )
        explanation = (
            self._explainer.explain(transformed)
            if risk.risk_score >= 30
            else None
        )
        summary = (
            self.behavior_engine.summarize(profile_key)
            if profile_key is not None
            else None
        )
        return {
            "event_id": event_id,
            "event_time": event_time,
            "amount": float(amount),
            "currency": currency,
            "category": category,
            "profile_key": profile_key,
            "request_fingerprint": fingerprint,
            "fraud_probability": risk.fraud_probability,
            "anomaly_score": anomaly_score,
            "behavior_deviation_score": (
                assessment.behavior_deviation_score
                if assessment is not None
                else None
            ),
            "behavior_components": behavior_components,
            "risk_score": risk.risk_score,
            "risk_band": risk.risk_band,
            "explanation": explanation,
            "source": source,
            "model_version": self.model_version,
            "profile_summary": (
                {
                    "history_count": summary.history_count,
                    "mean_amount": summary.mean_amount,
                    "mean_transactions_per_hour": (
                        summary.mean_transactions_per_hour
                    ),
                    "typical_hour": summary.typical_hour,
                    "common_category": summary.common_category,
                }
                if summary is not None
                else None
            ),
        }

    def commit_profile(self, result: dict[str, Any]) -> None:
        profile_key = result["profile_key"]
        if profile_key is not None:
            self.behavior_engine.observe(
                profile_key,
                result["event_time"],
                result["amount"],
                result["category"],
            )
            result["profile_summary"] = self.profile_summary(profile_key)

    def warm_profile(
        self,
        profile_key: str,
        history: list[tuple[datetime, float, str]],
    ) -> None:
        if self.behavior_engine.has_profile(profile_key):
            return
        for event_time, amount, category in history:
            if event_time.tzinfo is None:
                event_time = event_time.replace(tzinfo=timezone.utc)
            self.behavior_engine.observe(
                profile_key,
                event_time,
                amount,
                category,
            )

    def profile_summary(self, profile_key: str) -> dict[str, Any] | None:
        summary = self.behavior_engine.summarize(profile_key)
        if summary is None:
            return None
        return {
            "history_count": summary.history_count,
            "mean_amount": summary.mean_amount,
            "mean_transactions_per_hour": summary.mean_transactions_per_hour,
            "typical_hour": summary.typical_hour,
            "common_category": summary.common_category,
        }
