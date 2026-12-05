from datetime import datetime
import hashlib
import json
import threading

from fastapi.testclient import TestClient

from fraud_detection.api.main import create_app
from fraud_detection.db.models import Base
from fraud_detection.db.session import create_database_engine
from fraud_detection.features.behavioral import BehavioralProfileEngine

PROFILE_SECRET = b"api-test-secret-with-at-least-thirty-two-bytes"


class FakeScoringService:
    model_version = "test-model-v1"
    metrics = {"calibration": {"test_metrics": {"roc_auc": 0.9}}}

    def __init__(self) -> None:
        self.profile_lock = threading.RLock()
        self.behavior_engine = BehavioralProfileEngine(min_history=1)

    @staticmethod
    def profile_key(profile_id: str | None) -> str | None:
        if profile_id is None:
            return None
        return hashlib.sha256(profile_id.encode()).hexdigest()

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
        value = json.dumps(
            [
                event_id,
                event_time.isoformat(),
                amount,
                currency,
                category,
                self.profile_key(profile_id),
            ]
        )
        return hashlib.sha256(value.encode()).hexdigest()

    def warm_profile(self, profile_key, history) -> None:
        for event_time, amount, category in history:
            if event_time.tzinfo is None:
                from datetime import timezone

                event_time = event_time.replace(tzinfo=timezone.utc)
            self.behavior_engine.observe(
                profile_key,
                event_time,
                amount,
                category,
            )

    def score_transaction(self, **payload):
        profile_key = self.profile_key(payload["profile_id"])
        assessment = (
            self.behavior_engine.score(
                profile_key,
                payload["event_time"],
                payload["amount"],
                payload["category"],
            )
            if profile_key
            else None
        )
        return {
            "event_id": payload["event_id"],
            "event_time": payload["event_time"],
            "amount": payload["amount"],
            "currency": payload["currency"],
            "category": payload["category"],
            "profile_key": profile_key,
            "request_fingerprint": payload["fingerprint"],
            "fraud_probability": 0.85,
            "anomaly_score": 90.0,
            "behavior_deviation_score": (
                assessment.behavior_deviation_score if assessment else None
            ),
            "behavior_components": {
                "amount_deviation": None,
                "hour_deviation": None,
                "category_deviation": None,
                "frequency_deviation": None,
                "recent_transactions_1h": 0,
                "history_count": assessment.history_count if assessment else 0,
                "cold_start": assessment.cold_start if assessment else True,
            },
            "risk_score": 85,
            "risk_band": "critical",
            "explanation": {"top_features": []},
            "source": payload["source"],
            "model_version": self.model_version,
            "profile_summary": self.profile_summary(profile_key) if profile_key else None,
        }

    def commit_profile(self, result) -> None:
        if result["profile_key"]:
            self.behavior_engine.observe(
                result["profile_key"],
                result["event_time"],
                result["amount"],
                result["category"],
            )
            result["profile_summary"] = self.profile_summary(result["profile_key"])

    def profile_summary(self, profile_key):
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


def build_test_client(tmp_path) -> TestClient:
    database_path = tmp_path / "api-test.sqlite"
    engine = create_database_engine(f"sqlite:///{database_path}")
    Base.metadata.create_all(engine)
    app = create_app(
        database_url=f"sqlite:///{database_path}",
        profile_hmac_secret=PROFILE_SECRET,
        scoring_service=FakeScoringService(),
    )
    return TestClient(app)


def test_local_dashboard_loopback_origins_are_allowed(tmp_path, monkeypatch):
    monkeypatch.delenv("CORS_ORIGINS", raising=False)
    client = build_test_client(tmp_path)
    for origin in ("http://localhost:5173", "http://127.0.0.1:5173"):
        response = client.options(
            "/api/v1/transactions/score",
            headers={
                "Origin": origin,
                "Access-Control-Request-Method": "POST",
                "Access-Control-Request-Headers": "content-type",
            },
        )
        assert response.status_code == 200
        assert response.headers["access-control-allow-origin"] == origin


def transaction_payload(**updates):
    payload = {
        "event_id": "event-001",
        "event_time": "2020-01-01T12:00:00Z",
        "amount": 42.5,
        "currency": "USD",
        "category": "grocery",
        "profile_id": "synthetic-profile-7",
        "source": "simulator",
    }
    return {**payload, **updates}


def test_score_endpoint_persists_idempotently_and_creates_alert(tmp_path) -> None:
    with build_test_client(tmp_path) as client:
        first = client.post(
            "/api/v1/transactions/score",
            json=transaction_payload(),
        )
        repeated = client.post(
            "/api/v1/transactions/score",
            json=transaction_payload(),
        )
        summary = client.get("/api/v1/metrics/summary")
        alerts = client.get("/api/v1/alerts")

    assert first.status_code == 201
    assert first.json()["risk_band"] == "critical"
    assert first.json()["profile_summary"]["history_count"] == 1
    assert repeated.status_code == 200
    assert summary.json()["total_transactions"] == 1
    assert summary.json()["high_risk_transactions"] == 1
    assert summary.json()["risk_distribution"]["critical"] == 1
    assert alerts.json()["items"][0]["status"] == "new"


def test_same_event_id_with_different_input_is_conflict(tmp_path) -> None:
    with build_test_client(tmp_path) as client:
        first = client.post(
            "/api/v1/transactions/score",
            json=transaction_payload(),
        )
        conflict = client.post(
            "/api/v1/transactions/score",
            json=transaction_payload(amount=99.0),
        )

    assert first.status_code == 201
    assert conflict.status_code == 409


def test_api_validates_timezone_and_alert_review(tmp_path) -> None:
    with build_test_client(tmp_path) as client:
        invalid = client.post(
            "/api/v1/transactions/score",
            json=transaction_payload(event_time="2020-01-01T12:00:00"),
        )
        created = client.post(
            "/api/v1/transactions/score",
            json=transaction_payload(),
        )
        alert_id = client.get("/api/v1/alerts").json()["items"][0]["id"]
        reviewed = client.patch(
            f"/api/v1/alerts/{alert_id}",
            json={"status": "confirmed_fraud", "review_note": "Reviewed in test"},
        )

    assert invalid.status_code == 422
    assert created.status_code == 201
    assert reviewed.status_code == 200
    assert reviewed.json()["status"] == "confirmed_fraud"


def test_health_and_model_metrics_endpoints(tmp_path) -> None:
    with build_test_client(tmp_path) as client:
        health = client.get("/health")
        metrics = client.get("/api/v1/models/metrics")

    assert health.status_code == 200
    assert health.json()["database"] == "connected"
    assert metrics.json()["calibration"]["test_metrics"]["roc_auc"] == 0.9
