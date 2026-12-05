from contextlib import asynccontextmanager
from datetime import datetime, timezone
import logging
import os
from pathlib import Path
from typing import Any

from fastapi import Depends, FastAPI, HTTPException, Query, Request, Response, status
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy import func, select, text
from sqlalchemy.exc import IntegrityError, SQLAlchemyError
from sqlalchemy.orm import Session

from fraud_detection.api.dependencies import get_scoring_service, get_session
from fraud_detection.api.schemas import (
    AlertReviewInput,
    TransactionInput,
    TransactionScoreResponse,
)
from fraud_detection.db.models import FraudAlert, ProfileSnapshot, ScoredTransaction
from fraud_detection.db.session import create_database_engine, create_session_factory
from fraud_detection.scoring.service import ScoringService

LOGGER = logging.getLogger("fraud_detection.api")
HIGH_RISK_SCORE_THRESHOLD = 60


def _transaction_response(record: ScoredTransaction) -> dict[str, Any]:
    return {
        "event_id": record.event_id,
        "event_time": record.event_time,
        "amount": record.amount,
        "currency": record.currency,
        "category": record.category,
        "fraud_probability": record.fraud_probability,
        "anomaly_score": record.anomaly_score,
        "behavior_deviation_score": record.behavior_deviation_score,
        "behavior_components": record.behavior_components or {},
        "risk_score": record.risk_score,
        "risk_band": record.risk_band,
        "explanation": record.explanation,
        "source": record.source,
        "model_version": record.model_version,
        "profile_summary": None,
    }


def _snapshot_from_result(result: dict[str, Any]) -> ProfileSnapshot | None:
    profile_key = result["profile_key"]
    summary = result["profile_summary"]
    if profile_key is None or summary is None:
        return None
    return ProfileSnapshot(
        profile_key=profile_key,
        as_of_time=result["event_time"],
        sample_count=int(summary["history_count"]),
        mean_amount=float(summary["mean_amount"]),
        mean_transactions_per_hour=float(
            summary["mean_transactions_per_hour"]
        ),
        typical_hour=int(summary["typical_hour"]),
        common_category=str(summary["common_category"]),
        feature_version="behavior-v1",
    )


def create_app(
    *,
    database_url: str | None = None,
    model_bundle_path: Path | None = None,
    profile_hmac_secret: bytes | None = None,
    scoring_service: Any | None = None,
) -> FastAPI:
    resolved_database_url = database_url or os.environ.get("DATABASE_URL")
    resolved_bundle = model_bundle_path or Path(
        os.environ.get("MODEL_BUNDLE_PATH", "artifacts/fraud_model.joblib")
    )
    secret_value = os.environ.get("BEHAVIOR_PROFILE_HMAC_KEY")
    resolved_secret = profile_hmac_secret or (
        secret_value.encode("utf-8") if secret_value is not None else None
    )

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if app.state.scoring_service is None and resolved_bundle.is_file():
            if resolved_secret is None:
                LOGGER.error("Model bundle exists but profile HMAC key is not configured")
            else:
                app.state.scoring_service = ScoringService(
                    resolved_bundle,
                    resolved_secret,
                )
        yield
        if app.state.database_engine is not None:
            app.state.database_engine.dispose()

    app = FastAPI(
        title="Financial Fraud Monitoring API",
        version="1.0.0",
        lifespan=lifespan,
    )
    app.state.scoring_service = scoring_service
    app.state.database_engine = (
        create_database_engine(resolved_database_url)
        if resolved_database_url
        else None
    )
    app.state.session_factory = (
        create_session_factory(app.state.database_engine)
        if app.state.database_engine is not None
        else None
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=os.environ.get(
            "CORS_ORIGINS",
            "http://localhost:5173,http://127.0.0.1:5173",
        ).split(","),
        allow_credentials=False,
        allow_methods=["GET", "POST", "PATCH"],
        allow_headers=["Content-Type"],
    )

    @app.get("/health")
    def health(
        request: Request,
        session: Session | None = Depends(get_session),
    ) -> dict[str, str]:
        service = request.app.state.scoring_service
        if service is None:
            raise HTTPException(status_code=503, detail="Model bundle is not loaded")
        if session is None:
            raise HTTPException(status_code=503, detail="Database is not configured")
        try:
            session.execute(text("SELECT 1"))
        except SQLAlchemyError as error:
            LOGGER.exception("Database health check failed")
            raise HTTPException(
                status_code=503,
                detail="Database is unavailable",
            ) from error
        return {
            "status": "ok",
            "model_version": service.model_version,
            "database": "connected",
        }

    @app.post(
        "/api/v1/transactions/score",
        response_model=TransactionScoreResponse,
        status_code=status.HTTP_201_CREATED,
    )
    def score_transaction(
        payload: TransactionInput,
        response: Response,
        service: ScoringService = Depends(get_scoring_service),
        session: Session = Depends(get_session),
    ) -> dict[str, Any]:
        with service.profile_lock:
            fingerprint = service.request_fingerprint(
                event_id=payload.event_id,
                event_time=payload.event_time,
                amount=payload.amount,
                currency=payload.currency,
                category=payload.category,
                profile_id=payload.profile_id,
            )
            existing = session.scalar(
                select(ScoredTransaction).where(
                    ScoredTransaction.event_id == payload.event_id
                )
            )
            if existing is not None:
                if existing.request_fingerprint != fingerprint:
                    raise HTTPException(
                        status_code=409,
                        detail="event_id already exists with different transaction data",
                    )
                response.status_code = status.HTTP_200_OK
                return _transaction_response(existing)

            profile_key = service.profile_key(payload.profile_id)
            if (
                profile_key is not None
                and not service.behavior_engine.has_profile(profile_key)
            ):
                prior_rows = session.scalars(
                    select(ScoredTransaction)
                    .where(
                        ScoredTransaction.profile_key == profile_key,
                        ScoredTransaction.event_time < payload.event_time,
                    )
                    .order_by(ScoredTransaction.event_time.desc())
                    .limit(10_000)
                ).all()
                history = [
                    (
                        record.event_time,
                        record.amount,
                        record.category,
                    )
                    for record in reversed(prior_rows)
                ]
                service.warm_profile(profile_key, history)

            result = service.score_transaction(
                event_id=payload.event_id,
                event_time=payload.event_time,
                amount=payload.amount,
                currency=payload.currency,
                category=payload.category,
                profile_id=payload.profile_id,
                source=payload.source,
                fingerprint=fingerprint,
            )
            record = ScoredTransaction(
                event_id=result["event_id"],
                request_fingerprint=result["request_fingerprint"],
                event_time=result["event_time"],
                amount=result["amount"],
                currency=result["currency"],
                category=result["category"],
                profile_key=result["profile_key"],
                fraud_probability=result["fraud_probability"],
                anomaly_score=result["anomaly_score"],
                behavior_deviation_score=result["behavior_deviation_score"],
                behavior_components=result["behavior_components"],
                risk_score=result["risk_score"],
                risk_band=result["risk_band"],
                explanation=result["explanation"],
                source=result["source"],
                model_version=result["model_version"],
            )
            session.add(record)
            if result["risk_score"] >= HIGH_RISK_SCORE_THRESHOLD:
                session.add(
                    FraudAlert(
                        transaction=record,
                        severity=result["risk_band"],
                    )
                )
            try:
                session.commit()
            except IntegrityError:
                session.rollback()
                existing = session.scalar(
                    select(ScoredTransaction).where(
                        ScoredTransaction.event_id == payload.event_id
                    )
                )
                if existing is not None and existing.request_fingerprint == fingerprint:
                    response.status_code = status.HTTP_200_OK
                    return _transaction_response(existing)
                raise HTTPException(
                    status_code=409,
                    detail="Transaction could not be stored because of a conflict",
                )
            except SQLAlchemyError as error:
                session.rollback()
                LOGGER.exception(
                    "Transaction persistence failed for event_id=%s",
                    payload.event_id,
                )
                raise HTTPException(
                    status_code=503,
                    detail="Transaction persistence failed",
                ) from error

            service.commit_profile(result)
            snapshot = _snapshot_from_result(result)
            if snapshot is not None:
                session.add(snapshot)
                try:
                    session.commit()
                except SQLAlchemyError as error:
                    session.rollback()
                    LOGGER.exception(
                        "Profile snapshot persistence failed for event_id=%s",
                        payload.event_id,
                    )
                    raise HTTPException(
                        status_code=503,
                        detail=(
                            "Transaction was stored, but its profile snapshot "
                            "could not be persisted"
                        ),
                    ) from error
            return result

    @app.get("/api/v1/transactions")
    def list_transactions(
        limit: int = Query(default=50, ge=1, le=200),
        offset: int = Query(default=0, ge=0),
        session: Session = Depends(get_session),
    ) -> dict[str, Any]:
        records = session.scalars(
            select(ScoredTransaction)
            .order_by(ScoredTransaction.event_time.desc())
            .offset(offset)
            .limit(limit)
        ).all()
        return {
            "items": [_transaction_response(record) for record in records],
            "limit": limit,
            "offset": offset,
        }

    @app.get("/api/v1/transactions/{event_id}")
    def get_transaction(
        event_id: str,
        session: Session = Depends(get_session),
    ) -> dict[str, Any]:
        record = session.scalar(
            select(ScoredTransaction).where(
                ScoredTransaction.event_id == event_id
            )
        )
        if record is None:
            raise HTTPException(status_code=404, detail="Transaction not found")
        result = _transaction_response(record)
        if record.profile_key is not None:
            snapshot = session.scalar(
                select(ProfileSnapshot)
                .where(ProfileSnapshot.profile_key == record.profile_key)
                .order_by(ProfileSnapshot.as_of_time.desc())
            )
            if snapshot is not None:
                result["profile_summary"] = {
                    "history_count": snapshot.sample_count,
                    "mean_amount": snapshot.mean_amount,
                    "mean_transactions_per_hour": (
                        snapshot.mean_transactions_per_hour
                    ),
                    "typical_hour": snapshot.typical_hour,
                    "common_category": snapshot.common_category,
                }
        return result

    @app.get("/api/v1/alerts")
    def list_alerts(
        status_filter: str | None = Query(default=None, alias="status"),
        limit: int = Query(default=50, ge=1, le=200),
        offset: int = Query(default=0, ge=0),
        session: Session = Depends(get_session),
    ) -> dict[str, Any]:
        query = (
            select(FraudAlert, ScoredTransaction)
            .join(
                ScoredTransaction,
                FraudAlert.transaction_id == ScoredTransaction.id,
            )
            .order_by(FraudAlert.created_at.desc())
        )
        if status_filter is not None:
            allowed = {"new", "reviewed", "confirmed_fraud", "false_positive"}
            if status_filter not in allowed:
                raise HTTPException(status_code=422, detail="Unsupported alert status")
            query = query.where(FraudAlert.status == status_filter)
        rows = session.execute(query.offset(offset).limit(limit)).all()
        return {
            "items": [
                {
                    "id": alert.id,
                    "status": alert.status,
                    "severity": alert.severity,
                    "review_note": alert.review_note,
                    "created_at": alert.created_at,
                    "transaction": _transaction_response(transaction),
                }
                for alert, transaction in rows
            ],
            "limit": limit,
            "offset": offset,
        }

    @app.patch("/api/v1/alerts/{alert_id}")
    def review_alert(
        alert_id: int,
        payload: AlertReviewInput,
        session: Session = Depends(get_session),
    ) -> dict[str, Any]:
        alert = session.get(FraudAlert, alert_id)
        if alert is None:
            raise HTTPException(status_code=404, detail="Alert not found")
        alert.status = payload.status
        alert.review_note = payload.review_note
        alert.updated_at = datetime.now(timezone.utc)
        try:
            session.commit()
        except SQLAlchemyError as error:
            session.rollback()
            LOGGER.exception("Alert review persistence failed for alert_id=%s", alert_id)
            raise HTTPException(
                status_code=503,
                detail="Alert review could not be persisted",
            ) from error
        return {
            "id": alert.id,
            "status": alert.status,
            "severity": alert.severity,
            "review_note": alert.review_note,
            "updated_at": alert.updated_at,
        }

    @app.get("/api/v1/profiles/{profile_key}")
    def get_profile(
        profile_key: str,
        request: Request,
        session: Session = Depends(get_session),
    ) -> dict[str, Any]:
        if len(profile_key) != 64 or any(
            character not in "0123456789abcdef"
            for character in profile_key.lower()
        ):
            raise HTTPException(status_code=422, detail="Invalid pseudonymous profile key")
        service = request.app.state.scoring_service
        if service is not None:
            summary = service.profile_summary(profile_key)
            if summary is not None:
                return {"profile_key": profile_key, **summary}
        snapshot = session.scalar(
            select(ProfileSnapshot)
            .where(ProfileSnapshot.profile_key == profile_key)
            .order_by(ProfileSnapshot.as_of_time.desc())
        )
        if snapshot is None:
            raise HTTPException(status_code=404, detail="Profile not found")
        return {
            "profile_key": profile_key,
            "history_count": snapshot.sample_count,
            "mean_amount": snapshot.mean_amount,
            "mean_transactions_per_hour": snapshot.mean_transactions_per_hour,
            "typical_hour": snapshot.typical_hour,
            "common_category": snapshot.common_category,
            "as_of_time": snapshot.as_of_time,
        }

    @app.get("/api/v1/metrics/summary")
    def metrics_summary(
        session: Session = Depends(get_session),
    ) -> dict[str, Any]:
        total = int(
            session.scalar(select(func.count(ScoredTransaction.id))) or 0
        )
        high_risk_count = int(
            session.scalar(
                select(func.count(ScoredTransaction.id)).where(
                    ScoredTransaction.risk_score >= HIGH_RISK_SCORE_THRESHOLD
                )
            )
            or 0
        )
        suspicious_value = float(
            session.scalar(
                select(func.coalesce(func.sum(ScoredTransaction.amount), 0.0)).where(
                    ScoredTransaction.risk_score >= HIGH_RISK_SCORE_THRESHOLD
                )
            )
            or 0.0
        )
        distribution_rows = session.execute(
            select(ScoredTransaction.risk_band, func.count(ScoredTransaction.id))
            .group_by(ScoredTransaction.risk_band)
        ).all()
        distribution = {
            band: 0 for band in ("low", "medium", "high", "critical")
        }
        distribution.update({band: int(count) for band, count in distribution_rows})
        return {
            "total_transactions": total,
            "high_risk_transactions": high_risk_count,
            "high_risk_rate": high_risk_count / total if total else 0.0,
            "suspicious_transaction_value": suspicious_value,
            "risk_distribution": distribution,
        }

    @app.get("/api/v1/models/metrics")
    def model_metrics(
        service: ScoringService = Depends(get_scoring_service),
    ) -> dict[str, Any]:
        return service.metrics

    return app


app = create_app()
