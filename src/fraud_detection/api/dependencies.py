from collections.abc import Iterator

from fastapi import HTTPException, Request
from sqlalchemy.orm import Session

from fraud_detection.scoring.service import ScoringService


def get_session(request: Request) -> Iterator[Session]:
    factory = request.app.state.session_factory
    if factory is None:
        raise HTTPException(status_code=503, detail="Database is not configured")
    with factory() as session:
        yield session


def get_scoring_service(request: Request) -> ScoringService:
    service = request.app.state.scoring_service
    if service is None:
        raise HTTPException(status_code=503, detail="Model bundle is not loaded")
    return service
