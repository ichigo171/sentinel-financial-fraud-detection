from datetime import datetime
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


class TransactionInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    event_id: Annotated[str, Field(min_length=1, max_length=100)]
    event_time: datetime
    amount: Annotated[float, Field(ge=0, allow_inf_nan=False)]
    currency: Annotated[str, Field(pattern=r"^[A-Z]{3}$")] = "USD"
    category: Annotated[str, Field(min_length=1, max_length=100)]
    profile_id: Annotated[str | None, Field(max_length=200)] = None
    source: Literal["api", "simulator"] = "api"

    @field_validator("event_time")
    @classmethod
    def require_timezone(cls, value: datetime) -> datetime:
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("event_time must include a timezone")
        return value

    @field_validator("category")
    @classmethod
    def require_nonblank_category(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("category cannot be blank")
        return value.strip()


class TransactionScoreResponse(BaseModel):
    event_id: str
    event_time: datetime
    amount: float
    currency: str
    category: str
    fraud_probability: float
    anomaly_score: float
    behavior_deviation_score: float | None
    behavior_components: dict[str, float | int | bool | None]
    risk_score: int
    risk_band: Literal["low", "medium", "high", "critical"]
    explanation: dict[str, object] | None
    source: str
    model_version: str
    profile_summary: dict[str, object] | None


class AlertReviewInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: Literal["new", "reviewed", "confirmed_fraud", "false_positive"]
    review_note: Annotated[str | None, Field(max_length=2000)] = None
