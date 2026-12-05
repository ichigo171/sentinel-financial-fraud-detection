from collections import Counter, deque
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
import math
from typing import Deque

import pandas as pd

MISSING_CATEGORY = "__missing__"
DEFAULT_MIN_HISTORY = 5
DEFAULT_MAX_HISTORY = 200
MAX_RECENT_EVENTS = 10_000
FREQUENCY_WINDOW = timedelta(hours=1)


def _bounded_score(value: float) -> float:
    return min(100.0, max(0.0, float(value)))


def _two_sided_empirical_deviation(history: Deque[float], value: float) -> float:
    if not history:
        raise ValueError("At least one historical observation is required")
    less = sum(observation < value for observation in history)
    equal = sum(observation == value for observation in history)
    greater = len(history) - less - equal
    denominator = len(history) + 2
    lower_tail = (less + 0.5 * equal + 1) / denominator
    upper_tail = (greater + 0.5 * equal + 1) / denominator
    return _bounded_score(100 * (1 - 2 * min(lower_tail, upper_tail)))


def _upper_tail_deviation(history: Deque[int], value: int) -> float:
    if not history:
        raise ValueError("At least one historical observation is required")
    less = sum(observation < value for observation in history)
    equal = sum(observation == value for observation in history)
    empirical_cdf = (less + 0.5 * equal + 1) / (len(history) + 2)
    return _bounded_score(100 * empirical_cdf)


@dataclass(frozen=True)
class BehavioralAssessment:
    history_count: int
    cold_start: bool
    recent_transactions_1h: int
    amount_deviation: float | None
    hour_deviation: float | None
    category_deviation: float | None
    frequency_deviation: float | None
    behavior_deviation_score: float | None


@dataclass(frozen=True)
class BehavioralProfileSummary:
    history_count: int
    mean_amount: float | None
    mean_transactions_per_hour: float | None
    typical_hour: int | None
    common_category: str | None


@dataclass
class _ProfileState:
    amounts: Deque[float]
    hours: Deque[int]
    categories: Deque[str]
    recent_counts: Deque[int]
    recent_timestamps: Deque[datetime] = field(default_factory=deque)
    last_event_at: datetime | None = None


class BehavioralProfileEngine:
    """Score each event against prior profile history, then update that history."""

    def __init__(
        self,
        *,
        min_history: int = DEFAULT_MIN_HISTORY,
        max_history: int = DEFAULT_MAX_HISTORY,
    ) -> None:
        if min_history < 1:
            raise ValueError("min_history must be at least 1")
        if max_history < min_history:
            raise ValueError("max_history must be at least min_history")
        self.min_history = min_history
        self.max_history = max_history
        self._profiles: dict[str, _ProfileState] = {}

    @property
    def profile_count(self) -> int:
        return len(self._profiles)

    def has_profile(self, profile_key: str) -> bool:
        return profile_key in self._profiles

    def _new_state(self) -> _ProfileState:
        return _ProfileState(
            amounts=deque(maxlen=self.max_history),
            hours=deque(maxlen=self.max_history),
            categories=deque(maxlen=self.max_history),
            recent_counts=deque(maxlen=self.max_history),
        )

    def _prepare_event(
        self,
        profile_key: str,
        timestamp: datetime,
        amount: float,
        category: str | None,
    ) -> tuple[_ProfileState, datetime, float, str, int]:
        timestamp, amount, category = self._validate_event(
            profile_key,
            timestamp,
            amount,
            category,
        )
        state = self._profiles.get(profile_key)
        if state is None:
            state = self._new_state()
            self._profiles[profile_key] = state
        if state.last_event_at is not None and timestamp < state.last_event_at:
            raise ValueError("Events for a profile must be processed chronologically")

        cutoff = timestamp - FREQUENCY_WINDOW
        while state.recent_timestamps and state.recent_timestamps[0] <= cutoff:
            state.recent_timestamps.popleft()
        if len(state.recent_timestamps) >= MAX_RECENT_EVENTS:
            raise ValueError(
                "Profile exceeded the supported one-hour transaction limit"
            )
        return state, timestamp, amount, category, len(state.recent_timestamps)

    @staticmethod
    def _record_event(
        state: _ProfileState,
        timestamp: datetime,
        amount: float,
        category: str,
        recent_count: int,
    ) -> None:
        state.amounts.append(amount)
        state.hours.append(timestamp.hour)
        state.categories.append(category)
        state.recent_counts.append(recent_count)
        state.recent_timestamps.append(timestamp)
        state.last_event_at = timestamp

    def observe(
        self,
        profile_key: str,
        timestamp: datetime,
        amount: float,
        category: str | None,
    ) -> int:
        """Add a historical event without computing a score for it."""
        state, timestamp, amount, category, recent_count = self._prepare_event(
            profile_key,
            timestamp,
            amount,
            category,
        )
        history_count = len(state.amounts)
        self._record_event(
            state,
            timestamp,
            amount,
            category,
            recent_count,
        )
        return history_count

    @staticmethod
    def _validate_event(
        profile_key: str,
        timestamp: datetime,
        amount: float,
        category: str | None,
    ) -> tuple[datetime, float, str]:
        if not isinstance(profile_key, str) or not profile_key.strip():
            raise ValueError("Profile key cannot be empty")
        if not isinstance(timestamp, datetime) or timestamp.tzinfo is None:
            raise ValueError("Event timestamp must be timezone-aware")
        timestamp = timestamp.astimezone(timezone.utc)
        amount = float(amount)
        if not math.isfinite(amount) or amount < 0:
            raise ValueError("Transaction amount must be finite and non-negative")
        normalized_category = (
            MISSING_CATEGORY
            if category is None or pd.isna(category) or not str(category).strip()
            else str(category).strip()
        )
        return timestamp, amount, normalized_category

    def score(
        self,
        profile_key: str,
        timestamp: datetime,
        amount: float,
        category: str | None,
    ) -> BehavioralAssessment:
        state, timestamp, amount, category, recent_count = self._prepare_event(
            profile_key,
            timestamp,
            amount,
            category,
        )
        history_count = len(state.amounts)
        cold_start = history_count < self.min_history

        amount_deviation: float | None = None
        hour_deviation: float | None = None
        category_deviation: float | None = None
        frequency_deviation: float | None = None
        behavior_deviation_score: float | None = None

        if not cold_start:
            hour = timestamp.hour
            hour_counts = Counter(state.hours)
            category_counts = Counter(state.categories)
            amount_deviation = _two_sided_empirical_deviation(
                state.amounts,
                amount,
            )
            hour_deviation = _bounded_score(
                100 * (1 - hour_counts.get(hour, 0) / history_count)
            )
            category_deviation = _bounded_score(
                100 * (1 - category_counts.get(category, 0) / history_count)
            )
            frequency_deviation = _upper_tail_deviation(
                state.recent_counts,
                recent_count,
            )
            behavior_deviation_score = max(
                amount_deviation,
                hour_deviation,
                category_deviation,
                frequency_deviation,
            )

        return BehavioralAssessment(
            history_count=history_count,
            cold_start=cold_start,
            recent_transactions_1h=recent_count,
            amount_deviation=amount_deviation,
            hour_deviation=hour_deviation,
            category_deviation=category_deviation,
            frequency_deviation=frequency_deviation,
            behavior_deviation_score=behavior_deviation_score,
        )

    def score_and_update(
        self,
        profile_key: str,
        timestamp: datetime,
        amount: float,
        category: str | None,
    ) -> BehavioralAssessment:
        assessment = self.score(profile_key, timestamp, amount, category)
        state, timestamp, amount, category, recent_count = self._prepare_event(
            profile_key,
            timestamp,
            amount,
            category,
        )
        self._record_event(
            state,
            timestamp,
            amount,
            category,
            recent_count,
        )
        return assessment

    def summarize(self, profile_key: str) -> BehavioralProfileSummary | None:
        state = self._profiles.get(profile_key)
        if state is None or not state.amounts:
            return None

        hour_counts = Counter(state.hours)
        category_counts = Counter(state.categories)
        common_category = min(
            category_counts,
            key=lambda category: (-category_counts[category], category),
        )
        return BehavioralProfileSummary(
            history_count=len(state.amounts),
            mean_amount=sum(state.amounts) / len(state.amounts),
            mean_transactions_per_hour=(
                sum(state.recent_counts) / len(state.recent_counts)
            ),
            typical_hour=min(
                hour_counts,
                key=lambda hour: (-hour_counts[hour], hour),
            ),
            common_category=common_category,
        )
