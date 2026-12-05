from datetime import datetime, timedelta, timezone

import pandas as pd
import pytest

from fraud_detection.data.profile_identity import (
    load_transactions_with_profile_keys,
    pseudonymize_profile_id,
)
from fraud_detection.features import behavioral as behavioral_module
from fraud_detection.features.behavioral import BehavioralProfileEngine

BASE_TIME = datetime(2020, 1, 1, 12, 0, tzinfo=timezone.utc)
SECRET = b"portfolio-test-key-not-a-production-secret"


def test_profile_key_is_stable_keyed_and_not_the_source_identifier() -> None:
    first = pseudonymize_profile_id("synthetic-card-1", SECRET)

    assert first == pseudonymize_profile_id("synthetic-card-1", SECRET)
    assert first != pseudonymize_profile_id(
        "synthetic-card-1",
        b"different-portfolio-test-key-with-length-40",
    )
    assert first != "synthetic-card-1"


def test_loader_hashes_then_discards_source_identifier(tmp_path) -> None:
    path = tmp_path / "transactions.csv"
    pd.DataFrame(
        {
            "trans_date_trans_time": ["2020-01-01 12:00:00"],
            "amt": [12.0],
            "category": ["grocery"],
            "is_fraud": [0],
            "cc_num": ["synthetic-card-1"],
            "first": ["not-loaded"],
        }
    ).to_csv(path, index=False)

    loaded = load_transactions_with_profile_keys(path, SECRET)

    assert "cc_num" not in loaded.columns
    assert "first" not in loaded.columns
    assert loaded.loc[0, "profile_key"] == pseudonymize_profile_id(
        "synthetic-card-1",
        SECRET,
    )


def test_cold_start_and_deviation_use_prior_transactions_only() -> None:
    engine = BehavioralProfileEngine(min_history=3, max_history=5)

    for offset in range(3):
        assessment = engine.score_and_update(
            "profile-a",
            BASE_TIME + timedelta(days=offset),
            20.0,
            "grocery",
        )
        assert assessment.cold_start
        assert assessment.behavior_deviation_score is None

    assessment = engine.score_and_update(
        "profile-a",
        BASE_TIME + timedelta(days=3),
        500.0,
        "travel",
    )

    assert not assessment.cold_start
    assert assessment.history_count == 3
    assert assessment.amount_deviation is not None
    assert assessment.amount_deviation > 0
    assert assessment.category_deviation == 100
    assert assessment.behavior_deviation_score == max(
        assessment.amount_deviation,
        assessment.hour_deviation,
        assessment.category_deviation,
        assessment.frequency_deviation,
    )


def test_behavior_profiles_are_isolated_between_profile_keys() -> None:
    engine = BehavioralProfileEngine(min_history=2)
    engine.score_and_update("a", BASE_TIME, 10.0, "grocery")
    engine.score_and_update("a", BASE_TIME + timedelta(days=1), 10.0, "grocery")

    first_event_for_b = engine.score_and_update(
        "b",
        BASE_TIME + timedelta(days=1),
        10.0,
        "grocery",
    )

    assert first_event_for_b.cold_start
    assert first_event_for_b.history_count == 0


def test_frequency_deviation_tracks_only_the_previous_hour() -> None:
    engine = BehavioralProfileEngine(min_history=2)
    engine.score_and_update("profile-a", BASE_TIME, 10.0, "grocery")
    engine.score_and_update(
        "profile-a",
        BASE_TIME + timedelta(minutes=10),
        10.0,
        "grocery",
    )
    engine.score_and_update(
        "profile-a",
        BASE_TIME + timedelta(minutes=20),
        10.0,
        "grocery",
    )

    assessment = engine.score_and_update(
        "profile-a",
        BASE_TIME + timedelta(hours=2),
        10.0,
        "grocery",
    )

    assert assessment.recent_transactions_1h == 0
    assert assessment.frequency_deviation == 30


def test_profile_history_is_bounded_and_summary_is_available() -> None:
    engine = BehavioralProfileEngine(min_history=2, max_history=2)
    for offset in range(4):
        engine.score_and_update(
            "profile-a",
            BASE_TIME + timedelta(days=offset),
            float(offset + 1),
            "grocery" if offset < 3 else "travel",
        )

    summary = engine.summarize("profile-a")

    assert summary is not None
    assert summary.history_count == 2
    assert summary.mean_amount == 3.5
    assert summary.typical_hour == BASE_TIME.hour
    assert summary.common_category == "grocery"
    assert engine.summarize("missing") is None


def test_observe_adds_history_without_scoring_it() -> None:
    engine = BehavioralProfileEngine(min_history=1)

    prior_history_count = engine.observe(
        "profile-a",
        BASE_TIME,
        10.0,
        "grocery",
    )
    assessment = engine.score_and_update(
        "profile-a",
        BASE_TIME + timedelta(days=1),
        10.0,
        "grocery",
    )

    assert prior_history_count == 0
    assert assessment.history_count == 1
    assert not assessment.cold_start


def test_out_of_order_events_and_invalid_amounts_are_rejected() -> None:
    engine = BehavioralProfileEngine()
    engine.score_and_update("profile-a", BASE_TIME, 10.0, "grocery")

    with pytest.raises(ValueError, match="chronologically"):
        engine.score_and_update(
            "profile-a",
            BASE_TIME - timedelta(seconds=1),
            10.0,
            "grocery",
        )
    with pytest.raises(ValueError, match="non-negative"):
        engine.score_and_update(
            "profile-a",
            BASE_TIME + timedelta(seconds=1),
            -1,
            "grocery",
        )


def test_one_hour_event_limit_fails_explicitly(monkeypatch) -> None:
    monkeypatch.setattr(behavioral_module, "MAX_RECENT_EVENTS", 1)
    engine = BehavioralProfileEngine()
    engine.observe("profile-a", BASE_TIME, 10.0, "grocery")

    with pytest.raises(ValueError, match="one-hour transaction limit"):
        engine.observe(
            "profile-a",
            BASE_TIME + timedelta(minutes=1),
            10.0,
            "grocery",
        )
