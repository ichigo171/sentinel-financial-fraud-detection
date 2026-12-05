from datetime import datetime, timezone

import pytest

from fraud_detection.simulation import generate_transactions


def test_generator_is_seeded_and_emits_expected_synthetic_payloads():
    start = datetime(2026, 1, 1, tzinfo=timezone.utc)
    first = generate_transactions(20, seed=7, profile_count=4, run_id="test", start_time=start)
    second = generate_transactions(20, seed=7, profile_count=4, run_id="test", start_time=start)

    assert first == second
    assert all(transaction["source"] == "simulator" for transaction in first)
    assert len({transaction["profile_id"] for transaction in first}) == 4
    deviations = [
        transaction for transaction in first
        if transaction["category"] == "grocery_pos"
    ]
    assert any(transaction["amount"] >= 500 for transaction in deviations)
    assert all(transaction["event_time"].endswith("+00:00") for transaction in first)


@pytest.mark.parametrize(
    ("count", "profile_count", "message"),
    [(0, 1, "count"), (1, 0, "profile_count")],
)
def test_generator_rejects_invalid_sizes(count, profile_count, message):
    with pytest.raises(ValueError, match=message):
        generate_transactions(count, seed=1, profile_count=profile_count)


def test_generator_rejects_naive_start_time():
    with pytest.raises(ValueError, match="timezone"):
        generate_transactions(
            1,
            seed=1,
            start_time=datetime(2026, 1, 1),
        )
