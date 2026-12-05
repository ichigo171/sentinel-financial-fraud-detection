import argparse
from datetime import datetime, timedelta, timezone
import random
import time
import uuid

import httpx


CATEGORIES = (
    "grocery_pos",
    "shopping_pos",
    "gas_transport",
    "entertainment",
    "food_dining",
)


def generate_transactions(
    count: int,
    *,
    seed: int,
    profile_count: int = 8,
    run_id: str = "demo",
    start_time: datetime | None = None,
) -> list[dict[str, object]]:
    if count < 1:
        raise ValueError("count must be at least 1")
    if profile_count < 1:
        raise ValueError("profile_count must be at least 1")
    if not run_id.strip():
        raise ValueError("run_id cannot be blank")

    rng = random.Random(seed)
    first_event = start_time or datetime.now(timezone.utc) - timedelta(minutes=count)
    if first_event.tzinfo is None or first_event.utcoffset() is None:
        raise ValueError("start_time must include a timezone")
    profiles = [
        {
            "category": rng.choice(CATEGORIES),
            "typical_amount": rng.uniform(18, 110),
        }
        for _ in range(profile_count)
    ]
    transactions = []
    for index in range(count):
        profile_index = index % profile_count
        profile = profiles[profile_index]
        is_deviation = index >= profile_count and index % 10 == 0
        amount = (
            rng.uniform(500, 1000)
            if is_deviation
            else profile["typical_amount"] * rng.uniform(0.55, 1.65)
        )
        category = (
            "grocery_pos"
            if is_deviation
            else str(profile["category"])
        )
        transactions.append(
            {
                "event_id": f"sim-{run_id}-{index:06d}",
                "event_time": (first_event + timedelta(minutes=index)).isoformat(),
                "amount": round(amount, 2),
                "currency": "USD",
                "category": category,
                "profile_id": f"synthetic-{profile_index:03d}",
                "source": "simulator",
            }
        )
    return transactions


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Send clearly synthetic transactions to the local scoring API."
    )
    parser.add_argument("--base-url", default="http://localhost:8000")
    parser.add_argument("--count", type=int, default=50)
    parser.add_argument("--profiles", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--interval", type=float, default=0.1)
    args = parser.parse_args()
    if args.interval < 0:
        parser.error("--interval cannot be negative")

    run_id = uuid.uuid4().hex[:8]
    transactions = generate_transactions(
        args.count,
        seed=args.seed,
        profile_count=args.profiles,
        run_id=run_id,
    )
    risk_counts = {"low": 0, "medium": 0, "high": 0, "critical": 0}
    print(f"Sending {len(transactions)} synthetic events (run {run_id})")
    with httpx.Client(base_url=args.base_url.rstrip("/"), timeout=30) as client:
        for transaction in transactions:
            response = client.post(
                "/api/v1/transactions/score",
                json=transaction,
            )
            response.raise_for_status()
            result = response.json()
            risk_counts[result["risk_band"]] += 1
            print(
                f"{result['event_id']}: risk={result['risk_score']}/100 "
                f"({result['risk_band']})"
            )
            if args.interval:
                time.sleep(args.interval)
    print(f"Completed synthetic run: {risk_counts}")


if __name__ == "__main__":
    main()
