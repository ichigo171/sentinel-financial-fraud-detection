import numpy as np
import pandas as pd

FEATURE_COLUMNS = (
    "amount_log1p",
    "hour_sin",
    "hour_cos",
    "weekday_sin",
    "weekday_cos",
    "category",
)
LABEL_COLUMN = "is_fraud"
MISSING_CATEGORY = "__missing__"


def build_transaction_features(
    transactions: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.Series]:
    """Build an explicit, target-free feature matrix and binary target."""
    if LABEL_COLUMN not in transactions.columns:
        raise ValueError(f"Transactions are missing required column: {LABEL_COLUMN}")
    features = build_inference_features(transactions)
    labels = pd.to_numeric(transactions[LABEL_COLUMN], errors="raise")
    if labels.isna().any() or not labels.isin((0, 1)).all():
        raise ValueError("Fraud labels must be non-missing binary values 0 or 1")
    return features, labels.astype("int8").rename(LABEL_COLUMN)


def build_inference_features(transactions: pd.DataFrame) -> pd.DataFrame:
    """Build model features without requiring or reading a fraud label."""
    required = {"trans_date_trans_time", "amt", "category"}
    missing_columns = required.difference(transactions.columns)
    if missing_columns:
        missing = ", ".join(sorted(missing_columns))
        raise ValueError(f"Transactions are missing required columns: {missing}")

    timestamps = pd.to_datetime(
        transactions["trans_date_trans_time"],
        errors="raise",
        format="mixed",
        utc=True,
    )
    amounts = pd.to_numeric(transactions["amt"], errors="raise")
    if amounts.isna().any() or not np.isfinite(amounts.to_numpy(dtype=float)).all():
        raise ValueError("Transaction amounts must be finite and non-missing")
    if (amounts < 0).any():
        raise ValueError("Transaction amounts cannot be negative")

    hour = timestamps.dt.hour + timestamps.dt.minute / 60
    weekday = timestamps.dt.dayofweek
    category = transactions["category"].fillna(MISSING_CATEGORY).astype("string")

    features = pd.DataFrame(
        {
            "amount_log1p": np.log1p(amounts.to_numpy(dtype=float)),
            "hour_sin": np.sin(2 * np.pi * hour / 24),
            "hour_cos": np.cos(2 * np.pi * hour / 24),
            "weekday_sin": np.sin(2 * np.pi * weekday / 7),
            "weekday_cos": np.cos(2 * np.pi * weekday / 7),
            "category": category,
        },
        index=transactions.index,
    )
    return features.loc[:, FEATURE_COLUMNS]
