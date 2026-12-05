import pandas as pd


TIMESTAMP_COLUMN = "trans_date_trans_time"


def chronological_train_validation_split(
    transactions: pd.DataFrame,
    validation_fraction: float = 0.2,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split by timestamp, keeping equal timestamps on the same side."""
    if TIMESTAMP_COLUMN not in transactions:
        raise ValueError(f"Transactions must include {TIMESTAMP_COLUMN}")
    if not 0 < validation_fraction < 1:
        raise ValueError("validation_fraction must be between 0 and 1")
    if transactions.empty:
        raise ValueError("Cannot split an empty dataset")

    timestamps = pd.to_datetime(
        transactions[TIMESTAMP_COLUMN],
        errors="raise",
        format="mixed",
        utc=True,
    )
    if timestamps.isna().any():
        raise ValueError("Timestamps cannot be missing")

    ordered = timestamps.sort_values(kind="stable")
    split_position = int(len(ordered) * (1 - validation_fraction))
    split_position = min(max(split_position, 1), len(ordered) - 1)
    cutoff = ordered.iloc[split_position]
    train_mask = timestamps < cutoff
    validation_mask = timestamps >= cutoff
    train = transactions.loc[train_mask]
    validation = transactions.loc[validation_mask]
    if train.empty or validation.empty:
        raise ValueError("Timestamp split produced an empty partition")
    return train, validation
