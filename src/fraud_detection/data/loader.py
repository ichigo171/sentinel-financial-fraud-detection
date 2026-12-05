from pathlib import Path

import pandas as pd

REQUIRED_COLUMNS = (
    "trans_date_trans_time",
    "amt",
    "category",
    "is_fraud",
)


def load_labeled_transactions(path: Path) -> pd.DataFrame:
    """Load only the approved transaction feature columns and binary label."""
    header = pd.read_csv(path, nrows=0)
    missing_columns = set(REQUIRED_COLUMNS).difference(header.columns)
    if missing_columns:
        missing = ", ".join(sorted(missing_columns))
        raise ValueError(f"Dataset is missing required columns: {missing}")

    return pd.read_csv(
        path,
        usecols=list(REQUIRED_COLUMNS),
        dtype={"category": "string"},
    )
