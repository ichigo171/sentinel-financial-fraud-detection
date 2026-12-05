import hashlib
import hmac
from pathlib import Path

import pandas as pd

from fraud_detection.data.loader import REQUIRED_COLUMNS

PROFILE_SOURCE_COLUMN = "cc_num"
PROFILE_KEY_COLUMN = "profile_key"


def _validate_hmac_secret(secret: bytes) -> None:
    if not isinstance(secret, bytes) or len(secret) < 32:
        raise ValueError("Profile HMAC secret must contain at least 32 bytes")


def pseudonymize_profile_id(identifier: object, secret: bytes) -> str:
    _validate_hmac_secret(secret)
    if pd.isna(identifier):
        raise ValueError("Profile identifiers cannot be missing")
    identifier_text = str(identifier).strip()
    if not identifier_text:
        raise ValueError("Profile identifiers cannot be empty")
    return hmac.new(
        secret,
        identifier_text.encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()


def load_transactions_with_profile_keys(
    path: Path,
    hmac_secret: bytes,
) -> pd.DataFrame:
    """Load behavioral inputs and discard the source card identifier immediately."""
    _validate_hmac_secret(hmac_secret)
    header = pd.read_csv(path, nrows=0)
    required = set(REQUIRED_COLUMNS) | {PROFILE_SOURCE_COLUMN}
    missing_columns = required.difference(header.columns)
    if missing_columns:
        missing = ", ".join(sorted(missing_columns))
        raise ValueError(f"Dataset is missing required columns: {missing}")

    transactions = pd.read_csv(
        path,
        usecols=[*REQUIRED_COLUMNS, PROFILE_SOURCE_COLUMN],
        dtype={"category": "string", PROFILE_SOURCE_COLUMN: "string"},
    )
    transactions[PROFILE_KEY_COLUMN] = transactions[PROFILE_SOURCE_COLUMN].map(
        lambda value: pseudonymize_profile_id(value, hmac_secret)
    )
    return transactions.drop(columns=[PROFILE_SOURCE_COLUMN])
