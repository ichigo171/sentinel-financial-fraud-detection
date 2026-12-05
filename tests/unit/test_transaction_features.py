import numpy as np
import pandas as pd
import pytest

from fraud_detection.data.loader import load_labeled_transactions
from fraud_detection.features.transaction import (
    FEATURE_COLUMNS,
    MISSING_CATEGORY,
    build_transaction_features,
)


def make_transactions() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "trans_date_trans_time": [
                "2020-01-05 23:30:00",
                "2020-01-06 23:30:00",
            ],
            "amt": [12.5, 0.0],
            "category": ["grocery", None],
            "is_fraud": [0, 1],
            "fraud_merchant_pct": [0.0, 1.0],
            "cc_num": ["must-not-be-read", "must-not-be-read"],
        }
    )


def test_features_exclude_labels_suspect_aggregates_and_identifiers() -> None:
    features, labels = build_transaction_features(make_transactions())

    assert tuple(features.columns) == FEATURE_COLUMNS
    assert "is_fraud" not in features
    assert "fraud_merchant_pct" not in features
    assert "cc_num" not in features
    assert labels.tolist() == [0, 1]


def test_time_features_are_cyclical_and_missing_category_is_explicit() -> None:
    features, _ = build_transaction_features(make_transactions())

    assert features.loc[0, "hour_sin"] == pytest.approx(features.loc[1, "hour_sin"])
    assert features.loc[0, "hour_cos"] == pytest.approx(features.loc[1, "hour_cos"])
    assert features.loc[1, "category"] == MISSING_CATEGORY
    assert np.isfinite(features.select_dtypes(include="number").to_numpy()).all()


@pytest.mark.parametrize(
    ("column", "value", "message"),
    [
        ("amt", -1.0, "cannot be negative"),
        ("amt", np.inf, "finite and non-missing"),
        ("is_fraud", 2, "binary values"),
        ("trans_date_trans_time", "not-a-time", "parse"),
    ],
)
def test_invalid_values_are_rejected(
    column: str,
    value: object,
    message: str,
) -> None:
    transactions = make_transactions()
    transactions.loc[0, column] = value

    with pytest.raises((ValueError, TypeError), match=message):
        build_transaction_features(transactions)


def test_loader_reads_only_allowlisted_columns(tmp_path) -> None:
    path = tmp_path / "transactions.csv"
    make_transactions().to_csv(path, index=False)

    loaded = load_labeled_transactions(path)

    assert set(loaded.columns) == {
        "trans_date_trans_time",
        "amt",
        "category",
        "is_fraud",
    }


def test_loader_reports_missing_required_columns(tmp_path) -> None:
    path = tmp_path / "incomplete.csv"
    pd.DataFrame({"amt": [1.0]}).to_csv(path, index=False)

    with pytest.raises(ValueError, match="missing required columns"):
        load_labeled_transactions(path)
