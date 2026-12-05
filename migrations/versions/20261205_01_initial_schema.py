"""Create fraud monitoring persistence schema.

Revision ID: 20261205_01
Revises:
Create Date: 2026-12-05
"""
from typing import Sequence

from alembic import op
import sqlalchemy as sa

revision: str = "20261205_01"
down_revision: str | None = None
branch_labels: Sequence[str] | None = None
depends_on: Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "scored_transactions",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("event_id", sa.String(length=100), nullable=False, unique=True),
        sa.Column("request_fingerprint", sa.String(length=64), nullable=False),
        sa.Column("event_time", sa.DateTime(timezone=True), nullable=False),
        sa.Column("amount", sa.Float(), nullable=False),
        sa.Column("currency", sa.String(length=3), nullable=False),
        sa.Column("category", sa.String(length=100), nullable=False),
        sa.Column("profile_key", sa.String(length=64), nullable=True),
        sa.Column("fraud_probability", sa.Float(), nullable=False),
        sa.Column("anomaly_score", sa.Float(), nullable=False),
        sa.Column("behavior_deviation_score", sa.Float(), nullable=True),
        sa.Column("behavior_components", sa.JSON(), nullable=True),
        sa.Column("risk_score", sa.SmallInteger(), nullable=False),
        sa.Column("risk_band", sa.String(length=16), nullable=False),
        sa.Column("explanation", sa.JSON(), nullable=True),
        sa.Column("source", sa.String(length=32), nullable=False),
        sa.Column("model_version", sa.String(length=64), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
        ),
    )
    op.create_index(
        "ix_scored_transactions_event_time",
        "scored_transactions",
        ["event_time"],
    )
    op.create_index(
        "ix_scored_transactions_risk_band",
        "scored_transactions",
        ["risk_band"],
    )
    op.create_index(
        "ix_scored_transactions_profile_key",
        "scored_transactions",
        ["profile_key"],
    )

    op.create_table(
        "alerts",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column(
            "transaction_id",
            sa.Integer(),
            sa.ForeignKey("scored_transactions.id", ondelete="CASCADE"),
            nullable=False,
            unique=True,
        ),
        sa.Column("status", sa.String(length=20), nullable=False),
        sa.Column("severity", sa.String(length=16), nullable=False),
        sa.Column("review_note", sa.Text(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
    )

    op.create_table(
        "profile_snapshots",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("profile_key", sa.String(length=64), nullable=False),
        sa.Column("as_of_time", sa.DateTime(timezone=True), nullable=False),
        sa.Column("sample_count", sa.Integer(), nullable=False),
        sa.Column("mean_amount", sa.Float(), nullable=True),
        sa.Column("mean_transactions_per_hour", sa.Float(), nullable=True),
        sa.Column("typical_hour", sa.SmallInteger(), nullable=True),
        sa.Column("common_category", sa.String(length=100), nullable=True),
        sa.Column("feature_version", sa.String(length=32), nullable=False),
    )
    op.create_index(
        "ix_profile_snapshots_profile_key",
        "profile_snapshots",
        ["profile_key"],
    )
    op.create_index(
        "ix_profile_snapshots_profile_as_of",
        "profile_snapshots",
        ["profile_key", "as_of_time"],
    )

    op.create_table(
        "model_runs",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("model_version", sa.String(length=64), nullable=False, unique=True),
        sa.Column("dataset_sha256", sa.String(length=64), nullable=False),
        sa.Column("metrics", sa.JSON(), nullable=False),
        sa.Column("active", sa.Boolean(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
    )


def downgrade() -> None:
    op.drop_table("model_runs")
    op.drop_index(
        "ix_profile_snapshots_profile_as_of",
        table_name="profile_snapshots",
    )
    op.drop_index(
        "ix_profile_snapshots_profile_key",
        table_name="profile_snapshots",
    )
    op.drop_table("profile_snapshots")
    op.drop_table("alerts")
    op.drop_index(
        "ix_scored_transactions_profile_key",
        table_name="scored_transactions",
    )
    op.drop_index(
        "ix_scored_transactions_risk_band",
        table_name="scored_transactions",
    )
    op.drop_index(
        "ix_scored_transactions_event_time",
        table_name="scored_transactions",
    )
    op.drop_table("scored_transactions")
