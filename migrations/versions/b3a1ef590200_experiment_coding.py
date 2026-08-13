"""Store version-bound synthetic Coding attempts, candidates, and receipts.

Revision ID: b3a1ef590200
Revises: e4db79016200
"""

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects.postgresql import JSONB

revision = "b3a1ef590200"
down_revision = "e4db79016200"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "experiment_coding",
        sa.Column("run_id", sa.Uuid(), primary_key=True),
        sa.Column("policy_revision", sa.Integer(), primary_key=True),
        sa.Column("delivery_id", sa.BigInteger(), nullable=False, unique=True),
        sa.Column("state", sa.String(16), nullable=False),
        sa.Column("blocker", JSONB(), nullable=True),
        sa.ForeignKeyConstraint(
            ["run_id", "policy_revision"], ["experiment_policies.run_id", "experiment_policies.revision"],
            name="fk_experiment_coding_policy",
        ),
        sa.CheckConstraint(
            "state IN ('queued', 'coding', 'verifying', 'verified', 'blocked')",
            name="ck_experiment_coding_state",
        ),
    )
    op.create_table(
        "experiment_candidates",
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column("run_id", sa.Uuid(), nullable=False),
        sa.Column("policy_revision", sa.Integer(), nullable=False),
        sa.Column("record", JSONB(), nullable=False),
        sa.ForeignKeyConstraint(
            ["run_id", "policy_revision"], ["experiment_coding.run_id", "experiment_coding.policy_revision"],
            name="fk_experiment_candidate_coding",
        ),
        sa.UniqueConstraint("run_id", "policy_revision", name="uq_experiment_candidate_policy"),
    )
    op.create_table(
        "experiment_verifications",
        sa.Column("candidate_id", sa.Uuid(), sa.ForeignKey("experiment_candidates.id"), primary_key=True),
        sa.Column("record", JSONB(), nullable=False),
    )
    op.execute("""
    CREATE TRIGGER immutable_experiment_candidate BEFORE UPDATE OR DELETE ON experiment_candidates
        FOR EACH ROW EXECUTE FUNCTION reject_experiment_record_mutation();
    CREATE TRIGGER immutable_experiment_verification BEFORE UPDATE OR DELETE ON experiment_verifications
        FOR EACH ROW EXECUTE FUNCTION reject_experiment_record_mutation();
    """)


def downgrade() -> None:
    op.drop_table("experiment_verifications")
    op.drop_table("experiment_candidates")
    op.drop_table("experiment_coding")
