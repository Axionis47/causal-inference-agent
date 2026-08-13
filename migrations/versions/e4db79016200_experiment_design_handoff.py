"""Store the experiment Design journal, scientific policies and readiness.

Revision ID: e4db79016200
Revises: 7cf2b0193200
"""

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects.postgresql import JSONB

revision = "e4db79016200"
down_revision = "7cf2b0193200"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "experiment_design_states",
        sa.Column("run_id", sa.Uuid(), sa.ForeignKey("experiment_runs.id"), primary_key=True),
        sa.Column("version", sa.Integer(), nullable=False),
        sa.Column("checkpoint", JSONB(), nullable=False),
    )
    op.create_table(
        "experiment_policies",
        sa.Column("run_id", sa.Uuid(), sa.ForeignKey("experiment_runs.id"), primary_key=True),
        sa.Column("revision", sa.Integer(), primary_key=True),
        sa.Column("digest", sa.String(64), nullable=False),
        sa.Column("record", JSONB(), nullable=False),
    )
    op.create_table(
        "experiment_readiness",
        sa.Column("run_id", sa.Uuid(), primary_key=True),
        sa.Column("policy_revision", sa.Integer(), primary_key=True),
        sa.Column("revision", sa.Integer(), primary_key=True),
        sa.Column("record", JSONB(), nullable=False),
        sa.ForeignKeyConstraint(
            ["run_id", "policy_revision"],
            ["experiment_policies.run_id", "experiment_policies.revision"],
            name="fk_experiment_readiness_policy",
        ),
    )
    op.execute("""
    CREATE TRIGGER immutable_experiment_policy BEFORE UPDATE OR DELETE ON experiment_policies
        FOR EACH ROW EXECUTE FUNCTION reject_experiment_record_mutation();
    CREATE TRIGGER immutable_experiment_readiness BEFORE UPDATE OR DELETE ON experiment_readiness
        FOR EACH ROW EXECUTE FUNCTION reject_experiment_record_mutation();
    """)


def downgrade() -> None:
    op.drop_table("experiment_readiness")
    op.drop_table("experiment_policies")
    op.drop_table("experiment_design_states")
