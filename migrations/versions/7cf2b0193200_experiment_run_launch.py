"""Persist immutable Analysis Run launches and their journal.

Revision ID: 7cf2b0193200
Revises: ab2840d19000
"""

import sqlalchemy as sa
from alembic import op

revision = "7cf2b0193200"
down_revision = "ab2840d19000"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "experiment_runs",
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column("owner_id", sa.Uuid(), sa.ForeignKey("users.id"), nullable=False),
        sa.Column("conversation_id", sa.Uuid(), sa.ForeignKey("conversations.id"), nullable=False),
        sa.Column("version_id", sa.Uuid(), sa.ForeignKey("dataset_versions.id"), nullable=False),
        sa.Column("context_revision_id", sa.Uuid(), sa.ForeignKey("context_revisions.id"), nullable=False),
        sa.Column("submission_id", sa.Uuid(), nullable=False),
        sa.Column("selection_sha256", sa.String(64), nullable=False),
        sa.Column("dataset_sha256", sa.String(64), nullable=False),
        sa.Column("context_sha256", sa.String(64), nullable=False),
        sa.Column("question_sha256", sa.String(64), nullable=False),
        sa.Column("column_roster_sha256", sa.String(64), nullable=False),
        sa.Column("column_count", sa.Integer(), nullable=False),
        sa.Column("selection_contract", sa.String(32), nullable=False),
        sa.Column("policy_contract", sa.String(32), nullable=False),
        sa.Column("capability_scope", sa.String(32), nullable=False),
        sa.Column("cursor_key", sa.String(64), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.UniqueConstraint("owner_id", "conversation_id", "submission_id", name="uq_experiment_submission"),
        sa.ForeignKeyConstraint(
            ["context_revision_id", "version_id"],
            ["context_revisions.id", "context_revisions.version_id"],
            name="fk_experiment_context_version",
        ),
        sa.CheckConstraint("column_count > 0", name="ck_experiment_column_count"),
    )
    op.create_index("ix_experiment_runs_conversation_id", "experiment_runs", ["conversation_id"])
    op.create_table(
        "experiment_events",
        sa.Column("run_id", sa.Uuid(), sa.ForeignKey("experiment_runs.id"), primary_key=True),
        sa.Column("sequence", sa.Integer(), primary_key=True),
        sa.Column("actor_id", sa.Uuid(), sa.ForeignKey("users.id"), nullable=False),
        sa.Column("stage", sa.String(32), nullable=False),
        sa.Column("operation_id", sa.Uuid(), nullable=False),
        sa.Column("context_revision_id", sa.Uuid(), sa.ForeignKey("context_revisions.id"), nullable=False),
        sa.Column("summary", sa.String(200), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.CheckConstraint("sequence > 0", name="ck_experiment_event_sequence"),
    )
    op.execute("""
    CREATE FUNCTION reject_experiment_record_mutation() RETURNS trigger LANGUAGE plpgsql AS $$
    BEGIN RAISE EXCEPTION 'Saved experiment records are immutable'; END; $$;
    CREATE TRIGGER immutable_experiment_run BEFORE UPDATE OR DELETE ON experiment_runs
        FOR EACH ROW EXECUTE FUNCTION reject_experiment_record_mutation();
    CREATE TRIGGER immutable_experiment_event BEFORE UPDATE OR DELETE ON experiment_events
        FOR EACH ROW EXECUTE FUNCTION reject_experiment_record_mutation();
    """)


def downgrade() -> None:
    op.drop_table("experiment_events")
    op.drop_table("experiment_runs")
    op.execute("DROP FUNCTION reject_experiment_record_mutation()")
