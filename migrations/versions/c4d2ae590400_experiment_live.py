"""Store private live grants, durable completion, and a published result locator."""

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects.postgresql import JSONB

revision = "c4d2ae590400"
down_revision = "b3a1ef590200"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "experiment_live_intents",
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column("run_id", sa.Uuid(), sa.ForeignKey("experiment_runs.id"), nullable=False),
        sa.Column("candidate_id", sa.Uuid(), sa.ForeignKey("experiment_verifications.candidate_id"),
                  nullable=False, unique=True),
        sa.Column("delivery_id", sa.BigInteger(), nullable=True, unique=True),
        sa.Column("state", sa.String(16), nullable=False),
        sa.Column("grant", JSONB(), nullable=True),
        sa.Column("projection_sha256", sa.String(64), nullable=True),
        sa.Column("blocker", JSONB(), nullable=True),
        sa.CheckConstraint(
            "state IN ('queued', 'admitted', 'accepted', 'completed', 'published', 'blocked')",
            name="ck_experiment_live_state",
        ),
    )
    op.create_index("ix_experiment_live_intents_run_id", "experiment_live_intents", ["run_id"])
    op.create_table(
        "experiment_live_revocations",
        sa.Column("run_id", sa.Uuid(), sa.ForeignKey("experiment_runs.id"), primary_key=True),
        sa.Column("revoked_at", sa.DateTime(timezone=True), nullable=False),
    )
    op.create_table(
        "experiment_live_completions",
        sa.Column("intent_id", sa.Uuid(), sa.ForeignKey("experiment_live_intents.id"), primary_key=True),
        sa.Column("record", JSONB(), nullable=False),
    )
    op.create_table(
        "experiment_artifacts",
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column("run_id", sa.Uuid(), sa.ForeignKey("experiment_runs.id"), nullable=False, unique=True),
        sa.Column("intent_id", sa.Uuid(), sa.ForeignKey("experiment_live_completions.intent_id"),
                  nullable=False, unique=True),
        sa.Column("version", sa.Integer(), nullable=False),
        sa.Column("sha256", sa.String(64), nullable=False),
        sa.Column("published_at", sa.DateTime(timezone=True), nullable=False),
        sa.CheckConstraint("version = 1", name="ck_experiment_artifact_version"),
    )
    for table in ("experiment_live_revocations", "experiment_live_completions", "experiment_artifacts"):
        op.execute(f"""
            CREATE TRIGGER immutable_{table} BEFORE UPDATE OR DELETE ON {table}
            FOR EACH ROW EXECUTE FUNCTION reject_experiment_record_mutation();
        """)
    op.execute("""
        CREATE FUNCTION guard_experiment_live_intent() RETURNS trigger LANGUAGE plpgsql AS $$
        BEGIN
            IF NEW.id <> OLD.id OR NEW.run_id <> OLD.run_id OR NEW.candidate_id <> OLD.candidate_id
                OR NEW.delivery_id IS DISTINCT FROM OLD.delivery_id OR NEW.grant IS DISTINCT FROM OLD.grant
                OR (OLD.projection_sha256 IS NOT NULL
                    AND NEW.projection_sha256 IS DISTINCT FROM OLD.projection_sha256)
            THEN RAISE EXCEPTION 'The granted experiment identity is immutable'; END IF;
            RETURN NEW;
        END;
        $$;
        CREATE TRIGGER immutable_experiment_live_binding BEFORE UPDATE ON experiment_live_intents
        FOR EACH ROW EXECUTE FUNCTION guard_experiment_live_intent();
    """)


def downgrade() -> None:
    op.drop_table("experiment_artifacts")
    op.drop_table("experiment_live_completions")
    op.drop_table("experiment_live_revocations")
    op.drop_table("experiment_live_intents")
    op.execute("DROP FUNCTION guard_experiment_live_intent()")
