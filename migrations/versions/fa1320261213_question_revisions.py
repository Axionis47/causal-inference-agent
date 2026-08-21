"""Keep independently applied questions and preserve legacy launch records."""

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects.postgresql import JSONB

revision = "fa1320261213"
down_revision = "ef0120261212"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "chat_questions",
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column("conversation_id", sa.Uuid(), sa.ForeignKey("conversations.id"), nullable=False),
        sa.Column("context_revision_id", sa.Uuid(), sa.ForeignKey("context_revisions.id"), nullable=False),
        sa.Column("revision", sa.Integer(), nullable=False),
        sa.Column("selection", JSONB(), nullable=False),
        sa.Column("request_hash", sa.String(64), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.UniqueConstraint("conversation_id", "revision", name="uq_chat_question_revision"),
    )
    op.execute("""CREATE TRIGGER immutable_chat_question BEFORE UPDATE OR DELETE ON chat_questions
        FOR EACH ROW EXECUTE FUNCTION immutable_chat_record()""")
    op.add_column("experiment_runs", sa.Column("question_id", sa.Uuid(), sa.ForeignKey("chat_questions.id")))


def downgrade() -> None:
    if op.get_bind().scalar(sa.text("SELECT EXISTS (SELECT 1 FROM chat_questions)")):
        raise RuntimeError("Restore the pre-upgrade backup to preserve saved questions.")
    op.drop_column("experiment_runs", "question_id")
    op.drop_table("chat_questions")
