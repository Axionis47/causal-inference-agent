"""Keep existing registered analyses outside the active Analysis Runs schema."""

from alembic import op

revision = "defc20261212"
down_revision = "6bf5c4a36920"
branch_labels = None
depends_on = None

TABLES = ("analysis_runs", "analysis_events", "analysis_tasks", "analysis_task_attempts")
FUNCTIONS = (
    "protect_analysis", "protect_analysis_harness", "protect_analysis_task",
    "protect_analysis_task_attempt", "protect_analysis_shared_budget",
)


def _move(source: str, destination: str) -> None:
    for name in TABLES:
        op.execute(f"ALTER TABLE {source}.{name} SET SCHEMA {destination}")
    for name in FUNCTIONS:
        op.execute(f"ALTER FUNCTION {source}.{name}() SET SCHEMA {destination}")


def upgrade() -> None:
    op.execute("CREATE SCHEMA registered_archive")
    _move("public", "registered_archive")


def downgrade() -> None:
    _move("registered_archive", "public")
    op.execute("DROP SCHEMA registered_archive")
