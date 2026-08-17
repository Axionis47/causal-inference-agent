"""Permanently remove registered analysis records and their worker state."""

from alembic import op
from sqlalchemy import inspect

revision = "ef0120261212"
down_revision = "defc20261212"
branch_labels = None
depends_on = None


def upgrade() -> None:
    # Worker schemas are installed separately, after Alembic on a fresh database.
    public = set(inspect(op.get_bind()).get_table_names(schema="public"))
    if "procrastinate_periodic_defers" in public:
        op.execute("DELETE FROM public.procrastinate_periodic_defers WHERE task_name = 'analysis.recover'")
    if "procrastinate_jobs" in public:
        # Procrastinate deletes the corresponding events through its job foreign key.
        op.execute("""
            DELETE FROM public.procrastinate_jobs
            WHERE queue_name = 'analysis' AND task_name IN ('analysis.run', 'analysis.recover')
        """)
    for table in ("checkpoint_writes", "checkpoint_blobs", "checkpoints"):
        if table in public:
            op.execute(f"DELETE FROM public.{table} WHERE thread_id LIKE 'analysis:%'")

    # Fail on unexpected dependencies or objects instead of cascading into shared data.
    op.execute("""
        DROP TABLE registered_archive.analysis_task_attempts, registered_archive.analysis_tasks,
                   registered_archive.analysis_events, registered_archive.analysis_runs
    """)
    for function in (
        "protect_analysis", "protect_analysis_harness", "protect_analysis_task",
        "protect_analysis_task_attempt", "protect_analysis_shared_budget",
    ):
        op.execute(f"DROP FUNCTION registered_archive.{function}()")
    op.execute("DROP SCHEMA registered_archive")


def downgrade() -> None:
    raise RuntimeError("Registered analysis records were permanently deleted. Downgrade is unavailable.")
