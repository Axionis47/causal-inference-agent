"""Shared durable delivery application. Integration registers capability deliveries."""

import procrastinate
from sqlalchemy import BigInteger, Select, column, select, table, text
from sqlalchemy.engine import make_url
from sqlalchemy.orm import Session

from backend.config import settings


def dsn() -> str:
    return (
        make_url(settings().database_url).set(drivername="postgresql").render_as_string(hide_password=False)
    )


app = procrastinate.App(connector=procrastinate.PsycopgConnector(conninfo=dsn()))
# Delivery uses the caller's sync transaction even while the worker's async pool is open.
_delivery = procrastinate.App(connector=procrastinate.SyncPsycopgConnector())


def failed_job_ids(task: str) -> Select[int]:
    """Match only the active delivery in each domain query, without loading past jobs."""
    return select(column("id", BigInteger)).select_from(table("procrastinate_jobs")).where(
        text("status = 'failed' AND task_name = :task").bindparams(task=task)
    )


def defer_job(db: Session, *, task: str, queue: str, lock: str, **payload: str | int) -> int:
    """Enqueue on the active database transaction without committing it."""
    connection = db.connection().connection.driver_connection
    return int(_delivery.configure_task(
        name=task, queue=queue, lock=lock, connection=connection, allow_unknown=True,
    ).defer(**payload))
