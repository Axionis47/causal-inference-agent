"""Shared durable delivery application. Integration registers capability deliveries."""

import procrastinate
from sqlalchemy.engine import make_url
from sqlalchemy.orm import Session

from backend.config import settings


def dsn() -> str:
    return (
        make_url(settings().database_url).set(drivername="postgresql").render_as_string(hide_password=False)
    )


app = procrastinate.App(connector=procrastinate.PsycopgConnector(conninfo=dsn()))


def defer_job(db: Session, *, task: str, queue: str, lock: str, **payload: str) -> int:
    """Enqueue on the active database transaction without committing it."""
    connection = db.connection().connection.driver_connection
    return int(app.configure_task(
        name=task, queue=queue, lock=lock, connection=connection, allow_unknown=True,
    ).defer(**payload))
