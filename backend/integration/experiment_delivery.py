"""Durably enqueue the exact experiment Run on the caller's transaction."""

from uuid import UUID

from procrastinate import App, SyncPsycopgConnector
from sqlalchemy.orm import Session

from backend.models import ExperimentCoding

# Workers open their shared app asynchronously. Domain transactions own a sync
# psycopg connection, so use a delivery adapter that never opens an async pool.
_delivery = App(connector=SyncPsycopgConnector())


def _enqueue(db: Session, run_id: UUID, task: str, queue: str, **arguments: str | int) -> int:
    connection = db.connection().connection.driver_connection
    return int(_delivery.configure_task(
        name=task, allow_unknown=True, queue=queue, connection=connection, lock=f"experiment:{run_id}",
    ).defer(run_id=str(run_id), **arguments))


def enqueue_design(db: Session, run_id: UUID) -> int:
    return _enqueue(db, run_id, "experiment.run", "experiment")


def enqueue_coding(db: Session, run_id: UUID, revision: int, digest: str) -> None:
    delivery_id = _enqueue(db, run_id, "experiment.coding", "experiment-coding", revision=revision, digest=digest)
    db.add(ExperimentCoding(
        run_id=run_id, policy_revision=revision, delivery_id=delivery_id, state="queued", blocker=None,
    ))


def enqueue_live(db: Session, run_id: UUID, intent_id: UUID) -> int:
    return _enqueue(db, run_id, "experiment.live", "experiment-live", intent_id=str(intent_id))
