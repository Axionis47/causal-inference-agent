"""Defer Context preparation on the caller's transaction."""

from uuid import UUID

from sqlalchemy.orm import Session

from backend.jobs import defer_job


class ProcrastinateContextQueue:
    def __init__(self, db: Session):
        self.db = db

    def enqueue(self, operation_id: UUID) -> int:
        return defer_job(
            self.db, task="context.prepare", queue="context", lock=f"context:{operation_id}",
            operation_id=str(operation_id),
        )
