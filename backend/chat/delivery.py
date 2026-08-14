"""Atomic job submission on the caller's database transaction."""

from uuid import UUID

from sqlalchemy.orm import Session

from backend.jobs import defer_job


class ProcrastinateChatQueue:
    def __init__(self, db: Session):
        self.db = db

    def enqueue(self, identity: UUID) -> int:
        return defer_job(
            self.db, task="chat.respond", queue="chat", lock=f"chat:{identity}", turn_id=str(identity),
        )
