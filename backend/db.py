from collections.abc import Iterator
from contextlib import contextmanager
from functools import lru_cache
from uuid import UUID

from sqlalchemy import Engine, create_engine, text
from sqlalchemy.orm import Session

from backend.config import settings


@lru_cache
def engine() -> Engine:
    return create_engine(settings().database_url, pool_pre_ping=True)


def session() -> Iterator[Session]:
    with Session(engine()) as db:
        yield db


@contextmanager
def try_worker_lock(db: Session, operation_id: UUID) -> Iterator[bool]:
    # Hold the guard on a separate connection across the worker's commits.
    bind = db.get_bind()
    assert isinstance(bind, Engine)
    key = int.from_bytes(operation_id.bytes[:8], "big", signed=True)
    with bind.connect().execution_options(isolation_level="AUTOCOMMIT") as guard:
        acquired = bool(guard.scalar(text("SELECT pg_try_advisory_lock(:key)"), {"key": key}))
        try:
            yield acquired
        finally:
            if acquired:
                guard.execute(text("SELECT pg_advisory_unlock(:key)"), {"key": key})
