"""Bind Context use cases and adapters to their active transactions."""

from uuid import UUID

from sqlalchemy import Select
from sqlalchemy.orm import Session

from backend.config import settings
from backend.context.application import ContextLibrary, ContextSettings
from backend.context.delivery import ProcrastinateContextQueue
from backend.context.persistence import ContextSourceStore
from backend.context.ports import ChatContext
from backend.context.postgres import PostgresContext
from backend.context.postgres import question_titles as question_titles
from backend.context.preparation import ContextPreparationWorker
from backend.context.provider import PreparedContextModel
from backend.db import engine
from backend.storage import files


def context_library(db: Session, storage: ContextSourceStore) -> ContextLibrary:
    config = settings()
    return ContextLibrary(
        PostgresContext(db),
        storage,
        ProcrastinateContextQueue(db),
        ContextSettings(
            config.context_source_bytes,
            config.context_max_sources,
            config.context_max_characters,
            config.gemini_model,
        ),
    )


def chat_context(db: Session) -> ChatContext:
    return context_library(db, files())


def run_context_preparation(operation_id: UUID) -> None:
    with Session(engine()) as db:
        ContextPreparationWorker(PostgresContext(db), PreparedContextModel(settings().langsmith_project)).run(
            operation_id
        )


def mark_context_deliveries_failed(job_ids: Select[int]) -> None:
    with Session(engine()) as db:
        PostgresContext(db).mark_failed_deliveries(job_ids)
        db.commit()
