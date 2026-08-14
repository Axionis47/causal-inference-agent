"""Wire Chat HTTP operations, scoped Analysis reads and worker delivery."""

from uuid import UUID

from sqlalchemy.orm import Session

from backend.chat.adapters import ExplorationSandbox, LocalChatArtifactFiles, PreparedChatModel
from backend.chat.application import ChatApplication
from backend.chat.delivery import ProcrastinateChatQueue
from backend.chat.ports import ConversationScopeReader
from backend.chat.postgres import PostgresChat
from backend.chat.worker import ChatTurnProcessor
from backend.config import settings
from backend.db import engine
from backend.integration.context import chat_context
from backend.integration.datasets import dataset_reader
from backend.integration.experiment_discussion import ConversationAnalysisDiscussion
from backend.jobs import dsn
from backend.storage import files


def chat_application(db: Session) -> ChatApplication:
    repository = PostgresChat(db)
    return ChatApplication(
        repository,
        dataset_reader(db),
        chat_context(db),
        ConversationAnalysisDiscussion(db),
        ProcrastinateChatQueue(db),
        LocalChatArtifactFiles(repository, files()),
        settings().gemini_model,
    )


def conversation_scope_reader(db: Session) -> ConversationScopeReader:
    return chat_application(db)


def run_chat_turn(identity: UUID) -> None:
    with Session(engine()) as db:
        journal = PostgresChat(db)
        ChatTurnProcessor(
            journal,
            dataset_reader(db),
            chat_context(db),
            ConversationAnalysisDiscussion(db),
            PreparedChatModel(),
            ExplorationSandbox(journal),
            LocalChatArtifactFiles(journal, files()),
            dsn(),
            settings().langsmith_project,
        ).run(identity)


def mark_chat_deliveries_failed(job_ids: list[int]) -> None:
    if job_ids:
        with Session(engine()) as db:
            PostgresChat(db).mark_failed_deliveries(job_ids)
