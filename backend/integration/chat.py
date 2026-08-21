"""Wire Chat HTTP operations, scoped Analysis reads and worker delivery."""

from uuid import UUID

from sqlalchemy import Select
from sqlalchemy.orm import Session

from backend.chat.adapters import ExplorationSandbox, LocalChatArtifactFiles, PreparedChatModel
from backend.chat.application import ChatApplication, ConversationAccess
from backend.chat.delivery import ProcrastinateChatQueue
from backend.chat.ports import ConversationScopeReader
from backend.chat.postgres import PostgresChat
from backend.chat.postgres import applied_titles as applied_titles
from backend.chat.worker import ChatTurnProcessor
from backend.config import settings
from backend.db import engine
from backend.handoffs import QuestionRevision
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


def frozen_question(db: Session, conversation: UUID, identity: UUID) -> QuestionRevision | None:
    return PostgresChat(db).question(conversation, identity)


def conversation_scope_reader(db: Session) -> ConversationScopeReader:
    return ConversationAccess(PostgresChat(db), dataset_reader(db))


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


def mark_chat_deliveries_failed(job_ids: Select[int]) -> None:
    with Session(engine()) as db:
        PostgresChat(db).mark_failed_deliveries(job_ids)
