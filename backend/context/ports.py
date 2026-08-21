"""Detached revision reads and the explicit Chat proposal connection."""

from dataclasses import dataclass
from typing import Protocol
from uuid import UUID

from backend.context.contracts import (
    ContextEdit,
    QuestionSelection,
    RetrievedContext,
)
from backend.datasets.ports import DatasetVersionRef


class ContextNotFound(LookupError):
    pass


class ContextConflict(RuntimeError):
    pass


@dataclass(frozen=True)
class ChatContextProposal:
    base_revision_id: UUID
    turn_id: UUID
    message: str
    supporting_passage: str
    edits: list[ContextEdit]
    brief: QuestionSelection | None


class ChatContext(Protocol):
    def require_revision(self, version_id: UUID, revision_id: UUID) -> None: ...
    def read_revision_keys(
        self, version_id: UUID, revision_id: UUID, keys: list[str]
    ) -> RetrievedContext: ...
    def current_revision_id(self, version_id: UUID) -> UUID | None: ...
    def validate_proposal(self, version: DatasetVersionRef, proposal: ChatContextProposal) -> None: ...
    def stage_chat_application(self, version: DatasetVersionRef, proposal: ChatContextProposal) -> tuple[UUID, QuestionSelection | None]: ...
