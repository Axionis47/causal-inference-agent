"""Detached revision reads and the explicit Chat proposal connection."""

from dataclasses import dataclass
from typing import Protocol
from uuid import UUID

from pydantic import BaseModel, JsonValue

from backend.context.contracts import (
    ContextContent,
    ContextEdit,
    QuestionSelection,
    RetrievedContext,
)
from backend.datasets.ports import DatasetVersionRef


class ContextNotFound(LookupError):
    pass


class ContextConflict(RuntimeError):
    pass


class SavedContextDisplay(BaseModel):
    revision_id: UUID
    hash: str
    content: dict[str, JsonValue]


@dataclass(frozen=True)
class BoundContextRevision:
    version_id: UUID
    revision_id: UUID
    content: ContextContent
    saved_display: SavedContextDisplay


@dataclass(frozen=True)
class ChatContextProposal:
    base_revision_id: UUID
    turn_id: UUID
    message: str
    supporting_passage: str
    edits: list[ContextEdit]
    brief: QuestionSelection | None


class ContextRevisionReader(Protocol):
    def require_revision(self, version_id: UUID, revision_id: UUID) -> BoundContextRevision: ...
    def read_revision_keys(
        self, version_id: UUID, revision_id: UUID, keys: list[str]
    ) -> RetrievedContext: ...


class ChatContext(ContextRevisionReader, Protocol):
    def current_revision_id(self, version_id: UUID) -> UUID | None: ...
    def validate_proposal(self, version: DatasetVersionRef, proposal: ChatContextProposal) -> None: ...
    def stage_chat_application(self, version: DatasetVersionRef, proposal: ChatContextProposal) -> UUID: ...
