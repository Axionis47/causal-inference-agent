"""Conversation scope and published results shared by Chat and Analysis."""

from dataclasses import dataclass
from typing import Any, Protocol, TypedDict
from uuid import UUID

from backend.context.contracts import QuestionSelection


@dataclass(frozen=True)
class QuestionRevision:
    id: UUID
    revision: int
    context_revision_id: UUID
    selection: QuestionSelection
    request_hash: str


@dataclass(frozen=True)
class ConversationScope:
    id: UUID
    version_id: UUID
    context_revision_id: UUID | None
    question: QuestionRevision | None = None


class AnalysisBinding(TypedDict):
    snapshot_hash: str
    result_hash: str
    status: str


@dataclass(frozen=True)
class AnalysisMaterial:
    id: UUID
    question: str
    binding: AnalysisBinding
    snapshot: dict[str, Any]
    result: dict[str, Any]


class AnalysisDiscussionReader(Protocol):
    def capture(
        self, conversation_id: UUID, identities: list[UUID], *, lock: bool = False
    ) -> dict[str, AnalysisBinding]: ...
    def views(
        self, conversation_id: UUID, identities: list[UUID], bindings: dict[str, AnalysisBinding]
    ) -> list[AnalysisMaterial]: ...
