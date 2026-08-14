"""Analysis discussion data shared with its session-bound consumer."""

from dataclasses import dataclass
from typing import Any, Protocol, TypedDict
from uuid import UUID


class AnalysisBinding(TypedDict):
    snapshot_hash: str | None
    result_hash: str | None
    status: str


@dataclass(frozen=True)
class AnalysisMaterial:
    id: UUID
    question: str
    binding: AnalysisBinding
    snapshot: dict[str, Any] | None
    result: dict[str, Any] | None


class AnalysisDiscussionReader(Protocol):
    def capture(self, conversation_id: UUID) -> dict[str, AnalysisBinding]: ...
    def views(
        self, conversation_id: UUID, identities: list[UUID], bindings: dict[str, AnalysisBinding] | None
    ) -> list[AnalysisMaterial]: ...
