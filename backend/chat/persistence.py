"""Detached records and persistence contracts used inside Chat."""

from contextlib import AbstractContextManager
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Protocol
from uuid import UUID

from backend.chat.contracts import ConversationView, TurnProgress
from backend.context.contracts import selected_question
from backend.context.ports import ChatContextProposal
from backend.handoffs import QuestionRevision
from backend.responses import Reply


@dataclass(frozen=True)
class TurnSubmission:
    id: UUID
    conversation_id: UUID
    number: int
    submission_id: UUID
    request_hash: str
    text: str
    inputs: dict[str, Any]
    trace_id: UUID


@dataclass(frozen=True)
class Turn:
    id: UUID
    conversation_id: UUID
    number: int
    request_hash: str
    text: str
    inputs: dict[str, Any]
    trace_id: UUID
    status: str
    stage: str
    calls: int
    receipts: dict[str, Any]
    reply: dict[str, Any] | None
    error: str | None
    created_at: datetime

    def proposal(self, revision: UUID, reply: Reply) -> ChatContextProposal:
        return ChatContextProposal(
            revision, self.id, self.text, reply.proposal_passage, reply.context_edits,
            selected_question(reply.analysis_brief) if reply.analysis_brief else None,
        )

    def can_retry(self, latest: int) -> bool:
        return (
            self.status == "failed" and self.number == latest and self.calls < 24 and self.stage != "rejected"
        )


@dataclass(frozen=True)
class Artifact:
    id: UUID
    turn_id: UUID
    record: dict[str, Any]
    filenames: tuple[str, ...]
    created_at: datetime


@dataclass(frozen=True)
class TranscriptUsage:
    latest: int
    active: bool
    characters: int


class ChatRepository(Protocol):
    def conversation(self, identity: UUID, *, lock: bool = False) -> ConversationView | None: ...
    def conversations(self, version_id: UUID) -> list[ConversationView]: ...
    def add_conversation(
        self, identity: UUID, version_id: UUID, revision_id: UUID | None, submission_id: UUID, title: str
    ) -> ConversationView: ...
    def question(self, conversation: UUID, identity: UUID | None = None) -> QuestionRevision | None: ...
    def add_question(self, conversation: UUID, record: QuestionRevision) -> None: ...
    def selections(self, conversation: ConversationView) -> tuple[UUID | None, dict[UUID, UUID]]: ...
    def add_selection(self, conversation_id: UUID, turn_id: UUID, revision_id: UUID) -> None: ...
    def turn(self, identity: UUID) -> Turn | None: ...
    def progress(self, conversation_id: UUID, turn_id: UUID) -> TurnProgress | None: ...
    def turns(self, conversation_id: UUID) -> list[Turn]: ...
    def transcript_usage(self, conversation_id: UUID) -> TranscriptUsage: ...
    def add_turn(self, submission: TurnSubmission, job_id: int) -> None: ...
    def retry_turn(self, identity: UUID, job_id: int) -> None: ...
    def artifacts(
        self, conversation_id: UUID, *, before: int | None = None, identities: list[UUID] | None = None
    ) -> list[Artifact]: ...
    def commit(self) -> None: ...


class ChatTurnJournal(Protocol):
    def claim(self, identity: UUID) -> AbstractContextManager[Turn | None]: ...
    def turn(self, identity: UUID) -> Turn | None: ...
    def conversation(self, identity: UUID, *, lock: bool = False) -> ConversationView | None: ...
    def history(self, conversation_id: UUID, *, before: int) -> list[dict[str, Any]]: ...
    def artifacts(
        self, conversation_id: UUID, *, before: int | None = None, identities: list[UUID] | None = None
    ) -> list[Artifact]: ...
    def reserve_call(self, identity: UUID, key: str) -> None: ...
    def record_receipt(
        self, identity: UUID, key: str, value: Any, *, output_key: str | None = None
    ) -> None: ...
    def publish(self, identity: UUID, reply: dict[str, Any], artifact: dict[str, Any] | None) -> None: ...
    def fail(self, identity: UUID, error: str, *, rejected: bool) -> None: ...
