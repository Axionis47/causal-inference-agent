"""Detached records and persistence contracts used inside Chat."""

from contextlib import AbstractContextManager
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Protocol
from uuid import UUID

from backend.chat.contracts import ConversationView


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


class ChatRepository(Protocol):
    def conversation_version(self, identity: UUID) -> UUID | None: ...
    def conversation(self, identity: UUID, *, lock: bool = False) -> ConversationView | None: ...
    def conversations(self, version_id: UUID) -> list[ConversationView]: ...
    def add_conversation(
        self, identity: UUID, version_id: UUID, revision_id: UUID | None, submission_id: UUID, title: str
    ) -> ConversationView: ...
    def selected_revision(self, conversation: ConversationView) -> UUID | None: ...
    def selections(self, conversation_id: UUID) -> dict[UUID, UUID]: ...
    def selection(self, turn_id: UUID) -> UUID | None: ...
    def add_selection(self, conversation_id: UUID, turn_id: UUID, revision_id: UUID) -> None: ...
    def turn(self, identity: UUID) -> Turn | None: ...
    def turns(self, conversation_id: UUID, *, before: int | None = None) -> list[Turn]: ...
    def latest_number(self, conversation_id: UUID) -> int: ...
    def has_active_turn(self, conversation_id: UUID) -> bool: ...
    def add_turn(self, submission: TurnSubmission) -> None: ...
    def set_delivery(self, identity: UUID, job_id: int, *, retry: bool = False) -> None: ...
    def artifact(self, conversation_id: UUID, identity: UUID) -> Artifact | None: ...
    def artifacts(self, conversation_id: UUID, *, before: int | None = None) -> list[Artifact]: ...
    def commit(self) -> None: ...


class ChatTurnJournal(Protocol):
    def claim(self, identity: UUID) -> AbstractContextManager[Turn | None]: ...
    def turn(self, identity: UUID) -> Turn | None: ...
    def conversation(self, identity: UUID, *, lock: bool = False) -> ConversationView | None: ...
    def turns(self, conversation_id: UUID, *, before: int | None = None) -> list[Turn]: ...
    def artifacts(self, conversation_id: UUID, *, before: int | None = None) -> list[Artifact]: ...
    def reserve_call(self, identity: UUID, key: str) -> None: ...
    def record_receipt(
        self, identity: UUID, key: str, value: Any, *, output_key: str | None = None
    ) -> None: ...
    def publish(self, identity: UUID, reply: dict[str, Any], artifact: dict[str, Any] | None) -> None: ...
    def fail(self, identity: UUID, error: str, *, rejected: bool) -> None: ...
    def mark_failed_deliveries(self, job_ids: list[int]) -> None: ...
