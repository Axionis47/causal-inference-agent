"""Authorized conversation scope for Analysis, independent of its transaction adapter."""

from dataclasses import dataclass
from typing import Protocol
from uuid import UUID


class ChatNotFound(LookupError):
    pass


class ChatConflict(RuntimeError):
    pass


@dataclass(frozen=True)
class ConversationScope:
    id: UUID
    version_id: UUID
    context_revision_id: UUID | None


class ConversationScopeReader(Protocol):
    def read(self, owner_id: UUID, conversation_id: UUID, *, lock: bool = False) -> ConversationScope: ...
