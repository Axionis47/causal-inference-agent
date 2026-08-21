"""Authorized conversation scope for Analysis, independent of its transaction adapter."""

from typing import Protocol
from uuid import UUID

from backend.handoffs import ConversationScope


class ChatNotFound(LookupError):
    pass


class ChatConflict(RuntimeError):
    pass


class ConversationScopeReader(Protocol):
    def read(self, owner_id: UUID, conversation_id: UUID, *, lock: bool = False) -> ConversationScope: ...
