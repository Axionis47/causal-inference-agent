"""Queue, provider, runner, and checked file operations used by Chat."""

from typing import Any, Protocol
from uuid import UUID

from pydantic import BaseModel


class ChatQueue(Protocol):
    def enqueue(self, identity: UUID) -> int: ...


class InvalidChatOutput(ValueError):
    def __init__(self, message: str, raw: str):
        super().__init__(message)
        self.raw = raw


class ChatModel(Protocol):
    def ask(
        self,
        schema: type[BaseModel],
        prompt: str,
        payload: dict[str, object],
        model: str,
        images: list[bytes],
        *,
        choices: dict[str, list[str]] | None = None,
    ) -> BaseModel: ...


class ChatSandbox(Protocol):
    def ready(self) -> dict[str, Any]: ...
    def run(
        self,
        turn_id: UUID,
        receipt_key: str,
        code: str,
        csv_bytes: bytes,
        inputs: dict[str, bytes],
        runtime_hash: str,
    ) -> dict[str, Any]: ...


class ChatArtifactFiles(Protocol):
    def download(self, conversation_id: UUID, artifact_id: UUID, filename: str) -> bytes: ...
    def exploration_inputs(self, conversation_id: UUID, artifact_id: UUID) -> dict[str, bytes]: ...
    def read_output(self, turn_id: UUID, receipt_key: str, filename: str) -> bytes: ...
