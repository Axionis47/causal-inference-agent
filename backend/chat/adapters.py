"""Model Access, exploration runner, and private file adapters for Chat."""

from typing import Any
from uuid import UUID, uuid5

from pydantic import BaseModel

from backend import model_access
from backend.chat.persistence import ChatTurnJournal
from backend.chat.ports import ChatNotFound
from backend.chat.postgres import PostgresChat
from backend.chat.prompts import DISCUSS
from backend.chat.runtime_ports import InvalidChatOutput
from backend.execution import runner
from backend.responses import ProposedReply, Reply
from backend.storage import LocalFiles


class PreparedChatModel:
    def ask(
        self,
        schema: type[BaseModel],
        prompt: str,
        payload: dict[str, object],
        model: str,
        images: list[bytes],
        *,
        choices: dict[str, list[str]] | None = None,
    ) -> BaseModel:
        # A pending older turn can still use the reply shape named by its frozen prompt.
        provider_contract = ProposedReply if schema is Reply and prompt == DISCUSS else schema
        encoded = (
            model_access.encode_schema(provider_contract.model_json_schema(), choices=choices)
            if choices is not None or provider_contract is not schema
            else None
        )
        try:
            return model_access.structured(
                model_access.prepare(schema, prompt, payload, model, images=images, encoded_schema=encoded)
            )
        except model_access.InvalidModelOutput as error:
            raise InvalidChatOutput(str(error), error.raw) from error


class ExplorationSandbox:
    """Recover the private runner receipt and journal it before yielding file names."""

    def __init__(self, journal: ChatTurnJournal):
        self.journal = journal

    def ready(self) -> dict[str, Any]:
        return runner.ready()

    def run(
        self,
        turn_id: UUID,
        receipt_key: str,
        code: str,
        csv_bytes: bytes,
        inputs: dict[str, bytes],
        runtime_hash: str,
    ) -> dict[str, Any]:
        result = runner.run(uuid5(turn_id, receipt_key), code, csv_bytes, inputs, runtime_hash)
        self.journal.record_receipt(turn_id, receipt_key, result)
        return {**result, "files": list(result["files"])}


class LocalChatArtifactFiles:
    def __init__(self, repository: PostgresChat, storage: LocalFiles):
        self.repository = repository
        self.storage = storage

    def _manifest(self, conversation_id: UUID, artifact_id: UUID) -> dict[str, object]:
        manifest = self.repository.artifact_manifest(conversation_id, artifact_id)
        if manifest is None:
            raise ChatNotFound("Artifact not found in this conversation.")
        return manifest

    def download(self, conversation_id: UUID, artifact_id: UUID, filename: str) -> bytes:
        entry = self._manifest(conversation_id, artifact_id).get(filename)
        if not isinstance(entry, dict):
            raise ChatNotFound("Artifact file not found.")
        return self._read(entry)

    def exploration_inputs(self, conversation_id: UUID, artifact_id: UUID) -> dict[str, bytes]:
        return {
            f"artifact_{artifact_id}/{name}": self._read(entry)
            for name, entry in self._manifest(conversation_id, artifact_id).items()
            if name.endswith((".csv", ".json", ".png", ".txt")) and isinstance(entry, dict)
        }

    def read_output(self, turn_id: UUID, receipt_key: str, filename: str) -> bytes:
        return self._read(self.repository.output_entry(turn_id, receipt_key, filename))

    def _read(self, entry: object) -> bytes:
        assert isinstance(entry, dict)
        return self.storage.read(str(entry["key"]), str(entry["sha256"]))
