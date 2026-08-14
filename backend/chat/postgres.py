"""PostgreSQL ownership of Chat records, transactions and worker mutations."""

from collections.abc import Iterator
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import asdict
from typing import Any
from uuid import UUID, uuid5

from sqlalchemy import Engine, func, select, text, update
from sqlalchemy.orm import Session

from backend.chat.contracts import ConversationView
from backend.chat.persistence import Artifact, Turn, TurnSubmission
from backend.models import ChatArtifact, ChatContextSelection, ChatTurn, Conversation, now


def _turn(row: ChatTurn) -> Turn:
    receipts = deepcopy(row.receipts)
    for key, value in receipts.items():
        if (
            (key == "exploration" or key.startswith("tool:"))
            and isinstance(value, dict)
            and isinstance(value.get("files"), dict)
        ):
            receipts[key] = {**value, "files": list(value["files"])}
    return Turn(
        row.id,
        row.conversation_id,
        row.number,
        row.request_hash,
        row.text,
        deepcopy(row.inputs),
        row.trace_id,
        row.status,
        row.stage,
        row.calls,
        receipts,
        deepcopy(row.reply),
        row.error,
        row.created_at,
    )


def _artifact(row: ChatArtifact) -> Artifact:
    return Artifact(row.id, row.turn_id, deepcopy(row.record), tuple(row.files), row.created_at)


class PostgresChat:
    def __init__(self, db: Session):
        self.db = db

    def conversation_version(self, identity: UUID) -> UUID | None:
        return self.db.scalar(select(Conversation.version_id).where(Conversation.id == identity))

    def conversation(self, identity: UUID, *, lock: bool = False) -> ConversationView | None:
        query = select(Conversation).where(Conversation.id == identity)
        if lock:
            query = query.with_for_update(of=Conversation)
        row = self.db.scalar(query)
        return ConversationView.model_validate(row) if row is not None else None

    def conversations(self, version_id: UUID) -> list[ConversationView]:
        return [
            ConversationView.model_validate(row)
            for row in self.db.scalars(
                select(Conversation)
                .where(Conversation.version_id == version_id)
                .order_by(Conversation.created_at.desc())
            )
        ]

    def add_conversation(
        self, identity: UUID, version_id: UUID, revision_id: UUID | None, submission_id: UUID, title: str
    ) -> ConversationView:
        row = Conversation(
            id=identity,
            version_id=version_id,
            context_revision_id=revision_id,
            submission_id=submission_id,
            title=title,
        )
        self.db.add(row)
        self.db.flush()
        return ConversationView.model_validate(row)

    def selected_revision(self, conversation: ConversationView) -> UUID | None:
        selected = self.db.scalar(
            select(ChatContextSelection.revision_id)
            .where(ChatContextSelection.conversation_id == conversation.id)
            .order_by(ChatContextSelection.created_at.desc())
            .limit(1)
        )
        return selected or conversation.context_revision_id

    def selections(self, conversation_id: UUID) -> dict[UUID, UUID]:
        return {
            turn_id: revision_id
            for turn_id, revision_id in self.db.execute(
                select(ChatContextSelection.turn_id, ChatContextSelection.revision_id).where(
                    ChatContextSelection.conversation_id == conversation_id
                )
            )
        }

    def selection(self, turn_id: UUID) -> UUID | None:
        row = self.db.get(ChatContextSelection, turn_id)
        return row.revision_id if row is not None else None

    def add_selection(self, conversation_id: UUID, turn_id: UUID, revision_id: UUID) -> None:
        self.db.add(
            ChatContextSelection(turn_id=turn_id, conversation_id=conversation_id, revision_id=revision_id)
        )

    def turn(self, identity: UUID) -> Turn | None:
        row = self.db.get(ChatTurn, identity)
        return _turn(row) if row is not None else None

    def turns(self, conversation_id: UUID, *, before: int | None = None) -> list[Turn]:
        query = select(ChatTurn).where(ChatTurn.conversation_id == conversation_id)
        if before is not None:
            query = query.where(ChatTurn.number < before)
        return [_turn(row) for row in self.db.scalars(query.order_by(ChatTurn.number))]

    def latest_number(self, conversation_id: UUID) -> int:
        return (
            self.db.scalar(
                select(func.max(ChatTurn.number)).where(ChatTurn.conversation_id == conversation_id)
            )
            or 0
        )

    def has_active_turn(self, conversation_id: UUID) -> bool:
        return (
            self.db.scalar(
                select(ChatTurn.id)
                .where(
                    ChatTurn.conversation_id == conversation_id, ChatTurn.status.in_(["queued", "running"])
                )
                .limit(1)
            )
            is not None
        )

    def add_turn(self, submission: TurnSubmission) -> None:
        self.db.add(ChatTurn(**asdict(submission)))
        self.db.flush()

    def set_delivery(self, identity: UUID, job_id: int, *, retry: bool = False) -> None:
        row = self._required_turn(identity)
        if retry:
            row.status, row.error, row.updated_at = "queued", None, now()
        row.job_id = job_id

    def _artifact_row(self, conversation_id: UUID, identity: UUID) -> ChatArtifact | None:
        return self.db.scalar(
            select(ChatArtifact)
            .join(ChatTurn)
            .where(ChatArtifact.id == identity, ChatTurn.conversation_id == conversation_id)
        )

    def artifact(self, conversation_id: UUID, identity: UUID) -> Artifact | None:
        row = self._artifact_row(conversation_id, identity)
        return _artifact(row) if row is not None else None

    def artifact_manifest(self, conversation_id: UUID, identity: UUID) -> dict[str, object] | None:
        row = self._artifact_row(conversation_id, identity)
        return deepcopy(row.files) if row is not None else None

    def artifacts(self, conversation_id: UUID, *, before: int | None = None) -> list[Artifact]:
        query = select(ChatArtifact).join(ChatTurn).where(ChatTurn.conversation_id == conversation_id)
        if before is not None:
            query = query.where(ChatTurn.number < before)
        return [_artifact(row) for row in self.db.scalars(query.order_by(ChatTurn.number))]

    def commit(self) -> None:
        self.db.commit()

    @contextmanager
    def claim(self, identity: UUID) -> Iterator[Turn | None]:
        key = int.from_bytes(identity.bytes[:8], "big", signed=True)
        bind = self.db.get_bind()
        assert isinstance(bind, Engine)
        with bind.connect().execution_options(isolation_level="AUTOCOMMIT") as guard:
            if not guard.scalar(text("SELECT pg_try_advisory_lock(:key)"), {"key": key}):
                yield None
                return
            try:
                row = self.db.get(ChatTurn, identity)
                if row is None or row.status in {"succeeded", "failed"}:
                    yield None
                    return
                row.status, row.error, row.updated_at = "running", None, now()
                self.db.commit()
                yield _turn(row)
            finally:
                guard.execute(text("SELECT pg_advisory_unlock(:key)"), {"key": key})

    def _required_turn(self, identity: UUID) -> ChatTurn:
        row = self.db.get(ChatTurn, identity)
        assert row is not None
        return row

    def reserve_call(self, identity: UUID, key: str) -> None:
        row = self._required_turn(identity)
        if row.calls >= 24:
            raise ValueError(
                "This turn exhausted its 24-call allowance. Send a new message; previous work remains recorded."
            )
        row.calls += 1
        row.stage, row.updated_at = key, now()
        self.db.commit()

    def record_receipt(self, identity: UUID, key: str, value: Any, *, output_key: str | None = None) -> None:
        row = self._required_turn(identity)
        if key == "exploration":
            manifest = self._output_manifest(row, output_key) if output_key is not None else {}
            value = {**value, "files": manifest}
        row.receipts = {**row.receipts, key: value}
        row.updated_at = now()
        self.db.commit()

    def output_entry(self, identity: UUID, key: str, filename: str) -> object:
        return self._output_manifest(self._required_turn(identity), key)[filename]

    @staticmethod
    def _output_manifest(row: ChatTurn, output_key: str) -> dict[str, object]:
        output = row.receipts[output_key]
        assert isinstance(output, dict)
        manifest = output["files"]
        assert isinstance(manifest, dict)
        return manifest

    def publish(self, identity: UUID, reply: dict[str, Any], artifact: dict[str, Any] | None) -> None:
        row = self._required_turn(identity)
        if artifact is not None:
            artifact_id = uuid5(identity, "artifact")
            if self.db.get(ChatArtifact, artifact_id) is None:
                self.db.add(
                    ChatArtifact(
                        id=artifact_id,
                        turn_id=identity,
                        record=artifact,
                        files=self._output_manifest(row, "exploration"),
                    )
                )
        row.reply = reply
        row.status, row.stage, row.error, row.updated_at = "succeeded", "complete", None, now()
        self.db.commit()

    def fail(self, identity: UUID, error: str, *, rejected: bool) -> None:
        self.db.rollback()
        row = self._required_turn(identity)
        if row.status != "succeeded":
            row.status, row.error, row.updated_at = "failed", error, now()
            if rejected:
                row.stage = "rejected"
            self.db.commit()

    def mark_failed_deliveries(self, job_ids: list[int]) -> None:
        if job_ids:
            self.db.execute(
                update(ChatTurn)
                .where(ChatTurn.job_id.in_(job_ids), ChatTurn.status.in_(["queued", "running"]))
                .values(
                    status="failed",
                    error="The worker delivery failed. Retry this turn to continue its saved work.",
                    updated_at=now(),
                )
            )
            self.db.commit()
