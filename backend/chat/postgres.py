"""PostgreSQL ownership of Chat records, transactions and worker mutations."""

from collections.abc import Iterator
from contextlib import contextmanager
from copy import deepcopy
from typing import Any
from uuid import UUID, uuid5

from sqlalchemy import Select, Subquery, func, select, update
from sqlalchemy.orm import Session

from backend.chat.contracts import ConversationView, TurnProgress
from backend.chat.persistence import Artifact, TranscriptUsage, Turn, TurnSubmission
from backend.context.contracts import QuestionSelection
from backend.db import try_worker_lock
from backend.handoffs import QuestionRevision
from backend.models import ChatArtifact, ChatContextSelection, ChatQuestion, ChatTurn, Conversation, now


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


def applied_titles() -> Subquery:
    return select(ChatQuestion.id, ChatQuestion.selection["question"].astext.label("title")).subquery()


class PostgresChat:
    def __init__(self, db: Session):
        self.db = db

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

    def question(self, conversation: UUID, identity: UUID | None = None) -> QuestionRevision | None:
        query = select(ChatQuestion).where(ChatQuestion.conversation_id == conversation)
        if identity:
            query = query.where(ChatQuestion.id == identity)
        row = self.db.scalar(query.order_by(ChatQuestion.revision.desc()).limit(1))
        return QuestionRevision(
            row.id, row.revision, row.context_revision_id,
            QuestionSelection.model_validate(row.selection), row.request_hash,
        ) if row else None

    def add_question(self, conversation: UUID, record: QuestionRevision) -> None:
        self.db.add(ChatQuestion(
            id=record.id, conversation_id=conversation, revision=record.revision,
            context_revision_id=record.context_revision_id, request_hash=record.request_hash,
            selection=record.selection.model_dump(mode="json"),
        ))

    def selections(self, conversation: ConversationView) -> tuple[UUID | None, dict[UUID, UUID]]:
        # At most one selection per turn, with a 60-turn conversation limit.
        rows = self.db.execute(
            select(ChatContextSelection.turn_id, ChatContextSelection.revision_id)
            .where(ChatContextSelection.conversation_id == conversation.id)
            .order_by(ChatContextSelection.created_at.desc(), ChatContextSelection.turn_id.desc())
        )
        applied = {turn: revision for turn, revision in rows}
        return next(iter(applied.values()), conversation.context_revision_id), applied

    def add_selection(self, conversation_id: UUID, turn_id: UUID, revision_id: UUID) -> None:
        self.db.add(
            ChatContextSelection(turn_id=turn_id, conversation_id=conversation_id, revision_id=revision_id)
        )

    def turn(self, identity: UUID) -> Turn | None:
        row = self.db.get(ChatTurn, identity)
        return _turn(row) if row is not None else None

    def progress(self, conversation_id: UUID, turn_id: UUID) -> TurnProgress | None:
        row = self.db.execute(
            select(
                ChatTurn.id, ChatTurn.status, ChatTurn.stage, ChatTurn.calls, ChatTurn.updated_at,
                ChatTurn.status.in_(["succeeded", "failed"]).label("terminal"),
            ).where(ChatTurn.conversation_id == conversation_id, ChatTurn.id == turn_id)
        ).one_or_none()
        return TurnProgress.model_validate(row) if row else None

    def turns(self, conversation_id: UUID) -> list[Turn]:
        query = select(ChatTurn).where(ChatTurn.conversation_id == conversation_id).order_by(ChatTurn.number)
        return [_turn(row) for row in self.db.scalars(query)]

    def history(self, conversation_id: UUID, *, before: int) -> list[dict[str, Any]]:
        query = (
            select(ChatTurn.number, ChatTurn.text, ChatTurn.reply["text"].astext, ChatTurn.status)
            .where(ChatTurn.conversation_id == conversation_id, ChatTurn.number < before)
            .order_by(ChatTurn.number)
        )
        return [
            {"turn": number, "user": user, "assistant": {"text": reply} if reply else None, "status": status}
            for number, user, reply, status in self.db.execute(query)
        ]

    def transcript_usage(self, conversation_id: UUID) -> TranscriptUsage:
        latest, active, characters = self.db.execute(
            select(
                func.max(ChatTurn.number),
                func.bool_or(ChatTurn.status.in_(["queued", "running"])),
                func.sum(func.length(ChatTurn.text) + func.coalesce(func.length(ChatTurn.reply["text"].astext), 0)),
            ).where(ChatTurn.conversation_id == conversation_id)
        ).one()
        return TranscriptUsage(latest or 0, active or False, characters or 0)

    def add_turn(self, submission: TurnSubmission, job_id: int) -> None:
        self.db.add(ChatTurn(**vars(submission), job_id=job_id))

    def retry_turn(self, identity: UUID, job_id: int) -> None:
        self.db.execute(
            update(ChatTurn).where(ChatTurn.id == identity)
            .values(job_id=job_id, status="queued", error=None, updated_at=now())
        )

    def artifact_manifest(self, conversation_id: UUID, identity: UUID) -> dict[str, object] | None:
        return self.db.scalar(
            select(ChatArtifact.files).join(ChatTurn)
            .where(ChatArtifact.id == identity, ChatTurn.conversation_id == conversation_id, ChatTurn.status == "succeeded")
        )

    def artifacts(
        self, conversation_id: UUID, *, before: int | None = None, identities: list[UUID] | None = None
    ) -> list[Artifact]:
        if identities == []:
            return []
        query = select(ChatArtifact).join(ChatTurn).where(
            ChatTurn.conversation_id == conversation_id, ChatTurn.status == "succeeded",
        )
        if before is not None:
            query = query.where(ChatTurn.number < before)
        if identities is not None:
            query = query.where(ChatArtifact.id.in_(identities))
        return [_artifact(row) for row in self.db.scalars(query.order_by(ChatTurn.number))]

    def commit(self) -> None:
        self.db.commit()

    @contextmanager
    def claim(self, identity: UUID) -> Iterator[Turn | None]:
        with try_worker_lock(self.db, identity) as acquired:
            row = self.db.get(ChatTurn, identity) if acquired else None
            if row is None or row.status in {"succeeded", "failed"}:
                yield None
                return
            row.status, row.error, row.updated_at = "running", None, now()
            self.db.commit()
            yield _turn(row)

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

    def mark_failed_deliveries(self, job_ids: Select[int]) -> None:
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
