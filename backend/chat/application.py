"""Authorized Chat operations and the conversation transaction boundary."""

from dataclasses import dataclass
from uuid import UUID, uuid4, uuid5

from backend.chat import prompts
from backend.chat.contracts import (
    ArtifactView,
    ConversationDetail,
    ConversationView,
    CreateConversation,
    Exploration,
    SaveQuestion,
    ScriptAttempt,
    SendTurn,
    TurnProgress,
    TurnView,
)
from backend.chat.persistence import ChatRepository, Turn, TurnSubmission
from backend.chat.ports import ChatConflict, ChatNotFound
from backend.chat.runtime_ports import ChatArtifactFiles, ChatQueue
from backend.context.contracts import QuestionSelection
from backend.context.ports import ChatContext
from backend.datasets.ports import DatasetReader, DatasetVersionRef
from backend.fingerprints import fingerprint
from backend.handoffs import AnalysisDiscussionReader, ConversationScope, QuestionRevision
from backend.responses import Reply


def _turn_view(
    turn: Turn, latest: int, original_revision: UUID | None = None, applied_revision: UUID | None = None
) -> TurnView:
    scripts = sorted(
        (int(key.removeprefix("tool:")), value)
        for key, value in turn.receipts.items()
        if key.startswith("tool:") and isinstance(value, dict) and "ok" in value
    )
    return TurnView.model_validate(
        {
            "id": turn.id,
            "number": turn.number,
            "text": turn.text,
            "status": turn.status,
            "stage": turn.stage,
            "calls": turn.calls,
            "reply": turn.reply,
            "error": turn.error,
            "trace_id": turn.trace_id,
            "created_at": turn.created_at,
            "retryable": turn.can_retry(latest),
            "script_attempts": [
                ScriptAttempt(step=index + 1, ok=bool(value["ok"]), stderr=str(value["stderr"]))
                for index, (_, value) in enumerate(scripts)
            ],
            "mode": turn.inputs.get("mode", "chat"),
            "context_revision_id": turn.inputs.get("context_revision_id", original_revision),
            "applied_revision_id": applied_revision,
            "question_id": turn.inputs.get("question_id"),
        }
    )


@dataclass(frozen=True)
class ConversationAccess:
    repository: ChatRepository
    datasets: DatasetReader

    def owned(
        self, owner_id: UUID, identity: UUID, *, lock: bool = False
    ) -> tuple[ConversationView, DatasetVersionRef]:
        chat = self.repository.conversation(identity)
        version = self.datasets.find_owned_version(owner_id, chat.version_id) if chat else None
        if chat is None or version is None:
            raise ChatNotFound("Conversation not found.")
        # Only an authorized writer can take the conversation lock.
        if lock and self.repository.conversation(identity, lock=True) != chat:
            raise ChatNotFound("Conversation not found.")
        return chat, version

    def read(self, owner_id: UUID, conversation_id: UUID, *, lock: bool = False) -> ConversationScope:
        chat, _ = self.owned(owner_id, conversation_id, lock=lock)
        selected, _ = self.repository.selections(chat)
        return ConversationScope(chat.id, chat.version_id, selected, self.active_question(chat.id, selected))

    def active_question(self, conversation: UUID, selected: UUID | None) -> QuestionRevision | None:
        current = self.repository.question(conversation)
        return current if current and current.context_revision_id == selected else None


@dataclass(frozen=True)
class ChatApplication(ConversationAccess):
    context: ChatContext
    analysis: AnalysisDiscussionReader
    queue: ChatQueue
    artifact_files: ChatArtifactFiles
    model: str

    def create(self, owner_id: UUID, version_id: UUID, body: CreateConversation) -> ConversationView:
        if self.datasets.find_owned_version(owner_id, version_id, lock=True) is None:
            raise ChatNotFound("Dataset version not found.")
        title = body.title.strip()
        if not title:
            raise ValueError("Give the conversation a title.")
        identity = uuid5(version_id, f"conversation:{body.submission_id}")
        conversation = self.repository.conversation(identity)
        if conversation is None:
            if body.context_revision_id:
                self.context.require_revision(version_id, body.context_revision_id)
            conversation = self.repository.add_conversation(
                identity, version_id, body.context_revision_id, body.submission_id, title
            )
        elif conversation.title != title or conversation.context_revision_id != body.context_revision_id:
            raise ChatConflict("This conversation submission has different inputs.")
        self.repository.commit()
        return conversation

    def list(self, owner_id: UUID, version_id: UUID) -> list[ConversationView]:
        if self.datasets.find_owned_version(owner_id, version_id) is None:
            raise ChatNotFound("Dataset version not found.")
        return self.repository.conversations(version_id)

    def _detail(self, conversation: ConversationView) -> ConversationDetail:
        turns = self.repository.turns(conversation.id)
        artifacts = self.repository.artifacts(conversation.id)
        current = self.context.current_revision_id(conversation.version_id)
        selected, applied = self.repository.selections(conversation)
        current_question = self.active_question(conversation.id, selected)
        return ConversationDetail(
            question_id=current_question.id if current_question else None,
            **conversation.model_dump(exclude={"context_revision_id"}),
            context_revision_id=selected,
            turns=[
                _turn_view(turn, len(turns), conversation.context_revision_id, applied.get(turn.id))
                for turn in turns
            ],
            artifacts=[
                ArtifactView(
                    id=artifact.id,
                    turn_id=artifact.turn_id,
                    record=Exploration.model_validate(artifact.record["exploration"]),
                    facts=artifact.record["facts"],
                    filenames=list(artifact.filenames),
                    created_at=artifact.created_at,
                )
                for artifact in artifacts
            ],
            newer_context_available=current is not None and current != selected,
        )

    def open(self, owner_id: UUID, conversation_id: UUID) -> ConversationDetail:
        chat, _ = self.owned(owner_id, conversation_id)
        return self._detail(chat)

    def progress(self, owner_id: UUID, conversation_id: UUID, turn_id: UUID) -> TurnProgress:
        self.owned(owner_id, conversation_id)
        progress = self.repository.progress(conversation_id, turn_id)
        if progress is None:
            raise ChatNotFound("Message not found.")
        return progress

    def _message(self, conversation_id: UUID, turn_id: UUID) -> Turn:
        turn = self.repository.turn(turn_id)
        if turn is None or turn.conversation_id != conversation_id:
            raise ChatNotFound("Message not found.")
        return turn

    def send(self, owner_id: UUID, conversation_id: UUID, body: SendTurn) -> TurnView:
        chat, _ = self.owned(owner_id, conversation_id, lock=True)
        identity = uuid5(chat.id, f"turn:{body.submission_id}")
        digest = fingerprint(body.model_dump(mode="json"))
        usage = self.repository.transcript_usage(chat.id)
        latest = usage.latest
        existing = self.repository.turn(identity)
        if existing is not None:
            if existing.request_hash != digest:
                raise ChatConflict("This message submission has different inputs.")
            return _turn_view(existing, latest)
        if not body.text.strip():
            raise ValueError("Write a message before sending.")
        if latest != body.expected_turn:
            raise ChatConflict("This conversation changed. Refresh before sending your message.")
        if latest >= 60:
            raise ChatConflict(
                "This conversation reached its 60-turn limit. Start a new chat; its saved history remains available."
            )
        if usage.active:
            raise ChatConflict("A reply is already in progress. Wait for it before sending another message.")
        artifacts = self.repository.artifacts(chat.id, before=latest + 1, identities=body.artifact_ids)
        if {item.id for item in artifacts} != set(body.artifact_ids):
            raise ChatNotFound("Artifact not found in this conversation.")
        analyses = self.analysis.capture(chat.id, body.analysis_ids)
        if set(analyses) != {str(run) for run in body.analysis_ids}:
            raise ChatNotFound("Published result not found in this conversation.")
        selected, _ = self.repository.selections(chat)
        question = self.active_question(chat.id, selected)
        inputs = {
            "mode": body.mode,
            "question_id": str(question.id) if question else None,
            "question": question.selection.model_dump(mode="json") if question else None,
            "context_revision_id": str(selected) if selected else None,
            "analysis_ids": [str(run) for run in body.analysis_ids],
            "analysis_bindings": analyses,
            "artifact_ids": [str(a) for a in body.artifact_ids],
            "model": self.model,
            "contract": prompts.VERSION,
            "interpret": prompts.INTERPRET,
            "discuss": prompts.DISCUSS,
            "explore": prompts.EXPLORE,
            "finish": prompts.FINISH,
        }
        if usage.characters + len(body.text) > 240_000:
            raise ChatConflict(
                "This conversation has reached its context limit. Start a new chat; no earlier messages were silently dropped."
            )
        submission = TurnSubmission(
            identity, chat.id, latest + 1, body.submission_id, digest, body.text, inputs, uuid4()
        )
        self.repository.add_turn(submission, self.queue.enqueue(identity))
        self.repository.commit()
        return _turn_view(self._message(chat.id, identity), latest + 1)

    def retry(self, owner_id: UUID, conversation_id: UUID, turn_id: UUID) -> TurnView:
        chat, _ = self.owned(owner_id, conversation_id, lock=True)
        turn = self._message(chat.id, turn_id)
        latest = self.repository.transcript_usage(chat.id).latest
        if turn.status != "failed":
            return _turn_view(turn, latest)
        if not turn.can_retry(latest):
            raise ChatConflict(
                "This turn cannot be retried after a later message or an exhausted budget. Send a new message."
            )
        self.repository.retry_turn(turn.id, self.queue.enqueue(turn.id))
        self.repository.commit()
        return _turn_view(self._message(chat.id, turn.id), latest)

    def _store_question(
        self, chat: ConversationView, revision: UUID, identity: UUID, selection: QuestionSelection, digest: str,
    ) -> None:
        last = self.repository.question(chat.id)
        self.repository.add_question(chat.id, QuestionRevision(
            identity, last.revision + 1 if last else 1, revision, selection, digest,
        ))

    def save_question(self, owner_id: UUID, conversation_id: UUID, body: SaveQuestion) -> ConversationDetail:
        chat, _ = self.owned(owner_id, conversation_id, lock=True)
        identity = uuid5(chat.id, f"question:{body.submission_id}")
        digest = fingerprint(body.model_dump(mode="json"))
        saved = self.repository.question(chat.id, identity)
        if saved:
            if saved.request_hash != digest:
                raise ChatConflict("This submission already saved a different question.")
            return self._detail(chat)
        selected, _ = self.repository.selections(chat)
        current = self.active_question(chat.id, selected)
        if not selected or body.expected_context_revision_id != selected or (
            current.id if current else None
        ) != body.expected_question_id:
            raise ChatConflict("The applied question or Context Pack changed. Review it before saving.")
        if not body.question.strip():
            raise ValueError("Write a question before applying it.")
        self._store_question(chat, selected, identity, QuestionSelection(question=body.question.strip()), digest)
        self.repository.commit()
        return self._detail(chat)

    def apply(self, owner_id: UUID, conversation_id: UUID, turn_id: UUID) -> ConversationDetail:
        chat, version = self.owned(owner_id, conversation_id, lock=True)
        turn = self._message(chat.id, turn_id)
        selected, applied = self.repository.selections(chat)
        if turn_id in applied:
            return self._detail(chat)
        if turn.status != "succeeded" or turn.inputs.get("mode") != "context" or not turn.reply:
            raise ChatConflict("This turn has no completed context proposal.")
        reply = Reply.model_validate(turn.reply)
        binding = turn.inputs.get("context_revision_id")
        if not selected or str(selected) != binding or (not reply.context_edits and reply.analysis_brief is None):
            raise ChatConflict("This proposal is missing or its context changed. Discuss a fresh proposal.")
        if self.repository.transcript_usage(chat.id).active:
            raise ChatConflict("Wait for the active reply before applying context changes.")
        current = self.active_question(chat.id, selected)
        if turn.inputs.get("question_id") != (str(current.id) if current else None):
            raise ChatConflict("The applied question changed. Discuss a fresh proposal.")
        revision, question = self.context.stage_chat_application(version, turn.proposal(selected, reply))
        if question is None:
            # Keep the request text on a factual edit. Evidence links cannot cross revisions.
            previous = current.selection if current else self.context.read_revision_keys(
                version.id, selected, ["analysis_brief"],
            ).content.analysis_brief
            if previous and previous.question.strip():
                question = QuestionSelection(question=previous.question)
        if question:
            self._store_question(chat, revision, uuid5(turn.id, "applied-question"), question, turn.request_hash)
        self.repository.add_selection(chat.id, turn.id, revision)
        self.repository.commit()
        return self._detail(chat)

    def download(
        self, owner_id: UUID, conversation_id: UUID, artifact_id: UUID, filename: str
    ) -> bytes:
        chat, _ = self.owned(owner_id, conversation_id)
        return self.artifact_files.download(chat.id, artifact_id, filename)
