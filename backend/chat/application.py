"""Authorized Chat operations and the conversation transaction boundary."""

import json
from uuid import UUID, uuid4, uuid5

from backend.chat import prompts
from backend.chat.contracts import (
    ArtifactView,
    ConversationDetail,
    ConversationView,
    CreateConversation,
    Exploration,
    ScriptAttempt,
    SendTurn,
    TurnView,
)
from backend.chat.persistence import ChatRepository, Turn, TurnSubmission
from backend.chat.ports import ChatConflict, ChatNotFound, ConversationScope
from backend.chat.runtime_ports import ChatArtifactFiles, ChatQueue
from backend.context.contracts import selected_question
from backend.context.ports import ChatContext, ChatContextProposal
from backend.datasets.ports import DatasetReader
from backend.fingerprints import fingerprint
from backend.handoffs import AnalysisDiscussionReader
from backend.responses import Reply


def _turn_view(
    turn: Turn, latest: int, original_revision: UUID | None = None, applied_revision: UUID | None = None
) -> TurnView:
    scripts = [
        value
        for key, value in sorted(
            turn.receipts.items(),
            key=lambda entry: int(entry[0].split(":")[1]) if entry[0].startswith("tool:") else -1,
        )
        if key.startswith("tool:") and isinstance(value, dict) and "ok" in value
    ]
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
                for index, value in enumerate(scripts)
            ],
            "mode": turn.inputs.get("mode", "chat"),
            "context_revision_id": turn.inputs.get("context_revision_id", original_revision),
            "applied_revision_id": applied_revision,
        }
    )


class ChatApplication:
    def __init__(
        self,
        repository: ChatRepository,
        datasets: DatasetReader,
        context: ChatContext,
        analysis: AnalysisDiscussionReader,
        queue: ChatQueue,
        artifact_files: ChatArtifactFiles,
        model: str,
    ):
        self.repository = repository
        self.datasets = datasets
        self.context = context
        self.analysis = analysis
        self.queue = queue
        self.artifact_files = artifact_files
        self.model = model

    def _owned(self, owner_id: UUID, identity: UUID, *, lock: bool = False) -> ConversationView:
        version_id = self.repository.conversation_version(identity)
        if version_id is None or self.datasets.find_owned_version(owner_id, version_id) is None:
            raise ChatNotFound("Conversation not found.")
        conversation = self.repository.conversation(identity, lock=lock)
        if conversation is None or conversation.version_id != version_id:
            raise ChatNotFound("Conversation not found.")
        return conversation

    def read(self, owner_id: UUID, conversation_id: UUID, *, lock: bool = False) -> ConversationScope:
        chat = self._owned(owner_id, conversation_id, lock=lock)
        return ConversationScope(
            chat.id,
            chat.version_id,
            self.repository.selected_revision(chat),
        )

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
        selected = self.repository.selected_revision(conversation)
        applied = self.repository.selections(conversation.id)
        return ConversationDetail(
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
        return self._detail(self._owned(owner_id, conversation_id))

    def _message(self, conversation_id: UUID, turn_id: UUID) -> Turn:
        turn = self.repository.turn(turn_id)
        if turn is None or turn.conversation_id != conversation_id:
            raise ChatNotFound("Message not found.")
        return turn

    def _require_artifact(self, conversation_id: UUID, artifact_id: UUID) -> None:
        if self.repository.artifact(conversation_id, artifact_id) is None:
            raise ChatNotFound("Artifact not found in this conversation.")

    def send(self, owner_id: UUID, conversation_id: UUID, body: SendTurn) -> TurnView:
        chat = self._owned(owner_id, conversation_id, lock=True)
        identity = uuid5(chat.id, f"turn:{body.submission_id}")
        digest = fingerprint(body.model_dump(mode="json"))
        latest = self.repository.latest_number(chat.id)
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
        if self.repository.has_active_turn(chat.id):
            raise ChatConflict("A reply is already in progress. Wait for it before sending another message.")
        for artifact_id in body.artifact_ids:
            self._require_artifact(chat.id, artifact_id)
        analyses = self.analysis.capture(chat.id)
        selected = self.repository.selected_revision(chat)
        inputs = {
            "mode": body.mode,
            "context_revision_id": str(selected) if selected else None,
            "analysis_ids": list(analyses),
            "analysis_bindings": analyses,
            "artifact_ids": [str(a) for a in body.artifact_ids],
            "model": self.model,
            "contract": prompts.VERSION,
            "interpret": prompts.INTERPRET,
            "discuss": prompts.DISCUSS,
            "explore": prompts.EXPLORE,
            "finish": prompts.FINISH,
        }
        history = self.repository.turns(chat.id)
        if sum(len(json.dumps(turn.reply)) + len(turn.text) for turn in history) + len(body.text) > 240_000:
            raise ChatConflict(
                "This conversation has reached its context limit. Start a new chat; no earlier messages were silently dropped."
            )
        self.repository.add_turn(
            TurnSubmission(
                identity, chat.id, latest + 1, body.submission_id, digest, body.text, inputs, uuid4()
            )
        )
        self.repository.set_delivery(identity, self.queue.enqueue(identity))
        self.repository.commit()
        return _turn_view(self._message(chat.id, identity), latest + 1)

    def retry(self, owner_id: UUID, conversation_id: UUID, turn_id: UUID) -> TurnView:
        chat = self._owned(owner_id, conversation_id, lock=True)
        turn = self._message(chat.id, turn_id)
        latest = self.repository.latest_number(chat.id)
        if turn.status != "failed":
            return _turn_view(turn, latest)
        if not turn.can_retry(latest):
            raise ChatConflict(
                "This turn cannot be retried after a later message or an exhausted budget. Send a new message."
            )
        self.repository.set_delivery(turn.id, self.queue.enqueue(turn.id), retry=True)
        self.repository.commit()
        return _turn_view(self._message(chat.id, turn.id), latest)

    def apply(self, owner_id: UUID, conversation_id: UUID, turn_id: UUID) -> ConversationDetail:
        chat = self._owned(owner_id, conversation_id, lock=True)
        turn = self._message(chat.id, turn_id)
        if self.repository.selection(turn_id) is not None:
            return self._detail(chat)
        if turn.status != "succeeded" or turn.inputs.get("mode") != "context" or not turn.reply:
            raise ChatConflict("This turn has no completed context proposal.")
        reply = Reply.model_validate(turn.reply)
        binding = turn.inputs.get("context_revision_id")
        if not binding or (not reply.context_edits and reply.analysis_brief is None):
            raise ChatConflict("This proposal is missing or its context changed. Discuss a fresh proposal.")
        bound = UUID(str(binding))
        if self.repository.selected_revision(chat) != bound:
            raise ChatConflict("This proposal is missing or its context changed. Discuss a fresh proposal.")
        if self.repository.has_active_turn(chat.id):
            raise ChatConflict("Wait for the active reply before applying context changes.")
        version = self.datasets.find_bound_version(chat.version_id)
        assert version is not None
        revision = self.context.stage_chat_application(
            version,
            ChatContextProposal(
                bound,
                turn.id,
                turn.text,
                reply.proposal_passage,
                reply.context_edits,
                selected_question(reply.analysis_brief) if reply.analysis_brief else None,
            ),
        )
        self.repository.add_selection(chat.id, turn.id, revision)
        self.repository.commit()
        return self._detail(chat)

    def download(
        self, owner_id: UUID, conversation_id: UUID, artifact_id: UUID, filename: str
    ) -> tuple[str, bytes]:
        chat = self._owned(owner_id, conversation_id)
        return filename, self.artifact_files.download(chat.id, artifact_id, filename)
