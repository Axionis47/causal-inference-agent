"""Chat's interpretation, bounded exploration, and evidence-checked reply."""

import re
from typing import Any, TypedDict, cast
from uuid import UUID

from pydantic import BaseModel

from backend import numerical
from backend.chat import evidence, exploration, prompts
from backend.chat.contracts import Interpretation
from backend.chat.persistence import ChatTurnJournal, Turn
from backend.chat.runtime_ports import ChatArtifactFiles, ChatModel, ChatSandbox, InvalidChatOutput
from backend.context.contracts import selected_question
from backend.context.ports import ChatContext, ChatContextProposal
from backend.datasets.ports import DatasetReader
from backend.handoffs import AnalysisBinding, AnalysisDiscussionReader, AnalysisMaterial
from backend.responses import Reply


class State(TypedDict):
    turn_id: str


class ChatWorkflow:
    def __init__(
        self,
        journal: ChatTurnJournal,
        turn: Turn,
        analysis_reader: AnalysisDiscussionReader,
        datasets: DatasetReader,
        context_reader: ChatContext,
        model: ChatModel,
        sandbox: ChatSandbox,
        artifact_files: ChatArtifactFiles,
    ):
        self.journal = journal
        self.turn = turn
        self.datasets = datasets
        self.context_reader = context_reader
        self.model = model
        self.sandbox = sandbox
        self.artifact_files = artifact_files
        conversation = journal.conversation(turn.conversation_id)
        assert conversation is not None
        version = datasets.find_bound_version(conversation.version_id)
        assert version is not None
        self.version = version
        selected_revision = turn.inputs.get("context_revision_id", conversation.context_revision_id)
        self.context_revision_id = UUID(str(selected_revision)) if selected_revision else None
        self.receipts = dict(turn.receipts)
        self.context = (
            context_reader.read_revision_keys(version.id, self.context_revision_id, []).model_dump(
                mode="json"
            )
            if self.context_revision_id
            else {}
        )
        self.history = [
            {
                "turn": row.number,
                "user": row.text,
                "assistant": row.reply,
                "status": row.status,
                "error": row.error,
            }
            for row in journal.turns(conversation.id, before=turn.number)
        ]
        self.artifacts = journal.artifacts(conversation.id, before=turn.number)
        saved_bindings = turn.inputs.get("analysis_bindings")
        self.analyses = analysis_reader.views(
            conversation.id,
            [UUID(str(value)) for value in turn.inputs.get("analysis_ids", [])],
            cast(dict[str, AnalysisBinding], saved_bindings) if isinstance(saved_bindings, dict) else None,
        )

    def remember(self, key: str, value: Any, *, output_key: str | None = None) -> None:
        self.journal.record_receipt(self.turn.id, key, value, output_key=output_key)
        self.receipts[key] = value

    def ask(
        self,
        key: str,
        schema: type[BaseModel],
        prompt: str,
        payload: dict[str, object],
        images: list[bytes],
        *,
        choices: dict[str, list[str]] | None = None,
    ) -> BaseModel:
        receipt = "model:" + key
        if receipt in self.receipts:
            return schema.model_validate(self.receipts[receipt])
        invalid = self.receipts.get("invalid_model:" + key)
        if invalid:
            raise ValueError(str(invalid["error"]))
        self.journal.reserve_call(self.turn.id, key)
        try:
            value = self.model.ask(
                schema, prompt, payload, str(self.turn.inputs["model"]), images, choices=choices
            )
        except InvalidChatOutput as error:
            self.remember("invalid_model:" + key, {"raw": error.raw, "error": str(error)})
            raise
        self.remember(receipt, value.model_dump(mode="json"))
        return value

    def packet(
        self, *, analyses: list[AnalysisMaterial] | None = None, catalogue: bool = False
    ) -> dict[str, object]:
        return {
            "mode": self.turn.inputs.get("mode", "chat"),
            "current_message": self.turn.text,
            "history": self.history,
            "dataset": {
                "version_id": str(self.version.id),
                "sha256": self.version.sha256,
                "columns": list(self.version.columns),
                "rows": self.version.row_count,
            },
            "context": self.context,
            "artifacts": [{"id": str(a.id), **a.record} for a in self.artifacts],
            "selected_artifact_ids": self.turn.inputs["artifact_ids"],
            "analyses": [
                {
                    "id": str(a.id),
                    "question": a.question,
                    "status_at_submission": a.binding["status"],
                    **(
                        {"result_available": a.result is not None}
                        if catalogue
                        else {"snapshot": a.snapshot, "result": a.result}
                    ),
                }
                for a in (self.analyses if analyses is None else analyses)
            ],
        }

    def interpret(self, state: State) -> dict[str, object]:
        if self.turn.inputs["contract"] not in {
            "chat-exploration-2",
            "chat-exploration-3",
            "chat-exploration-4",
            "chat-exploration-5",
            "chat-exploration-7",
            "chat-exploration-8",
            "chat-exploration-9",
            "chat-exploration-10",
            "chat-exploration-11",
            prompts.VERSION,
        }:
            raise ValueError("This turn uses an older execution contract. Start a new message.")
        if self.receipts.get("analysis_files"):
            raise ValueError("This turn requires an unavailable analysis file. Start a new message.")
        value = Interpretation.model_validate(
            self.ask(
                "interpret",
                Interpretation,
                str(self.turn.inputs["interpret"]),
                self.packet(catalogue=True),
                [],
                choices={
                    "artifact_ids": [str(item.id) for item in self.artifacts],
                    "analysis_ids": [str(item.id) for item in self.analyses],
                },
            ).model_dump()
        )
        if value.exploration and (not value.passage.strip() or value.passage not in self.turn.text):
            raise ValueError(
                "The visualization request was not supported by an exact passage from this message."
            )
        if self.turn.inputs.get("mode") == "context" and value.exploration:
            raise ValueError("Context discussion does not execute code.")
        permitted = {a.id for a in self.artifacts}
        if not set(value.artifact_ids) <= permitted:
            raise ValueError("The model selected an artifact outside this conversation.")
        analysis_records = {record.id: record for record in self.analyses}
        if not set(value.analysis_ids) <= analysis_records.keys():
            raise ValueError("Select saved analyses from this turn's exact analysis catalogue.")
        return {}

    def visualize(self, state: State) -> dict[str, object]:
        interpreted = Interpretation.model_validate(self.receipts["model:interpret"])
        if not interpreted.exploration:
            return {}
        selected = {UUID(str(value)) for value in cast(list[str], self.turn.inputs["artifact_ids"])} | set(
            interpreted.artifact_ids
        )
        supplied: dict[str, bytes] = {}
        for aid in selected:
            supplied.update(self.artifact_files.exploration_inputs(self.turn.conversation_id, aid))
        if sum(map(len, supplied.values())) > 20 * 1024 * 1024:
            raise ValueError("Selected artifacts exceed the 20 MiB input budget. Select fewer artifacts.")
        exploration.explore(
            self.turn.id,
            interpreted.exploration,
            self.context,
            self.datasets.read_bound_csv(self.version.id, self.version.sha256),
            supplied,
            self.turn.inputs,
            self.receipts,
            self.ask,
            self.remember,
            self.sandbox,
            self.artifact_files,
        )
        return {}

    def respond(self, state: State) -> dict[str, object]:
        interpreted = Interpretation.model_validate(self.receipts["model:interpret"])
        selected = set(interpreted.analysis_ids)
        # Explicit user references are selections too; never reinterpret an identity.
        selected.update(item.id for item in self.analyses if str(item.id) in self.turn.text)
        analyses = (
            [item for item in self.analyses if item.id in selected]
            if self.turn.inputs["contract"] in {"chat-exploration-9", "chat-exploration-11", prompts.VERSION}
            else self.analyses
        )
        numeric = evidence.sources(
            self.context,
            [{"id": str(a.id), **a.record} for a in self.artifacts],
            self.receipts.get("exploration"),
            self.history,
            self.turn.text,
            self.version.row_count,
        )
        for analysis in analyses:
            numeric[f"analysis.{analysis.id}.question"] = {
                "basis": "prespecified_user_request",
                "value": analysis.question,
            }
            if result := analysis.result:
                facts = result.get("facts", {})
                if isinstance(facts, dict):
                    numeric.update(
                        {
                            f"analysis.{analysis.id}.{key}": {"basis": "computed", "value": value}
                            for key, value in facts.items()
                        }
                    )
        analysis_references = {
            *[f"analysis.{record.id}" for record in analyses],
            *[key for key in numeric if key.startswith("analysis.")],
        }
        # The model selects short packet-local keys. Persist exact canonical references,
        # without asking it to repeatedly transcribe UUIDs and code positions.
        numeric_aliases, numeric_options = evidence.numeric_options(numeric)
        analysis_aliases = {
            f"a{index}": key
            for index, key in enumerate(
                sorted({f"analysis.{record.id}" for record in analyses}),
                1,
            )
        }
        packet = {
            **self.packet(analyses=analyses),
            "exploration_result": self.receipts.get("exploration"),
            "numeric_evidence": numeric_options,
            "analysis_references": analysis_aliases,
        }
        for attempt in range(2):
            key = "reply" if attempt == 0 else "reply-correction"
            reply: Reply | None = None
            try:
                reply = Reply.model_validate(
                    self.ask(
                        key, Reply, str(self.turn.inputs["discuss"]), packet, []
                    ).model_dump()
                )
                reply = numerical.render_handles(reply)
                for entry in reply.numbers:
                    if entry.source in numeric_options:
                        numerical.validate(
                            Reply(text=str(entry.value), numbers=[entry]),
                            {entry.source: numeric_options[entry.source]},
                        )
                inline_refs = set(re.findall(r"<(a\d+)>", reply.text))
                if not inline_refs <= analysis_aliases.keys() & set(reply.analysis_references):
                    raise ValueError("Inline analysis handles must select offered analysis references.")
                reply.text = re.sub(r"<(a\d+)>", "saved analysis", reply.text)
                reply.numbers = [
                    entry.model_copy(update={"source": numeric_aliases.get(entry.source, entry.source)})
                    for entry in reply.numbers
                ]
                reply.analysis_references = [
                    analysis_aliases.get(key, key) for key in reply.analysis_references
                ]
                # Namespaces are authoritative: route exact model-selected analysis keys
                # without treating them as context edits or inventing a source address.
                errors = []
                selected_analysis_refs = set(reply.analysis_references) | {
                    key for key in reply.context_keys if key.startswith("analysis.")
                }
                if not selected_analysis_refs <= analysis_references:
                    errors.append(
                        "Analysis references must select the exact turn-bound analysis catalogue. "
                        f"Unknown references: {sorted(selected_analysis_refs - analysis_references)}"
                    )
                reply.analysis_references = sorted(selected_analysis_refs)
                reply.context_keys = [key for key in reply.context_keys if not key.startswith("analysis.")]
                reply = numerical.bind_literals(
                    reply,
                    {
                        key: str(value["value"])
                        for key, value in numeric.items()
                        if value["basis"] == "prespecified_user_request"
                    },
                )
                try:
                    numerical.validate(reply, numeric)
                except ValueError as error:
                    errors.append(str(error))
                try:
                    self.validate_proposal(reply)
                except ValueError as error:
                    errors.append(str(error))
                try:
                    if reply.context_keys:
                        if not self.context_revision_id:
                            raise ValueError("The reply cited context without a selected revision.")
                        self.context_reader.read_revision_keys(
                            self.version.id, self.context_revision_id, reply.context_keys
                        )
                except ValueError as error:
                    errors.append(str(error))
                if errors:
                    raise ValueError("; ".join(errors))
                break
            except ValueError as error:
                if attempt:
                    raise ValueError(
                        "The reply failed evidence verification after one correction. "
                        f"Send a new message. Details: {error}"
                    ) from error
                packet = {
                    **packet,
                    "rejected_reply": reply.model_dump()
                    if reply
                    else self.receipts.get("invalid_model:" + key),
                    "validation_error": str(error),
                }
        assert reply is not None
        result = self.receipts.get("exploration")
        publication = None
        if result and result["exploration"]["status"] == "completed":
            publication = {key: value for key, value in result.items() if key != "files"}
            publication.update(
                {
                    "dataset_version_id": str(self.version.id),
                    "context_revision_id": str(self.context_revision_id)
                    if self.context_revision_id
                    else None,
                    "source_sha256": self.version.sha256,
                    "parent_artifact_ids": sorted(
                        set(cast(list[str], self.turn.inputs["artifact_ids"]))
                        | {str(identity) for identity in interpreted.artifact_ids}
                    ),
                }
            )
        self.journal.publish(self.turn.id, reply.model_dump(mode="json"), publication)
        return {}

    def validate_proposal(self, reply: Reply) -> None:
        if not reply.context_edits and reply.analysis_brief is None:
            if reply.proposal_passage:
                raise ValueError("A proposal passage must accompany actual proposed edits.")
            return
        if self.turn.inputs.get("mode") != "context" or not self.context_revision_id:
            raise ValueError("Context changes require Update context mode and a selected revision.")
        if any(edit.key == "analysis_brief" for edit in reply.context_edits):
            raise ValueError("Use analysis_brief for the question and its references. Remove its duplicate from context_edits.")
        if reply.analysis_brief and not reply.context_edits:
            question = reply.analysis_brief.question
            if question.strip() and question in self.turn.text:
                reply.proposal_passage = question
        if not reply.proposal_passage.strip() or reply.proposal_passage not in self.turn.text:
            raise ValueError(
                "Proposed context changes need an exact supporting passage from the current message."
            )
        self.context_reader.validate_proposal(
            self.version,
            ChatContextProposal(
                self.context_revision_id,
                self.turn.id,
                self.turn.text,
                reply.proposal_passage,
                reply.context_edits,
                selected_question(reply.analysis_brief) if reply.analysis_brief else None,
            ),
        )
