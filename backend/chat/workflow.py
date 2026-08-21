"""Chat's interpretation, bounded exploration, and evidence-checked reply."""

import re
from typing import Any, TypedDict
from uuid import UUID

from pydantic import BaseModel

from backend import numerical
from backend.chat import evidence, exploration, prompts
from backend.chat.contracts import Interpretation
from backend.chat.persistence import ChatTurnJournal, Turn
from backend.chat.runtime_ports import ChatArtifactFiles, ChatModel, ChatSandbox, InvalidChatOutput
from backend.context.ports import ChatContext
from backend.datasets.ports import DatasetReader
from backend.handoffs import AnalysisDiscussionReader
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
        if turn.inputs.get("contract") != prompts.VERSION:
            raise ValueError("This turn uses an older execution contract. Start a new message.")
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
        if turn.inputs.get("question") and self.context:
            self.context["content"].pop("analysis_brief", None)
        self.history = journal.history(conversation.id, before=turn.number)
        artifact_ids = [UUID(value) for value in turn.inputs["artifact_ids"]]
        selected = journal.artifacts(conversation.id, before=turn.number, identities=artifact_ids)
        by_id = {item.id: item for item in selected}
        if by_id.keys() != set(artifact_ids):
            raise ValueError("A selected artifact is unavailable. Attach a saved artifact from this conversation.")
        self.artifacts = {f"artifact_{i}": by_id[identity] for i, identity in enumerate(artifact_ids, 1)}
        self.analysis_reader = analysis_reader
        self.analysis_ids = [UUID(value) for value in turn.inputs["analysis_ids"]]
        self.bindings = turn.inputs["analysis_bindings"]
        materials = analysis_reader.views(conversation.id, self.analysis_ids, self.bindings)
        if [item.id for item in materials] != self.analysis_ids:
            raise ValueError("A selected result changed or is unavailable. Attach a published result and send again.")
        self.analyses = {f"a{i}": item for i, item in enumerate(materials, 1)}

    def remember(self, key: str, value: Any, *, output_key: str | None = None) -> None:
        self.journal.record_receipt(self.turn.id, key, value, output_key=output_key)
        self.receipts[key] = value

    def ask[T: BaseModel](
        self,
        key: str,
        schema: type[T],
        prompt: str,
        payload: dict[str, object],
        images: list[bytes],
    ) -> T:
        receipt = "model:" + key
        if receipt in self.receipts:
            return schema.model_validate(self.receipts[receipt])
        invalid = self.receipts.get("invalid_model:" + key)
        if invalid:
            raise ValueError(str(invalid["error"]))
        self.journal.reserve_call(self.turn.id, key)
        try:
            value = self.model.ask(schema, prompt, payload, str(self.turn.inputs["model"]), images)
        except InvalidChatOutput as error:
            self.remember("invalid_model:" + key, {"raw": error.raw, "error": str(error)})
            raise
        self.remember(receipt, value.model_dump(mode="json"))
        return value

    def packet(self) -> dict[str, object]:
        return {
            "mode": self.turn.inputs.get("mode", "chat"),
            "current_message": self.turn.text,
            "applied_question": self.turn.inputs.get("question"),
            "history": self.history,
            "dataset": {"columns": list(self.version.columns), "rows": self.version.row_count},
            "context": self.context,
            "artifacts": [
                {"reference": alias, "exploration": item.record["exploration"],
                 "facts": item.record["facts"], "filenames": list(item.filenames)}
                for alias, item in self.artifacts.items()
            ],
            "analyses": [
                {"reference": alias, "question": item.question, "snapshot": item.snapshot, "result": item.result}
                for alias, item in self.analyses.items()
            ],
        }

    def interpret(self, state: State) -> dict[str, object]:
        value = self.ask("interpret", Interpretation, str(self.turn.inputs["interpret"]), self.packet(), [])
        if value.exploration and (not value.passage.strip() or value.passage not in self.turn.text):
            raise ValueError(
                "The visualization request was not supported by an exact passage from this message."
            )
        if self.turn.inputs.get("mode") == "context" and value.exploration:
            raise ValueError("Context discussion does not execute code.")
        return {}

    def visualize(self, state: State) -> dict[str, object]:
        interpreted = Interpretation.model_validate(self.receipts["model:interpret"])
        if not interpreted.exploration:
            return {}
        supplied: dict[str, bytes] = {}
        for alias, artifact in self.artifacts.items():
            inputs = self.artifact_files.exploration_inputs(self.turn.conversation_id, artifact.id)
            supplied.update({f"{alias}/{name}": raw for name, raw in inputs.items()})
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
        numeric = evidence.sources(
            self.context, self.artifacts, self.analyses, self.receipts.get("exploration"),
            self.history, self.turn.text, self.version.row_count,
        )
        numeric_aliases, numeric_options = evidence.numeric_options(numeric)
        packet = {
            **self.packet(),
            "exploration_result": self.receipts.get("exploration"),
            "numeric_evidence": numeric_options,
            "analysis_references": list(self.analyses),
        }
        for attempt in range(2):
            key = "reply" if attempt == 0 else "reply-correction"
            reply: Reply | None = None
            try:
                reply = self.ask(key, Reply, str(self.turn.inputs["discuss"]), packet, [])
                reply = numerical.render_handles(reply)
                for entry in reply.numbers:
                    if entry.source in numeric_options:
                        numerical.validate(
                            Reply(text=str(entry.value), numbers=[entry]),
                            {entry.source: numeric_options[entry.source]},
                        )
                inline_refs = set(re.findall(r"<(a\d+)>", reply.text))
                if not inline_refs <= set(reply.analysis_references) or not set(reply.analysis_references) <= self.analyses.keys():
                    raise ValueError("Cite only attached results by their supplied analysis references.")
                reply.text = re.sub(r"<(a\d+)>", "saved analysis", reply.text)
                reply.numbers = [
                    entry.model_copy(update={"source": numeric_aliases.get(entry.source, entry.source)})
                    for entry in reply.numbers
                ]
                errors = []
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
        # Keep aliases local to all model calls, including corrections. Only the saved reply uses durable IDs.
        references = {alias: f"analysis.{item.id}" for alias, item in self.analyses.items()}
        cited = set(reply.analysis_references)
        sources = {**references, **{alias: f"artifact.{item.id}" for alias, item in self.artifacts.items()}}
        for number in reply.numbers:
            alias, _, name = number.source.partition(".")
            if alias in references:
                cited.add(alias)
            if alias in sources:
                number.source = f"{sources[alias]}.{name}"
        reply.analysis_references = [references[alias] for alias in sorted(cited)]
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
                    "parent_artifact_ids": self.turn.inputs["artifact_ids"],
                }
            )
        if self.analysis_ids and self.analysis_reader.capture(
            self.turn.conversation_id, self.analysis_ids, lock=True
        ) != self.bindings:
            raise ValueError("A selected result changed or was revoked. Send a new message with an available result.")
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
        self.context_reader.validate_proposal(self.version, self.turn.proposal(self.context_revision_id, reply))
