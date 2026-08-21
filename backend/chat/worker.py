"""Deliver a claimed Chat turn using its existing checkpoint and trace identity."""

import logging
from dataclasses import dataclass
from uuid import UUID

from langgraph.checkpoint.postgres import PostgresSaver
from langsmith import trace, tracing_context

from backend.chat.graph import build
from backend.chat.persistence import ChatTurnJournal
from backend.chat.runtime_ports import ChatArtifactFiles, ChatModel, ChatSandbox, InvalidChatOutput
from backend.chat.workflow import ChatWorkflow
from backend.context.ports import ChatContext
from backend.datasets.ports import DatasetReader
from backend.handoffs import AnalysisDiscussionReader

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ChatTurnProcessor:
    journal: ChatTurnJournal
    datasets: DatasetReader
    context: ChatContext
    discussion: AnalysisDiscussionReader
    model: ChatModel
    sandbox: ChatSandbox
    artifact_files: ChatArtifactFiles
    checkpoint_dsn: str
    trace_project: str

    def run(self, identity: UUID) -> None:
        with self.journal.claim(identity) as turn:
            if turn is None:
                return
            try:
                with (
                    tracing_context(project_name=self.trace_project),
                    trace(
                        "chat-turn",
                        run_id=turn.trace_id,
                        inputs={"turn_id": str(turn.id), "message": turn.text},
                        metadata={"conversation_id": str(turn.conversation_id)},
                    ) as span,
                ):
                    with PostgresSaver.from_conn_string(self.checkpoint_dsn) as saver:
                        workflow = ChatWorkflow(
                            self.journal, turn, self.discussion, self.datasets,
                            self.context, self.model, self.sandbox, self.artifact_files,
                        )
                        graph = build(workflow, saver)
                        config = {"configurable": {"thread_id": f"chat:{identity}"}}
                        previous = graph.get_state(config)
                        graph.invoke(None if previous.next else {"turn_id": str(identity)}, config)
                    completed = self.journal.turn(identity)
                    assert completed is not None
                    span.end(outputs={"reply": completed.reply, "calls": completed.calls})
            except Exception as error:
                message = (
                    str(error)[:3500]
                    if isinstance(error, (ValueError, RuntimeError))
                    else f"The reply failed ({type(error).__name__}). Your message and earlier work are saved. Retry this turn."
                )
                self.journal.fail(
                    identity,
                    message,
                    rejected=isinstance(error, ValueError) and not isinstance(error, InvalidChatOutput),
                )
                logger.exception("Chat turn %s failed", identity)
