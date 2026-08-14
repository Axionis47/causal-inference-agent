"""LangGraph checkpoint topology for Chat delivery."""

from typing import Any

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph

from backend.chat.workflow import ChatWorkflow, State


def build(workflow: ChatWorkflow, saver: BaseCheckpointSaver[Any]) -> Any:
    graph = StateGraph(State)
    graph.add_node("interpret", workflow.interpret)
    graph.add_node("visualize", workflow.visualize)
    graph.add_node("respond", workflow.respond)
    graph.add_edge(START, "interpret")
    graph.add_edge("interpret", "visualize")
    graph.add_edge("visualize", "respond")
    graph.add_edge("respond", END)
    return graph.compile(checkpointer=saver)
