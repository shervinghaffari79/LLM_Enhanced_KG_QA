"""LangGraph StateGraph wiring the Dialog and Memory agents.

Flow:  dialog_agent -> memory_agent -> (END)

The Dialog Agent handles the user turn (read-only retrieval + counterfactual
detection), then the Memory Agent persists any preference updates. The
conditional edge supports multi-turn continuation but evaluation runs a single
pass per query (mode set to "end").
"""

from __future__ import annotations

from typing import Any, Literal, Optional, TypedDict

from langgraph.graph import END, StateGraph

from memory.cylinders import DualCylinderMemory
from memory.memory_interface import MemoryInterface
from .dialog_agent import make_dialog_agent
from .memory_agent import make_memory_agent


class AgentState(TypedDict, total=False):
    user_message: str
    memory_context: dict
    dialog_response: str
    dialog_reasoning: str
    memory_ops: list
    semantic_links: list
    pending_writes: list
    evaluation_dataset: str
    counterfactual_detected: bool
    disambiguation_query: Optional[str]
    abstained: bool
    store_size: dict
    memory_snapshot: dict
    mode: Literal["memory", "dialog", "end"]


def _route(state: AgentState) -> str:
    return "continue" if state.get("mode") == "dialog" else "end"


def build_graph(client: Any, memory: DualCylinderMemory | None = None):
    """Compile and return the agent graph plus the backing memory store."""
    memory = memory or DualCylinderMemory()
    interface = MemoryInterface(memory)
    # Canonicalization uses the same embedding scorer as retrieval so dedup /
    # conflict detection are semantically consistent with the read path.
    memory.canonicalizer.similarity_fn = interface.similarity

    dialog_node = make_dialog_agent(client, interface)
    memory_node = make_memory_agent(client, memory)

    graph = StateGraph(AgentState)
    graph.add_node("dialog_agent", dialog_node)
    graph.add_node("memory_agent", memory_node)

    graph.set_entry_point("dialog_agent")
    graph.add_edge("dialog_agent", "memory_agent")
    graph.add_conditional_edges(
        "memory_agent", _route, {"continue": "dialog_agent", "end": END}
    )

    return graph.compile(), memory, interface
