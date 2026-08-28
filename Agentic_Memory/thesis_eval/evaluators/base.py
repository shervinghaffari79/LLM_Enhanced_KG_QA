"""Shared evaluation helper.

Runs a single graph pass for one (dataset, query) pair and attaches the
relevant baseline scores from `scholarly_context.BASELINES`.
"""

from __future__ import annotations

from typing import Any

from context.scholarly_context import BASELINES


def run_graph_eval(
    compiled_graph: Any, dataset: str, query: str, memory: Any = None
) -> dict[str, Any]:
    """Invoke the compiled LangGraph graph and assemble a result record.

    If `memory` is supplied, it is reset before the pass so each evaluation
    query runs against an isolated store (context-contamination mitigation).
    """
    if memory is not None:
        memory.reset()

    initial_state = {
        "user_message": query,
        "evaluation_dataset": dataset,
        "memory_context": {},
        "dialog_response": "",
        "memory_ops": [],
        "pending_writes": [],
        "mode": "end",  # single pass per evaluation query
    }
    result = compiled_graph.invoke(initial_state)

    return {
        "dataset": dataset,
        "query": query,
        "baselines": BASELINES.get(dataset, {}),
        "response": result.get("dialog_response", ""),
        "dialog_reasoning": result.get("dialog_reasoning", ""),
        "counterfactual_detected": result.get("counterfactual_detected", False),
        "disambiguation_query": result.get("disambiguation_query"),
        "abstained": result.get("abstained", False),
        "store_size": result.get("store_size", {}),
        "memory_ops": result.get("memory_ops", []),
        "semantic_links": result.get("semantic_links", []),
    }
