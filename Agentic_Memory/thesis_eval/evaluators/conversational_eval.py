"""Conversational memory evaluation: LoCoMo, EngramaBench, LongMemEval-V2."""

from __future__ import annotations

from typing import Any

from .base import run_graph_eval


def run_conversational_evaluation(
    compiled_graph: Any, benchmark: str, query: str, memory: Any = None
) -> dict[str, Any]:
    record = run_graph_eval(compiled_graph, benchmark, query, memory)
    record["category"] = "conversational_memory"
    return record
