"""Static scholarly dataset evaluation: CiteULike-a, DBLP, PubMed, S2ORC."""

from __future__ import annotations

from typing import Any

from .base import run_graph_eval


def run_static_evaluation(
    compiled_graph: Any, dataset: str, query: str, memory: Any = None
) -> dict[str, Any]:
    record = run_graph_eval(compiled_graph, dataset, query, memory)
    record["category"] = "static_scholarly"
    return record
