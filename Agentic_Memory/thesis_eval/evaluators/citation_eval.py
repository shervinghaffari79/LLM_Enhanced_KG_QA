"""Local citation evaluation: ACL-200, ACL-600, Refseer.

Parameterized by character-level context window (100/200/600/2048).
"""

from __future__ import annotations

from typing import Any

from .base import run_graph_eval

# Default context window per dataset (character-level boundaries).
_DEFAULT_WINDOW = {"acl-200": 200, "acl-600": 600, "refseer": 2048}


def run_citation_evaluation(
    compiled_graph: Any,
    dataset: str,
    query: str,
    context_window: int | None = None,
    memory: Any = None,
) -> dict[str, Any]:
    window = context_window or _DEFAULT_WINDOW.get(dataset, 600)
    record = run_graph_eval(compiled_graph, dataset, query, memory)
    record["category"] = "local_citation"
    record["context_window_chars"] = window
    return record
