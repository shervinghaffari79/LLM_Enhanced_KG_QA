"""Memory Agent node (read/write).

Panel-2 responsibilities: full memory manipulation — Read, Write, Merge, Update,
Add, and Generate Links over the dual-cylinder store. It consumes the
`pending_writes` queued by the Dialog Agent and asks the LLM to extract any
additional structured memory operations from the latest turn, then executes
them against the cylinders.
"""

from __future__ import annotations

import json
from typing import Any

from memory.cylinders import LAYERS
from .llm import call_responses

_VALID_OPS = {"write", "add", "merge", "update"}
_VALID_CYLINDERS = {"preference", "dispreference"}

_EXTRACTION_INSTRUCTION = """\
You are the Memory Agent. From the user message below, extract structured memory
operations for a Dual-Cylinder Preference Memory store.

Return ONLY a JSON array (possibly empty). Each element:
  {"cylinder_type": "preference"|"dispreference",
   "layer": "abstract"|"intermediate"|"concrete",
   "op": "write"|"merge",
   "content": "<short factual preference observation>"}

Rules:
- Positive preferences -> preference cylinder. Negatives / counterfactuals -> dispreference.
- Abstract = genres/high-level concepts; Intermediate = sub-genres/styles; Concrete = specific items/people.
- Do not include commentary. JSON array only.
"""


def make_memory_agent(client: Any, memory: Any):
    """Build the memory_agent node closure with injected dependencies."""

    def memory_agent_node(state: dict[str, Any]) -> dict[str, Any]:
        ops_log: list[dict[str, Any]] = list(state.get("memory_ops", []))

        # 1. Execute writes queued by the Dialog Agent (e.g. counterfactuals).
        for req in state.get("pending_writes", []):
            applied = _apply_op(memory, req)
            if applied:
                ops_log.append(applied)

        # 2. Ask the LLM to extract further structured operations.
        prompt = f"{_EXTRACTION_INSTRUCTION}\nUser message: {state['user_message']}"
        result = call_responses(client, prompt, verbosity="low")
        for req in _parse_ops(result["text"]):
            applied = _apply_op(memory, req)
            if applied:
                ops_log.append(applied)

        # 3. Refresh cross-cylinder semantic links (same-layer constrained).
        links = memory.generate_semantic_links()

        return {
            **state,
            "memory_ops": ops_log,
            "semantic_links": links,
            "store_size": memory.store_size(),  # raw -> canonical compression
            "pending_writes": [],  # consumed
            "memory_snapshot": memory.as_dict(),
        }

    return memory_agent_node


def _parse_ops(text: str) -> list[dict[str, Any]]:
    """Best-effort parse of a JSON array of ops from model output."""
    text = text.strip()
    start, end = text.find("["), text.rfind("]")
    if start == -1 or end == -1 or end < start:
        return []
    try:
        data = json.loads(text[start : end + 1])
    except json.JSONDecodeError:
        return []
    return data if isinstance(data, list) else []


def _apply_op(memory: Any, req: dict[str, Any]) -> dict[str, Any] | None:
    """Validate a request and route it through write-time canonicalization.

    All write/add/merge ops funnel into `canonical_write`, which deduplicates
    (consolidation) and resolves contradictions (selective forgetting). The
    returned record reports which canonical action was taken.
    """
    op = (req.get("op") or "write").lower()
    cyl_type = (req.get("cylinder_type") or "").lower()
    layer = (req.get("layer") or "").lower()
    content = req.get("content")

    if op not in _VALID_OPS or cyl_type not in _VALID_CYLINDERS or layer not in LAYERS:
        return None
    if not content:
        return None

    result = memory.canonical_write(cyl_type, layer, content)
    if result.get("action") == "rejected":
        return None

    return {
        "requested_op": op,
        "cylinder_type": cyl_type,
        "layer": layer,
        "raw_content": content,
        **result,  # action, entry_id, content, support/superseded
    }
