"""Memory Agent — sole owner of the Dual-Cylinder store, and proactive monitor.

Its actions are exposed as LangChain TOOLS (hybrid/memory_tools.py) and invoked
by the LLM via tool-calling — not applied by hand. One spoke, fired after every
profile turn:
  memory_monitor — binds the memory tools and runs a bounded tool-calling loop so
                   the model can write() new facts (canonical_write handles dedup +
                   contradiction supersession = selective forgetting), retire_entry()
                   on entries the current turn makes stale (recency + contradiction),
                   generate_links() to refresh cross-cylinder links, and
                   retrieve_memory()/follow_links() to inspect chained entities.

Writes remain the only path with store mutation authority.
"""

from __future__ import annotations

import json
import os

from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage

from hybrid.config import MAX_MEMORY_TOOL_STEPS, MEM_PERSIST_PATH, STALE_TURNS
from hybrid.llm import get_llm
from hybrid.memory_tools import make_memory_tools
from hybrid.state import HybridState

# Imported via the hybrid._paths shim (Agentic_Memory/thesis_eval on sys.path).
from memory.cylinders import LAYERS, DualCylinderMemory
from memory.memory_interface import MemoryInterface

_MONITOR_SYSTEM = (
    "You are the Memory Agent of a scholarly recommendation system with a "
    "Dual-Cylinder preference store. Using ONLY the provided tools, keep the store "
    "correct and well-connected after the user's latest message:\n"
    "1. write_memory for each new preference (preference cylinder) or dislike "
    "(dispreference). Layers: abstract=broad research area, intermediate=method "
    "family/subfield, concrete=specific paper/author/venue. Put a specific named "
    "paper/author at 'concrete'.\n"
    "2. link_entries for any two entries you PERCEIVE as related — regardless of "
    "wording/embedding similarity, and across ANY cylinder or layer (e.g. a broad "
    "interest and a specific method under it, or a preference and the dislike that "
    "constrains it). Consult list_profile for entry ids. Rich links let retrieval "
    "return a contextually-relevant subgraph.\n"
    "(Contradictions are already detected by the Dialog Agent and retired for you.)\n"
    "Stop when done. Emit no prose, only tool calls."
)


def make_memory_nodes(memory: DualCylinderMemory | None = None, persist_path: str = MEM_PERSIST_PATH):
    memory = memory or DualCylinderMemory()
    interface = MemoryInterface(memory)
    memory.canonicalizer.similarity_fn = interface.similarity

    # Parallel staleness tracker (keeps the base store untouched): entry_id -> turn.
    entry_turn: dict[int, int] = {}
    turn_counter = {"t": 0}

    # Cross-session long-range profile: restore a prior session's canonical
    # preferences so early-established, long-lived facts persist and can still be
    # retrieved for later queries. Restored entries start at turn 0; the
    # conservative staleness rule only retires them on an explicit contradiction.
    if persist_path and os.path.exists(persist_path):
        try:
            with open(persist_path) as f:
                for row in json.load(f):
                    r = memory.canonical_write(row["cylinder_type"], row["layer"], row["content"])
                    if r.get("entry_id") is not None:
                        entry_turn[r["entry_id"]] = 0
            print(f"[HybridMemory] Restored profile ← {persist_path}")
        except Exception as e:
            print(f"[HybridMemory] Profile restore failed: {e}")

    def _save_profile() -> None:
        if not persist_path:
            return
        rows = [
            {"cylinder_type": e.cylinder_type, "layer": e.layer, "content": e.content}
            for cyl in (memory.preference, memory.dispreference)
            for layer in LAYERS
            for e in cyl.read(layer)
        ]
        os.makedirs(os.path.dirname(persist_path) or ".", exist_ok=True)
        with open(persist_path, "w") as f:
            json.dump(rows, f, indent=2)

    def _active_entries():
        out = []
        for cyl in (memory.preference, memory.dispreference):
            for layer in LAYERS:
                for e in cyl.read(layer):  # active only
                    out.append(e)
        return out

    def _snapshot() -> str:
        # Subgraph-aware: show each entry with its perceived links so the Dialog
        # Agent sees the connected context, not a flat list.
        lines = []
        for e in _active_entries():
            links = f"  ~links:{list(e.links)}" if e.links else ""
            lines.append(f"[{e.entry_id}] ({e.cylinder_type}/{e.layer}) {e.content}{links}")
        return "\n".join(lines) if lines else "(empty profile)"

    def _snapshot_struct() -> str:
        return json.dumps([
            {"entry_id": e.entry_id, "cylinder_type": e.cylinder_type,
             "layer": e.layer, "content": e.content, "links": list(e.links)}
            for e in _active_entries()
        ])

    def _deactivate(entry_id: int) -> bool:
        for cyl in (memory.preference, memory.dispreference):
            for layer in LAYERS:
                for e in cyl.layers[layer]:
                    if e.entry_id == entry_id and e.active:
                        e.active = False
                        return True
        return False

    # Staleness tracker shared with the tools (entry_turn map + turn counter +
    # deactivate + snapshot). The tools close over this dict.
    tracker = {
        "entry_turn": entry_turn,
        "t": 0,
        "deactivate": _deactivate,
        "snapshot_struct": _snapshot_struct,
    }
    tools = make_memory_tools(memory, interface, tracker)
    tool_map = {t.name: t for t in tools}
    llm_with_tools = get_llm("low").bind_tools(tools)

    def memory_monitor_node(state: HybridState) -> HybridState:
        turn_counter["t"] += 1
        now = turn_counter["t"]
        tracker["t"] = now

        last_user = next(
            (m["content"] for m in reversed(state.get("conversation", [])) if m["role"] == "user"),
            "",
        )

        # 0. Execute the Dialog Agent's semantic contradiction verdict (no keywords):
        #    retire the entries it flagged. Detection = Dialog Agent; action = here.
        retired = []
        if state.get("contradiction"):
            for eid in state.get("contradicted_entry_ids", []):
                if _deactivate(eid):
                    retired.append(eid)

        messages = [
            SystemMessage(_MONITOR_SYSTEM),
            HumanMessage(
                f"LATEST USER MESSAGE:\n{last_user}\n\n"
                f"CURRENT PROFILE (with existing links):\n{_snapshot()}"
            ),
        ]

        tool_log = []
        for _ in range(MAX_MEMORY_TOOL_STEPS):
            ai = llm_with_tools.invoke(messages)
            messages.append(ai)
            calls = getattr(ai, "tool_calls", None) or []
            if not calls:
                break
            for tc in calls:
                out = tool_map[tc["name"]].invoke(tc["args"])
                tool_log.append({"tool": tc["name"], "args": tc["args"], "result": out})
                messages.append(ToolMessage(content=str(out), tool_call_id=tc["id"]))

        n_links = sum(len(e.links) for e in _active_entries()) // 2
        _save_profile()  # long-range: persist for upcoming sessions
        return {
            **state,
            "memory_context": _snapshot(),
            "memory_report": {
                "retired_contradicted": retired,
                "tool_calls": tool_log,
                "perceived_links": n_links,
                "store_size": memory.store_size(),
            },
            "stage": "MONITORED",
        }

    return memory_monitor_node, memory, interface
