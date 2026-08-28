"""Memory Agent actions exposed as LangChain tools.

The Memory Agent no longer parses structured ops and applies them itself; instead
it BINDS these tools to the LLM and the model invokes them. Each tool closes over
the live Dual-Cylinder store, so:

  write_memory   -> canonical_write (dedup + contradiction supersession = selective forgetting)
  retrieve_memory-> semantic read (long-range retrieval)
  follow_links   -> chained retrieval across same-layer cross-cylinder links
  retire_entry   -> explicit selective forgetting of an outdated/contradicted entry
  generate_links -> refresh cross-cylinder semantic links
  list_profile   -> inspect current active entries (ids + links)
"""

from __future__ import annotations

import json
from typing import Literal

from langchain_core.tools import tool

from memory.cylinders import LAYERS


def make_memory_tools(memory, interface, tracker: dict):
    """Build the tool list closed over the store, retrieval interface, and the
    staleness `tracker` (entry_turn map, turn counter `t`, deactivate + snapshot fns)."""

    def _find(entry_id: int):
        for cyl in (memory.preference, memory.dispreference):
            for layer in LAYERS:
                for e in cyl.layers[layer]:
                    if e.entry_id == entry_id:
                        return e
        return None

    @tool
    def write_memory(
        cylinder_type: Literal["preference", "dispreference"],
        layer: Literal["abstract", "intermediate", "concrete"],
        content: str,
    ) -> str:
        """Store a user PREFERENCE or DISLIKE (dispreference) at an abstraction layer
        (abstract=broad area, intermediate=method family, concrete=specific paper/author).
        Deduplicates identical facts. Contradiction handling is done upstream by the
        Dialog Agent (not keyword cues), so this does NOT auto-forget on write."""
        r = memory.canonical_write(cylinder_type, layer, content, detect_conflict=False)
        eid = r.get("entry_id")
        if eid is not None:
            tracker["entry_turn"][eid] = tracker["t"]
        return json.dumps(r)

    @tool
    def retrieve_memory(query: str, top_k: int = 8) -> str:
        """Retrieve a contextually-relevant SUBGRAPH: seed by semantic search, then
        expand 1 hop along perceived links (any cylinder/layer). Returns seed entries
        AND their linked neighbours, each tagged role=seed|linked."""
        seeds = interface.retrieve(query, top_k=top_k)
        out, seen = [], set()
        for h in seeds:
            eid = h.get("entry_id")
            if eid in seen:
                continue
            seen.add(eid)
            out.append({"entry_id": eid, "cylinder_type": h.get("cylinder_type"),
                        "layer": h.get("layer"), "content": h.get("content"),
                        "links": h.get("links"), "similarity": h.get("similarity"), "role": "seed"})
            for lid in (h.get("links") or []):  # 1-hop expansion = the subgraph
                le = _find(lid)
                if le and le.active and lid not in seen:
                    seen.add(lid)
                    out.append({"entry_id": lid, "cylinder_type": le.cylinder_type,
                                "layer": le.layer, "content": le.content,
                                "links": list(le.links), "role": "linked"})
        return json.dumps(out)

    @tool
    def follow_links(entry_id: int) -> str:
        """Return the entries cross-linked to the given entry_id (chained retrieval:
        follow same-layer cross-cylinder semantic links to related entities)."""
        e = _find(entry_id)
        if not e:
            return json.dumps([])
        out = []
        for lid in e.links:
            le = _find(lid)
            if le and le.active:
                out.append({"entry_id": le.entry_id, "cylinder_type": le.cylinder_type,
                            "layer": le.layer, "content": le.content})
        return json.dumps(out)

    @tool
    def retire_entry(entry_id: int, reason: str) -> str:
        """Forget/retire an active entry that is outdated or contradicted by the current
        profile (explicit selective forgetting)."""
        ok = tracker["deactivate"](entry_id)
        return f"retired {entry_id} ({reason})" if ok else f"no active entry {entry_id}"

    @tool
    def link_entries(source_id: int, target_id: int, relation: str) -> str:
        """Create a bidirectional link between two entries you PERCEIVE as related —
        regardless of embedding similarity, and across ANY cylinder or layer
        (within one cylinder or between them). Use for entries that inform each
        other (e.g. a broad interest and a specific paper under it, or a preference
        and the dislike that constrains it). `relation` is a short label."""
        a, b = _find(source_id), _find(target_id)
        if not a or not b or source_id == target_id:
            return f"cannot link {source_id}<->{target_id}"
        if target_id not in a.links:
            a.links.append(target_id)
            a.metadata.setdefault("link_relations", {})[str(target_id)] = relation
        if source_id not in b.links:
            b.links.append(source_id)
            b.metadata.setdefault("link_relations", {})[str(source_id)] = relation
        return f"linked {source_id}<->{target_id} ({relation})"

    @tool
    def list_profile() -> str:
        """List all active profile entries with entry_id, cylinder_type, layer, content, links."""
        return tracker["snapshot_struct"]()

    return [write_memory, retrieve_memory, follow_links, retire_entry, link_entries, list_profile]
