"""Shared blackboard for the hub-and-spoke graph."""

from __future__ import annotations

from typing import Any, Optional, TypedDict


class HybridState(TypedDict, total=False):
    # --- persona / intake -----------------------------------------------------
    persona: str                     # simulated-user persona (drives user_sim)
    seed_message: str                # optional opening user message

    # --- profile-building conversation ----------------------------------------
    conversation: list[dict]         # [{role, content}] dialog history
    last_question: str
    needs_clarification: bool
    clarifying_question: Optional[str]
    contradiction: bool
    contradicted_entry_ids: list[int]
    profile_turns_done: int
    profile_complete: bool
    memory_context: str              # current profile snapshot (active entries)

    # --- KG fan-out ------------------------------------------------------------
    pending_queries: list[str]       # queries still to run through HDQA
    current_query: str               # query HDQA is processing this hop
    kg_results: list[dict]           # accumulated per-query HDQA results

    # --- research fallback -----------------------------------------------------
    research_evidence: list[dict]    # serialized Evidence

    # --- revisor ----------------------------------------------------------------
    revisor: dict                    # scores + refine_target + comment
    revisor_pass: bool               # derived by the hub
    refined_query: Optional[str]

    # --- KG write-back (ingestion of valid web results) ------------------------
    kg_ingested: bool
    ingestion_report: dict

    # --- output & memory report -----------------------------------------------
    final_response: str
    memory_report: dict

    # --- orchestrator bookkeeping ----------------------------------------------
    stage: str
    n_research: int
    n_refine: int
    route_trace: list[str]
    _extras: dict[str, Any]
