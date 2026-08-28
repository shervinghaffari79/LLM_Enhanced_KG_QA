"""The hub. A separate Orchestrator agent that owns the deterministic policy
table (algorithm A1) and is the only caller of the spokes. Spokes never talk to
each other; every spoke edge returns here.

Determinism: `_decide` is a pure function of (stage, flags, derived pass,
bounded counters, queue length). The Revisor's refine proposal is data; the
PASS verdict and the route are DERIVED here from fixed thresholds + budgets.

Flow (no evidence gate — the Revisor is the only quality gate):

    START
      profile loop:  dialog_ask -> user_sim -> memory_monitor -> dialog_ask ...
                     (until profile_complete or MAX_PROFILE_TURNS)
      -> plan_queries        (profile -> up to MAX_KG_QUERIES queries)
      -> hdqa x K            (fan-out: one hop per pending query)
      -> revisor             (scores + refine proposal)
           PASS ------------------------------> dialog_present
           refine hdqa (budget) --------------> hdqa   (refined query)
           refine research (budget) ----------> research -> revisor
           budgets exhausted -----------------> dialog_present (with caveat)
      -> dialog_present -> END
"""

from __future__ import annotations

from langgraph.graph import END, StateGraph

from hybrid.config import (
    MAX_REFINE,
    MAX_RESEARCH,
    PASS_COVERAGE,
    PASS_FAITHFULNESS,
    PASS_RELEVANCE,
)
from hybrid.config import KG_PERSIST_PATH
from hybrid.dialog_agent import dialog_ask_node, dialog_assess_node, dialog_present_node
from hybrid.kg_agent import make_kg_node, plan_queries_node
from hybrid.kg_ingestion_agent import make_ingestion_node
from hybrid.memory_agent import make_memory_nodes
from hybrid.research_agent import make_research_node
from hybrid.revisor_agent import revisor_node
from hybrid.state import HybridState
from hybrid.user_sim import user_sim_node

from kg.data_loader import OpenAlexLoader
from kg.graph_store_factory import get_graph_store

SPOKES = (
    "dialog_ask", "user_sim", "dialog_assess", "memory_monitor", "plan_queries",
    "hdqa", "research", "revisor", "kg_ingest", "dialog_present",
)


def revisor_pass(scores: dict) -> bool:
    """Fixed-threshold PASS rule (A1, rule set V)."""
    return (
        scores.get("faithfulness", 0) >= PASS_FAITHFULNESS
        and scores.get("relevance", 0) >= PASS_RELEVANCE
        and scores.get("coverage", 0) >= PASS_COVERAGE
    )


def _decide(state: HybridState) -> str:
    """Policy table A1 — ordered rules, first match wins."""
    stage = state.get("stage", "START")

    # --- profile-building loop ---
    if stage == "START":
        return "dialog_ask"
    if stage == "ASKED":
        return "user_sim"
    if stage == "ANSWERED":
        return "dialog_assess"      # Dialog Agent detects contradiction/ambiguity...
    if stage == "ASSESSED":
        return "memory_monitor"     # ...then the Memory Agent acts on it.
    if stage == "MONITORED":
        return "dialog_ask"
    if stage == "PROFILE_DONE":
        return "plan_queries"

    # --- KG fan-out ---
    if stage == "PLANNED":
        return "hdqa"
    if stage == "KG_DONE":
        return "hdqa" if state.get("pending_queries") else "revisor"

    # --- research fallback returns to the single gate ---
    if stage == "RESEARCH_DONE":
        return "revisor"

    # --- revisor verdict (derived) ---
    if stage == "REVISED":
        if not state.get("revisor_pass"):
            target = state.get("revisor", {}).get("refine_target", "none")
            if target == "hdqa" and state.get("n_refine", 0) < MAX_REFINE and state.get("refined_query"):
                return "hdqa"
            if target == "research" and state.get("n_research", 0) < MAX_RESEARCH:
                return "research"
        # terminal: before presenting, write back any valid web evidence to the KG.
        if state.get("research_evidence") and not state.get("kg_ingested"):
            return "kg_ingest"
        return "dialog_present"

    # --- write-back returns to the hub, then present ---
    if stage == "INGESTED":
        return "dialog_present"

    if stage == "PRESENTED":
        return END
    return END


def orchestrator_node(state: HybridState) -> HybridState:
    """Hub: derive the PASS flag (once, before routing on it) and log the trace.
    Counters are consumed inside the destination nodes so `_decide` stays a pure
    read and the router below agrees with the route logged here."""
    updates: dict = {}
    if state.get("stage") == "REVISED" and "revisor" in state:
        updates["revisor_pass"] = revisor_pass(state["revisor"])
    merged = {**state, **updates}
    nxt = _decide(merged)
    trace = list(state.get("route_trace", []))
    trace.append(f"{merged.get('stage', 'START')} -> {nxt if nxt != END else 'END'}")
    updates["route_trace"] = trace
    return {**state, **updates}


def _route(state: HybridState) -> str:
    return _decide(state)


def build_graph(memory=None, loader=None, persistent_graph=None, kg_path: str = KG_PERSIST_PATH):
    """Compile the hub-and-spoke graph.

    Returns (app, memory, interface, persistent_graph). The persistent KG is
    loaded from disk if present, so web papers ingested in a prior session are
    already retrievable by HDQA on this session's first query.
    """
    memory_monitor, memory, interface = make_memory_nodes(memory)

    persistent_graph = persistent_graph if persistent_graph is not None else get_graph_store()
    persistent_graph.load(kg_path)  # no-op if the file doesn't exist yet (or on Neo4j)
    loader = loader or OpenAlexLoader(persistent_graph)
    kg_node = make_kg_node(loader, persistent_graph)
    ingestion_node = make_ingestion_node(loader, persistent_graph, kg_path)
    research_node = make_research_node(loader, persistent_graph, kg_path)

    g = StateGraph(HybridState)
    g.add_node("orchestrator", orchestrator_node)
    g.add_node("dialog_ask", dialog_ask_node)
    g.add_node("user_sim", user_sim_node)
    g.add_node("dialog_assess", dialog_assess_node)
    g.add_node("memory_monitor", memory_monitor)
    g.add_node("plan_queries", plan_queries_node)
    g.add_node("hdqa", kg_node)
    g.add_node("research", research_node)
    g.add_node("revisor", revisor_node)
    g.add_node("kg_ingest", ingestion_node)
    g.add_node("dialog_present", dialog_present_node)

    g.set_entry_point("orchestrator")
    g.add_conditional_edges("orchestrator", _route, {**{s: s for s in SPOKES}, END: END})
    for spoke in SPOKES:
        g.add_edge(spoke, "orchestrator")  # hub-and-spoke: every spoke returns to the hub

    return g.compile(), memory, interface, persistent_graph
