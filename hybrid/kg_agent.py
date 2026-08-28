"""HDQA spoke + query planner.

  plan_queries — the orchestrator's planning capability: turns the built profile
                 into up to MAX_KG_QUERIES distinct scholarly queries (structured
                 output). The hub then fires HDQA once per query (fan-out).
  hdqa         — pops the next pending query, runs the 5-stage KG pipeline,
                 appends the grounded result. No evidence gate: routing is by the
                 Revisor, so this node just retrieves and records.
"""

from __future__ import annotations

import time

from hybrid.config import MAX_KG_QUERIES, MIN_TRIPLES_FOR_GOOD_RESULT, N_PER_TOPIC, SUB_FETCH
from hybrid.kg_cypher_agent import cypher_fallback
from hybrid.llm import get_llm
from hybrid.schemas import KGQueryPlan
from hybrid.state import HybridState

from kg.data_loader import OpenAlexLoader
from kg.graph_store import LocalGraphStore
from kg.graph_store_factory import get_graph_store
from kg.neo4j_store import Neo4jGraphStore
from pipeline.orchestrator import HDQAOrchestrator
from pipeline.query_decomposer import decompose

_PLAN_SYSTEM = (
    "You are the query planner of a scholarly recommendation system. From the "
    "user's PROFILE, produce up to {k} DISTINCT, self-contained scholarly search "
    "queries that together cover the profile's facets (topic, methods, recency, "
    "things to avoid framed positively). Each query must stand alone as a search "
    "over academic literature, phrased as ONE short natural-language topic "
    "sentence (at most ~15 words) — never a keyword dump or a list of terms, "
    "names, and venues mashed together."
)


def _grounded_paper_list(
    graph: LocalGraphStore,
    candidate_ids: list[str],
    triples_kept: list[str],
    top: int = 8,
) -> list[str]:
    """Cross-reference the pruned triples against known paper titles (from the
    query's final candidates) to produce a citation/year-annotated list.

    Looks up `candidate_ids` (the HDQA run's final_candidates, already capped
    to ~10) via graph.get_node rather than scanning every Work node in the
    store — cheap on the local backend, and avoids one round trip per node on
    the Neo4j backend.
    """
    meta = {}
    for nid in candidate_ids:
        d = graph.get_node(nid)
        if d and d.get("node_type") == "Work" and d.get("title"):
            meta[d["title"]] = (d.get("publication_year") or "n/a", d.get("cited_by_count", 0))
    ranked, seen = [], set()
    for triple in triples_kept:
        for title in meta:
            if title not in seen and title in triple:
                seen.add(title)
                ranked.append(f"{title} ({meta[title][0]}, {meta[title][1]} cites)")
    return ranked[:top]


def plan_queries_node(state: HybridState) -> HybridState:
    plan: KGQueryPlan = (
        get_llm("low")
        .with_structured_output(KGQueryPlan)
        .invoke([("system", _PLAN_SYSTEM.format(k=MAX_KG_QUERIES)),
                 ("user", f"PROFILE:\n{state.get('memory_context', '(empty)')}")])
    )
    queries = [q for q in plan.queries if q.strip()][:MAX_KG_QUERIES] or [
        state.get("memory_context", "scholarly recommendation")
    ]
    return {**state, "pending_queries": queries, "kg_results": [], "stage": "PLANNED"}


def make_kg_node(loader: OpenAlexLoader | None = None, persistent_graph: LocalGraphStore | None = None):
    """HDQA node over a PERSISTENT, shared KG.

    The same store accumulates OpenAlex fetches AND holds any web-ingested Works,
    so a query can be answered from previously-ingested evidence without new web
    search — retrieval is still similarity-ranked top_k, so relevance is preserved.
    """
    persistent_graph = persistent_graph if persistent_graph is not None else get_graph_store()
    loader = loader or OpenAlexLoader(persistent_graph)

    def _run_one_query(query: str) -> dict:
        """Full single-query retrieval (decompose → dispatch → assemble →
        prune → generate [→ Cypher fallback]) returning one kg_result dict.
        Thread-safe: called concurrently by kg_node's fan-out."""
        t0 = time.time()
        graph = persistent_graph          # shared, persistent
        loader.graph = graph

        # A turn is minutes of accumulated work across several spokes; an
        # unhandled backend failure here (e.g. a remote-Neo4j outage that
        # outlasts the store's retry budget) must degrade THIS query, not
        # kill the whole run — the Revisor sees the degraded result and can
        # route to research instead.
        try:
            tree = decompose(query, graph=graph)

            # Pre-fetch from OpenAlex only on the in-memory local backend,
            # where the store starts empty and retrieval has nothing to
            # search without it. On an external persistent KG (Neo4j: 50K+
            # embedded works) enrichment is the Research Agent's job,
            # triggered by the Revisor when the KG answer is insufficient.
            if getattr(graph, "graph", None) is not None:
                phrases = [query]
                for n in tree.nodes:
                    if n.type == "entity_lookup" and n.description and len(phrases) <= SUB_FETCH:
                        phrases.append(n.description)
                for p in phrases:
                    loader.load_topic(p, n_works=N_PER_TOPIC)
                loader.embed_concepts()

            # Retrieval-only: the fan-out doesn't need a per-query LLM answer
            # (the Revisor scores on triples/evidence; the Dialog present node
            # writes the single final composition). Skips N generation calls.
            result = HDQAOrchestrator(graph).run(query, tree=tree, generate_answer=False)
            papers = _grounded_paper_list(graph, result.get("final_candidates", []), result["triples_kept"])
            triples_kept = result["triples_kept"]
            answer = result["answer"]
            pruning_stats = result["pruning_stats"]
            fallback_used = False
            error = None

            # The fixed decomposition tree (entity_lookup/relational_traversal/
            # intersection/temporal_filter) can come back poor or empty for
            # queries whose structure it doesn't capture well (e.g. requiring
            # institution hops the tree didn't plan for, or concept edges that
            # don't exist yet). On the Neo4j backend, fall back to a bounded
            # Cypher tool-calling agent with more flexible multi-hop primitives
            # before giving up on this query.
            if isinstance(graph, Neo4jGraphStore) and len(triples_kept) < MIN_TRIPLES_FOR_GOOD_RESULT:
                print(f"[KG] HDQA result poor/empty ({len(triples_kept)} triples) — "
                      f"trying Cypher tool-calling fallback for: {query}")
                fb = cypher_fallback(query, graph)
                if len(fb["triples_kept"]) > len(triples_kept):
                    triples_kept, answer, papers = fb["triples_kept"], fb["answer"], fb["papers"] or papers
                    fallback_used = True
        except Exception as e:
            print(f"[KG] retrieval failed for '{query[:60]}': {e} — degrading, run continues")
            triples_kept, papers, fallback_used = [], [], False
            pruning_stats = {"n_total": 0, "n_kept": 0, "token_savings": 0.0}
            answer = (f"KG retrieval for this query failed with a backend error "
                      f"({type(e).__name__}); no graph evidence was gathered.")
            error = str(e)

        return {
            "query": query,
            "answer": answer,
            "papers": papers,
            "triples_kept": triples_kept,
            "pruning_stats": pruning_stats,
            "cypher_fallback_used": fallback_used,
            "error": error,
            "latency_s": round(time.time() - t0, 1),
        }

    def kg_node(state: HybridState) -> HybridState:
        is_refine = state.get("stage") == "REVISED"
        pending = list(state.get("pending_queries", []))

        if is_refine and state.get("refined_query"):
            queries = [state["refined_query"]]
            # Defensive: never leave a copy of the refined query in pending —
            # the router would re-dispatch it as a duplicate retrieval.
            pending = [q for q in pending if q != state["refined_query"]]
        elif pending:
            # Consume the WHOLE fan-out in one visit, concurrently: the
            # planned queries are independent, and running them sequentially
            # (~1.5-2 min each on the remote backend) made the recommendation
            # turn take 3x longer than its slowest query for no gain.
            queries, pending = pending, []
        else:
            queries = [state.get("memory_context", "")]

        if len(queries) == 1:
            new_results = [_run_one_query(queries[0])]
        else:
            from concurrent.futures import ThreadPoolExecutor
            with ThreadPoolExecutor(max_workers=len(queries)) as pool:
                new_results = list(pool.map(_run_one_query, queries))

        kg_results = list(state.get("kg_results", [])) + new_results
        return {
            **state,
            "pending_queries": pending,
            "current_query": queries[-1],
            "kg_results": kg_results,
            "n_refine": state.get("n_refine", 0) + (1 if is_refine else 0),
            "stage": "KG_DONE",
        }

    return kg_node
