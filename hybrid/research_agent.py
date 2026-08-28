"""Research Agent — OpenAlex-backed graph enrichment + compounded retrieval.

Invoked by the hub only when the Revisor proposes refine_target='research'
(the KG-only answer was unsatisfying or needs complements). It:

  1. fetches papers for the (refined) query from the OpenAlex REST API at
     scale (kg/data_loader.OpenAlexLoader) and writes them straight into the
     PERSISTENT graph store — Works, Authors, Concepts, edges, and SPECTER2
     embeddings, so they are immediately visible to the Article vector index;
  2. re-runs the full HDQA retrieval over the now-enriched graph, appending a
     compounded (KG + fresh OpenAlex) answer to kg_results for the Revisor to
     re-score and the Dialog Agent to present;
  3. returns the fetched papers as Evidence (origin='openalex').

Because the enrichment already persisted schema-identical nodes, the separate
LLM-gated web-ingestion spoke is skipped for this evidence (kg_ingested=True).

DuckDuckGo remains only as a fallback when OpenAlex returns nothing (rate
limit / outage / no matches); that path still goes through the ingestion gate.
"""

from __future__ import annotations

from ddgs import DDGS

from hybrid.config import DDG_MAX_RESULTS, KG_PERSIST_PATH, N_PER_TOPIC
from hybrid.schemas import Evidence
from hybrid.state import HybridState


def _ddg_fallback(query: str) -> list[Evidence]:
    evidence: list[Evidence] = []
    try:
        with DDGS() as ddgs:
            for r in ddgs.text(f"{query} paper", max_results=DDG_MAX_RESULTS):
                evidence.append(
                    Evidence(
                        claim=r.get("title", ""),
                        source=r.get("href", ""),
                        snippet=r.get("body", ""),
                        origin="web",
                    )
                )
    except Exception as e:  # network failures must not kill the graph
        print(f"[Research] DuckDuckGo error: {e}")
    return evidence


def make_research_node(loader, persistent_graph, kg_path: str = KG_PERSIST_PATH):
    """Build the research spoke bound to the shared loader + persistent KG
    (same instances the HDQA and ingestion spokes use, so enrichment lands in
    the store retrieval reads from)."""
    from pipeline.orchestrator import HDQAOrchestrator  # deferred: avoids import cycle

    def research_node(state: HybridState) -> HybridState:
        query = state.get("refined_query") or state.get("current_query") or state.get("memory_context", "")
        updates: dict = {}
        evidence: list[Evidence] = []

        loader.graph = persistent_graph
        n_loaded = 0
        try:
            n_loaded = loader.load_topic(query, n_works=N_PER_TOPIC)
            if n_loaded:
                loader.embed_concepts()
                persistent_graph.save(kg_path)  # no-op on Neo4j (already persistent)
        except Exception as e:
            print(f"[Research] OpenAlex enrichment error: {e}")

        if n_loaded:
            # Compounded response: re-run HDQA over the enriched graph so the
            # answer draws on both the prior KG contents and the papers just
            # fetched, and surface those papers as citable evidence. A backend
            # failure here degrades to the web fallback instead of killing the
            # turn (same rationale as kg_agent.kg_node).
            try:
                result = HDQAOrchestrator(persistent_graph).run(query, generate_answer=False)
            except Exception as e:
                print(f"[Research] compounded HDQA re-run failed: {e} — degrading to web fallback")
                n_loaded = 0
                result = None
        if n_loaded and result is not None:
            candidate_ids = result.get("final_candidates", [])
            get_nodes_batch = getattr(persistent_graph, "get_nodes_batch", None)
            node_map = (get_nodes_batch(candidate_ids) if get_nodes_batch
                        else {nid: persistent_graph.get_node(nid) for nid in candidate_ids})
            for nid in candidate_ids:
                d = node_map.get(nid) or {}
                if d.get("node_type") != "Work":
                    continue
                evidence.append(Evidence(
                    claim=d.get("title") or str(nid),
                    source=str(nid),
                    snippet=" ".join((d.get("abstract") or "").split()[:60]),
                    origin="openalex",
                ))
            kg_results = list(state.get("kg_results", []))
            kg_results.append({
                "query": query,
                "answer": result["answer"],
                "papers": [e.claim for e in evidence],
                "triples_kept": result["triples_kept"],
                "pruning_stats": result["pruning_stats"],
                "source": "openalex_enriched",
            })
            updates["kg_results"] = kg_results
            # Enrichment already wrote schema-identical, embedded nodes into
            # the persistent KG — the LLM-gated web-ingestion spoke is moot.
            updates["kg_ingested"] = True
            updates["ingestion_report"] = {
                "ingested": n_loaded,
                "source": "openalex",
                "query": query,
                "kg_size": persistent_graph.stats()["nodes"],
            }
            print(f"[Research] OpenAlex: +{n_loaded} works ingested; "
                  f"compounded HDQA re-run returned {len(evidence)} candidates")
        else:
            print("[Research] OpenAlex returned nothing; falling back to DuckDuckGo")
            evidence = _ddg_fallback(query)

        existing = list(state.get("research_evidence", []))
        existing.extend(e.model_dump() for e in evidence)
        return {
            **state,
            **updates,
            "research_evidence": existing,
            "n_research": state.get("n_research", 0) + 1,
            "stage": "RESEARCH_DONE",
        }

    return research_node


def research_node(state: HybridState) -> HybridState:
    """Legacy DDG-only spoke (kept for direct imports/tests); the compiled
    graphs use make_research_node's OpenAlex-backed version."""
    evidence = _ddg_fallback(
        state.get("refined_query") or state.get("current_query") or state.get("memory_context", "")
    )
    existing = list(state.get("research_evidence", []))
    existing.extend(e.model_dump() for e in evidence)
    return {
        **state,
        "research_evidence": existing,
        "n_research": state.get("n_research", 0) + 1,
        "stage": "RESEARCH_DONE",
    }
