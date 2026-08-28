"""
Live API-based stress test of HDQA over OpenAlex (no local KG download).

For each query we fetch a fresh subgraph from the OpenAlex REST API on demand,
embed it locally (MiniLM, free), then run the full HDQA pipeline and record the
answer + efficiency (latency, LLM calls, tokens, pruning savings).

This is the "API-based" path: realistic, cross-domain, recent papers, zero
multi-GB download. Intended for the colleague human-eval / stress test.
"""

import time
import json

from dotenv import load_dotenv
load_dotenv()

from kg.graph_store import LocalGraphStore
from kg.data_loader import OpenAlexLoader
from pipeline.orchestrator import HDQAOrchestrator

# Simulated colleague queries (CS/ML domain, mix of simple + multi-constraint).
SIM_QUERIES = [
    "Papers on graph neural networks for molecular property prediction",
    "Recent work on contrastive learning for sentence embeddings",
    "Federated learning methods with differential privacy guarantees",
    "Papers on retrieval-augmented generation for question answering "
    "by authors who also work on knowledge graphs",
]

# Harder multi-hop / multi-constraint queries (traversal + intersection + temporal).
COMPLEX_QUERIES = [
    "Papers on retrieval-augmented generation for question answering "
    "by authors who also work on knowledge graphs",
    "Recent papers (since 2021) on graph neural networks for drug discovery "
    "whose authors also publish on protein folding",
    "Papers on diffusion models for image generation co-authored by "
    "researchers who previously worked on generative adversarial networks",
    "Highly-cited work on reinforcement learning for robotics by authors "
    "who also published on imitation learning",
]


def build_live_subgraph(loader: OpenAlexLoader, graph: LocalGraphStore,
                        query: str, n_works: int = 60, enrich: bool = False) -> float:
    """Fetch a query-specific subgraph from OpenAlex; return fetch latency (s).
    If enrich=True, pull extra works for top authors to create the cross-topic
    bridges that multi-hop 'authors who also work on Y' constraints need."""
    t0 = time.time()
    loader.load_topic(query, n_works=n_works)
    if enrich:
        loader.enrich_authors(sample_size=15, n_works_each=8)
    loader.embed_concepts()  # so concept entity_lookups resolve
    return time.time() - t0


def usage_tokens(meta: dict) -> tuple[int, int]:
    u = meta.get("usage")
    if u is None:
        return 0, 0
    return getattr(u, "input_tokens", 0) or 0, getattr(u, "output_tokens", 0) or 0


def run(query: str, loader: OpenAlexLoader, enrich: bool = False) -> dict:
    # Fresh graph per query (true on-demand retrieval); reuse the loaded encoder.
    graph = LocalGraphStore()
    loader.graph = graph

    fetch_s = build_live_subgraph(loader, graph, query, enrich=enrich)
    stats = graph.stats()

    orch = HDQAOrchestrator(graph)
    t0 = time.time()
    result = orch.run(query)
    pipe_s = time.time() - t0

    in_tok, out_tok = usage_tokens(result["generation_metadata"])
    return {
        "query": query,
        "graph": stats,
        "fetch_s": round(fetch_s, 1),
        "pipeline_s": round(pipe_s, 1),
        "total_s": round(fetch_s + pipe_s, 1),
        "decomposition": [n["type"] for n in result["decomposition_tree"]],
        "pruning": result["pruning_stats"],
        "input_tokens": in_tok,
        "output_tokens": out_tok,
        "answer": result["answer"],
        "triples_kept": result["triples_kept"][:8],
    }


def main(n: int = 3, complex_mode: bool = False):
    # Load encoder once, reuse across queries.
    proto = OpenAlexLoader(LocalGraphStore())
    queries = COMPLEX_QUERIES if complex_mode else SIM_QUERIES

    records = []
    for q in queries[:n]:
        print("\n" + "=" * 70)
        print("QUERY:", q)
        print("=" * 70)
        rec = run(q, proto, enrich=complex_mode)
        records.append(rec)
        print(f"\n  graph: {rec['graph']['nodes']} nodes / {rec['graph']['edges']} edges")
        print(f"  decomposition types: {rec['decomposition']}")
        print(f"  pruning: {rec['pruning']['n_total']}→{rec['pruning']['n_kept']} triples, "
              f"savings={rec['pruning']['token_savings']:.0%}")
        print(f"  latency: fetch={rec['fetch_s']}s + pipeline={rec['pipeline_s']}s "
              f"= {rec['total_s']}s | input_tokens={rec['input_tokens']}")
        print(f"\n  ANSWER:\n{rec['answer'][:700]}")

    out_path = "results/live_openalex_complex.json" if complex_mode else "results/live_openalex_demo.json"
    with open(out_path, "w") as f:
        json.dump(records, f, indent=2, default=str)

    # Throughput / efficiency summary.
    print("\n" + "=" * 70)
    print("STRESS-TEST SUMMARY (live OpenAlex)")
    print("=" * 70)
    n_ok = len(records)
    avg_total = sum(r["total_s"] for r in records) / n_ok
    avg_fetch = sum(r["fetch_s"] for r in records) / n_ok
    avg_pipe = sum(r["pipeline_s"] for r in records) / n_ok
    avg_tok = sum(r["input_tokens"] for r in records) / n_ok
    print(f"  queries: {n_ok}")
    print(f"  avg latency: {avg_total:.1f}s  (fetch {avg_fetch:.1f}s + pipeline {avg_pipe:.1f}s)")
    print(f"  avg input tokens: {avg_tok:.0f}  |  LLM calls/query: 2 (decompose + generate)")
    print(f"  throughput: {60/avg_total:.1f} queries/min (serial)")
    print("  → wrote results/live_openalex_demo.json")


if __name__ == "__main__":
    import sys
    args = sys.argv[1:]
    complex_mode = "--complex" in args
    nums = [a for a in args if a.isdigit()]
    n = int(nums[0]) if nums else 3
    main(n, complex_mode=complex_mode)
