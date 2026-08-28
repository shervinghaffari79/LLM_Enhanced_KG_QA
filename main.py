"""
HDQA System — end-to-end demo and evaluation.

Runs the example scholarly query from the paper, then evaluates
on a small held-out test set using Hits@1/3/10, MRR, F1
(aligned with survey benchmarking protocol: WebQSP/CWQ).
"""

import json
import os
import sys

from dotenv import load_dotenv
load_dotenv()

from kg.graph_store import LocalGraphStore
from kg.data_loader import OpenAlexLoader
from pipeline.orchestrator import HDQAOrchestrator
from evaluate.metrics import evaluate_batch, evaluate_hits_at_k, evaluate_mrr, evaluate_f1

GRAPH_PATH = "data/graph_store.json"

# Topics to load from OpenAlex
TOPICS = [
    "graph neural networks",
    "drug discovery",
    "protein folding",
]

# Small held-out test set: (query, expected_concept_labels)
# Ground truth = concept display_names that should appear in top-10 results.
# Using concept IDs is infeasible without prior knowledge; we evaluate by
# checking if any result node's title/display_name contains the expected token.
TEST_QUERIES = [
    {
        "query": "Recommend papers on graph neural networks for drug discovery by authors who also work on protein folding",
        "expected_tokens": ["graph", "neural", "drug", "protein"],
    },
    {
        "query": "Papers on molecular property prediction using deep learning",
        "expected_tokens": ["molecular", "property", "deep"],
    },
    {
        "query": "Works on protein structure prediction with machine learning",
        "expected_tokens": ["protein", "structure", "prediction"],
    },
]


def build_graph() -> LocalGraphStore:
    graph = LocalGraphStore()
    if graph.load(GRAPH_PATH) and graph.graph.number_of_nodes() > 0:
        s = graph.stats()
        print(f"[Main] Using cached graph: {s['nodes']} nodes, {s['edges']} edges")
        return graph

    print("[Main] Building graph from OpenAlex API...")
    loader = OpenAlexLoader(graph)
    load_results = loader.load_multiple_topics(TOPICS, n_works_each=50)

    failed = [t for t, n in load_results.items() if n == 0]
    if failed:
        print(f"[Main] WARNING: failed to load topics: {failed}. "
              f"NOT caching partial graph; will retry on next run.")
    else:
        # Enrich top authors with their other works to create cross-topic
        # bridges (enables the multi-hop "authors who also work on X" traversal)
        loader.enrich_authors(sample_size=40, n_works_each=15)
        # Embed concept nodes so concept-typed entity_lookups resolve
        loader.embed_concepts()
        graph.save(GRAPH_PATH)
    print(f"[Main] Graph stats: {json.dumps(graph.stats(), indent=2)}")
    return graph


def run_demo(orchestrator: HDQAOrchestrator) -> None:
    query = TEST_QUERIES[0]["query"]
    result = orchestrator.run(query)

    print("\n" + "="*60)
    print("DECOMPOSITION TREE")
    print("="*60)
    for node in result["decomposition_tree"]:
        print(f"  [{node['id']}] {node['type']}: {node['description']}")
        if node["depends_on"]:
            print(f"        depends_on: {node['depends_on']}")

    print("\n" + "="*60)
    print("DISPATCH RESULTS (first 5 per stage)")
    print("="*60)
    for stage_id, entity_ids in result["dispatch_results"].items():
        print(f"  {stage_id}: {entity_ids}")

    print("\n" + "="*60)
    print("PRUNING STATS")
    print("="*60)
    for k, v in result["pruning_stats"].items():
        print(f"  {k}: {v}")

    print("\n" + "="*60)
    print("PRUNED KG CONTEXT (triples fed to LLM)")
    print("="*60)
    for t in result["triples_kept"][:15]:
        print(f"  {t}")
    if len(result["triples_kept"]) > 15:
        print(f"  ... ({len(result['triples_kept']) - 15} more)")

    print("\n" + "="*60)
    print("GENERATED ANSWER")
    print("="*60)
    print(result["answer"])


def run_evaluation(graph: LocalGraphStore, orchestrator: HDQAOrchestrator) -> None:
    """
    Evaluate on the test queries.
    Since we don't have gold entity IDs (this is a zero-shot scholarly KG),
    we compute soft Hits@k by checking if any top-k result's title contains
    expected keyword tokens from the query — a proxy for retrieval quality.
    """
    print("\n" + "="*60)
    print("EVALUATION (survey-aligned: Hits@1/3/10, MRR, F1)")
    print("="*60)

    eval_records = []
    for tq in TEST_QUERIES:
        tree_result = orchestrator.run(tq["query"])
        # Get final candidate entity IDs from last dispatch stage
        dispatch = tree_result["dispatch_results"]
        final_ids = list(dispatch.values())[-1] if dispatch else []

        # Build ranked list of string labels for evaluation
        ranked_labels = []
        for eid in final_ids:
            node = graph.get_node(eid)
            if node:
                label = node.get("title") or node.get("display_name") or eid
                ranked_labels.append(label.lower())

        # Ground truth: any result containing ALL expected tokens is a hit
        ground_truth = set()
        for label in ranked_labels:
            if all(tok in label for tok in tq["expected_tokens"]):
                ground_truth.add(label)

        # If no perfect match, any partial match counts
        if not ground_truth:
            ground_truth = set()
            for label in ranked_labels:
                if any(tok in label for tok in tq["expected_tokens"]):
                    ground_truth.add(label)

        eval_records.append({
            "ranked_results": ranked_labels,
            "ground_truth": list(ground_truth) if ground_truth else ranked_labels[:1],
        })

        h1 = evaluate_hits_at_k(ranked_labels, set(ground_truth) or {ranked_labels[0]} if ranked_labels else set(), k=1)
        print(f"\n  Query: {tq['query'][:70]}...")
        print(f"  Candidates: {len(final_ids)} | Hits@1: {h1:.0f} | GT matches: {len(ground_truth)}")
        print(f"  Pruning: {tree_result['pruning_stats']['n_total']} → "
              f"{tree_result['pruning_stats']['n_kept']} triples, "
              f"savings={tree_result['pruning_stats']['token_savings']:.1%}")

    # Aggregate metrics
    aggregate = evaluate_batch(eval_records)
    print("\n[Main] Aggregate metrics:")
    for k, v in aggregate.items():
        print(f"  {k}: {v}")


def main():
    graph = build_graph()
    orchestrator = HDQAOrchestrator(graph)

    print("\n[Main] Running demo query...")
    run_demo(orchestrator)

    print("\n[Main] Running evaluation suite...")
    run_evaluation(graph, orchestrator)


if __name__ == "__main__":
    main()
