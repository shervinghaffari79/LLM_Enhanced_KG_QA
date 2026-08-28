"""
Batch-run research queries through HDQA over the live OpenAlex API.

Adapted retrieval (per the relevance diagnosis):
  - DECOMPOSE-THEN-FETCH: decompose the query first, then fetch OpenAlex works
    for the whole query AND for each entity_lookup sub-concept, unioning them so
    each constraint's relevant papers actually enter the candidate pool.
  - Larger pool (n_works per topic).
  - GROUNDED-ONLY recommendations: list only Work nodes that appear in the
    cited/pruned context (no high-citation fallback padding).

Outputs CSV columns:
  Research Query | Recommended Papers | Generated Response |
  Generated Plan (decomposition) | Cited_Triples
"""

import csv
import time

from dotenv import load_dotenv
load_dotenv()

from kg.graph_store import LocalGraphStore
from kg.data_loader import OpenAlexLoader
from pipeline.query_decomposer import decompose
from pipeline.orchestrator import HDQAOrchestrator

# Broader, multi-domain query set for assessment.
QUERIES = [
    # NLP / LLM
    "Recommend recent papers since 2023 on parameter-efficient fine-tuning of large language models",
    "Papers on hallucination detection and mitigation in large language models",
    "Survey papers on retrieval-augmented generation for question answering",
    "Quantization methods for efficient large language model inference",
    "Papers on mixture-of-experts architectures for large language models",
    # Computer vision
    "Papers on vision transformers for medical image segmentation",
    "Recent work on 3D Gaussian splatting for novel view synthesis",
    "Diffusion models for image super-resolution",
    "Highly cited papers on contrastive language-image pretraining",
    "Recent papers since 2024 on multimodal large language models for video understanding",
    # Graph ML
    "Papers on graph neural networks for molecular property prediction",
    "Knowledge graph embedding methods for link prediction",
    # RL / robotics
    "Offline reinforcement learning algorithms for robotic manipulation",
    "Papers on sim-to-real transfer in robot learning",
    # Security / privacy
    "Membership inference attacks against machine learning models",
    "Differential privacy methods for deep learning",
    # Speech / time series / recsys
    "Self-supervised learning methods for speech recognition",
    "Transformer architectures for time series forecasting",
    "Contrastive learning methods for recommender systems",
    # Bio / science
    "Deep learning methods for protein structure prediction",
    "Single-cell RNA sequencing analysis with deep learning",
    # Tabular / imbalance
    "Best recent papers since 2024 on data imputation in tabular data",
    "Papers on generating synthetic data for minority classes in tabular datasets",
    # Multi-hop / relational
    "Papers on federated learning with differential privacy by authors who also work on optimization",
]

# Thesis evaluation set: 3 researchers x 5 queries (verbatim as provided).
THESIS_QUERIES = [
    "What are the research papers on explainability and interpretability of diffusion models that use the Diffusion Transformer (DiT) architecture?",
    "What are the recent research papers on compositionality in vision models published since 2025 that have not yet been formally published in journals or conference proceedings?",
    "What are the most highly cited diffusion model papers published at ICML over the past two years?",
    "Which explainability and interpretability methods for diffusion models are based on or inspired by techniques developed in large language models (LLMs)?",
    "Which state-of-the-art video diffusion models exist, and what are the overlapping authors, institutions, and their other influential publications?",
    "What are the review papers related to applications of LLMs and foundation models in oil and gas industry tasks?",
    "What are the future directions (after 2026) of lithology identification based on advanced deep learning models?",
    "Recommend papers which focus on AI explainability in the field of lithology identification.",
    "Recommend best and recent papers (since 2024) which focus on data imputation in tabular data.",
    "Recommend best and most successful papers which focus on generating data for minor classes in tabular datasets.",
    "What is the objective of image colorization and what are its main applications?",
    "Why is image colorization considered an ill-posed problem in computer vision?",
    "Which image channels are shared between grayscale and color images, and how are they utilized in image colorization methods?",
    "What does the multimodality problem in image colorization mean, and how does it affect color prediction?",
    "What are scribble-based image colorization methods, and how do user-provided color hints improve colorization results?",
]

SUB_FETCH = 2      # main query + top sub-concept (conserve per-IP daily budget)
N_PER_TOPIC = 50   # works per fetched topic


def build_pool(loader: OpenAlexLoader, graph: LocalGraphStore, query: str, tree) -> int:
    """Decompose-then-fetch: fetch the query + each entity_lookup sub-concept."""
    phrases = [query]
    for n in tree.nodes:
        if n.type == "entity_lookup" and n.description and len(phrases) <= SUB_FETCH:
            phrases.append(n.description)
    for p in phrases:
        loader.load_topic(p, n_works=N_PER_TOPIC)
    loader.embed_concepts()
    return graph.stats()["nodes"]


def grounded_papers(graph: LocalGraphStore, result: dict, top: int = 8) -> str:
    """Work nodes appearing in the cited/pruned context, ranked by QUERY
    RELEVANCE — i.e. by their first appearance in the cross-encoder-sorted
    kept triples (not by raw citation count, which lets megacited generic
    papers dominate)."""
    meta = {d["title"]: (d.get("publication_year") or "n/a", d.get("cited_by_count", 0))
            for _, d in graph.graph.nodes(data=True)
            if d.get("node_type") == "Work" and d.get("title")}
    ranked, seen = [], set()
    for triple in result["triples_kept"]:        # already relevance-sorted by pruner
        for title in meta:
            if title not in seen and title in triple:
                seen.add(title)
                ranked.append(title)
    out = [f"{t} ({meta[t][0]}, {meta[t][1]} cites)" for t in ranked[:top]]
    return " | ".join(out) if out else "(no grounded paper in context)"


def plan_str(result: dict) -> str:
    parts = []
    for n in result["decomposition_tree"]:
        dep = f" <-{n['depends_on']}" if n.get("depends_on") else ""
        parts.append(f"{n['id']}[{n['type']}]{dep}: {n['description']}")
    return " || ".join(parts)


def run_one(query: str, loader: OpenAlexLoader) -> dict:
    graph = LocalGraphStore()
    loader.graph = graph
    t0 = time.time()
    tree = decompose(query)                 # decompose ONCE
    build_pool(loader, graph, query, tree)  # fetch per sub-concept
    orch = HDQAOrchestrator(graph)
    result = orch.run(query, tree=tree)     # reuse the tree
    return {
        "Research Query": query,
        "Recommended Papers": grounded_papers(graph, result),
        "Generated Response": result["answer"],
        "Generated Plan (decomposition)": plan_str(result),
        "Cited_Triples": "\n".join(result["triples_kept"]),
        "_latency_s": round(time.time() - t0, 1),
        "_nodes": graph.stats()["nodes"],
        "_pruning": f"{result['pruning_stats']['n_total']}->{result['pruning_stats']['n_kept']}",
    }


def main():
    import sys
    if "thesis" in sys.argv:
        queries, out = THESIS_QUERIES, "results/query_batch_thesis.csv"
    else:
        queries, out = QUERIES, "results/query_batch_results.csv"
    loader = OpenAlexLoader(LocalGraphStore())
    rows = []
    for i, q in enumerate(queries, 1):
        print(f"\n[{i}/{len(queries)}] {q[:70]}")
        try:
            rec = run_one(q, loader)
            print(f"    {rec['_latency_s']}s | {rec['_nodes']} nodes | prune {rec['_pruning']} "
                  f"| papers: {rec['Recommended Papers'][:60]}")
            rows.append(rec)
        except Exception as e:
            print(f"    ERROR: {e}")
            rows.append({"Research Query": q, "Recommended Papers": "",
                         "Generated Response": f"ERROR: {e}",
                         "Generated Plan (decomposition)": "", "Cited_Triples": ""})

    cols = ["Research Query", "Recommended Papers", "Generated Response",
            "Generated Plan (decomposition)", "Cited_Triples"]
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)
    print(f"\n[Batch] Wrote {out} ({len(rows)} queries)")


if __name__ == "__main__":
    main()
