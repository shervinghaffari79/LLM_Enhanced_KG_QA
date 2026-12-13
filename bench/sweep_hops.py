"""
Sensitivity sweep for the traversal hop limit, testing the claim in
Section 3.3 of the manuscript that "WebQSP and CWQ are constructed with
reasoning chains of at most two hops, so a deeper traversal could not reach
an additional gold answer and would only enlarge the candidate pool it has
to be pruned back down from." That claim was flagged in review as asserted
without evidence, and the reviewer offered a narrower alternative tying the
2-hop limit to how the RoG-derived subgraphs were themselves constructed
rather than to the datasets' underlying reasoning-chain length.

This sweep tests both readings directly. For hops in {1, 2, 3, 4}, holding
max_rel_per_node=12 and max_triples=800 at their shipped defaults, it
measures:
  - gold-entity retrieval recall (does the collected triple set contain a
    gold answer string), same metric as bench/sweep_retrieval.py
  - new_triples: how many additional triples a hop beyond the previous one
    actually adds, to check whether the supplied subgraph even extends past
    two hops from the topic entities, independent of whether those extra
    triples happen to be gold-bearing

No generator call is required: typed_retrieve calls only the bi-encoder.

Usage:
    python3.11 -m bench.sweep_hops --dataset cwq --n 150
    python3.11 -m bench.sweep_hops --dataset webqsp --n 150 --out results/
"""

from __future__ import annotations

import argparse
import json
import os
import time

from sentence_transformers import SentenceTransformer

from bench import data
from bench.freebase_graph import build_graph, link_entities, typed_retrieve

_encoder: SentenceTransformer | None = None


def get_encoder() -> SentenceTransformer:
    global _encoder
    if _encoder is None:
        name = os.getenv("BI_ENCODER_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
        _encoder = SentenceTransformer(name)
    return _encoder


HOP_VALUES = [1, 2, 3, 4]


def _norm(s: str) -> str:
    return " ".join(s.strip().lower().split())


def gold_hit(triples, gold: list[str]) -> bool:
    """True if any gold answer string appears as a head or tail in `triples`."""
    surface = {_norm(h) for h, _, t in triples} | {_norm(t) for h, _, t in triples}
    return any(_norm(g) in surface for g in gold)


def sweep(dataset: str, n: int, seed: int) -> dict:
    rows = data.sample(dataset, n, seed=seed)
    encoder = get_encoder()
    results: list[dict] = []

    prepared = []
    for r in rows:
        graph = build_graph(r["graph"])
        anchors = link_entities(graph, r.get("q_entity", []))
        if not anchors:
            continue
        prepared.append((r["question"], anchors, graph, r["answer"]))

    prev_triple_counts: list[int] = [0] * len(prepared)

    for val in HOP_VALUES:
        t0 = time.time()
        hits = 0
        triple_counts = []
        for idx, (q, anchors, graph, gold) in enumerate(prepared):
            tri = typed_retrieve(graph, anchors, q, encoder,
                                  hops=val, max_rel_per_node=12, max_triples=800)
            hits += gold_hit(tri, gold)
            triple_counts.append(len(tri))
        new_triples_avg = (
            sum(c - p for c, p in zip(triple_counts, prev_triple_counts))
            / max(len(prepared), 1)
        )
        prev_triple_counts = triple_counts
        results.append({
            "hops": val, "n": len(prepared),
            "recall": hits / max(len(prepared), 1),
            "avg_triples": round(sum(triple_counts) / max(len(prepared), 1), 1),
            "avg_new_triples_vs_prev_hop": round(new_triples_avg, 1),
            "elapsed_s": round(time.time() - t0, 1),
        })
        print(f"[sweep] hops={val}  recall={hits/max(len(prepared),1):.3f}  "
              f"avg_triples={sum(triple_counts)/max(len(prepared),1):.1f}  "
              f"avg_new_vs_prev={new_triples_avg:.1f}  ({len(prepared)} q)")

    return {"dataset": dataset, "n_requested": n, "n_used": len(prepared),
            "seed": seed, "results": results}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", required=True, choices=["webqsp", "cwq"])
    ap.add_argument("--n", type=int, default=150)
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--out", default="results")
    args = ap.parse_args()

    out = sweep(args.dataset, args.n, args.seed)
    path = os.path.join(args.out, f"sweep_hops_{args.dataset}.json")
    os.makedirs(args.out, exist_ok=True)
    with open(path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\n[sweep] wrote {path}")


if __name__ == "__main__":
    main()
