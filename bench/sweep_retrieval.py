"""
Sensitivity sweep for the two typed-retrieval bounds that shipped as plain
Python defaults rather than declared, audited hyperparameters:
`max_rel_per_node` (relations kept per frontier node) and `max_triples` (hard
cap on the traversal). Neither is in `bench.hyperparams.REGISTRY`, and neither
has ever been swept, which is exactly the ARBITRARY-and-unjustified case that
module's own docstring says must be closed before a conclusion leans on it.

The value under test never reaches the generator, so this needs no LLM call:
`typed_retrieve` calls only the local bi-encoder. What we measure is retrieval
recall — whether at least one gold answer entity appears among the collected
triples — which is upstream of and cheaper than an end-to-end accuracy sweep,
and is the quantity these two bounds can plausibly damage. A drop in recall at
the shipped values (12, 800) would mean the traversal is silently discarding
gold evidence; flat recall across the swept range means the defaults are
demonstrably harmless.

Usage:
    python3.11 -m bench.sweep_retrieval --dataset cwq --n 150
    python3.11 -m bench.sweep_retrieval --dataset webqsp --n 150 --out results/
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

REL_VALUES = [8, 12, 16, 20]
TRIPLE_VALUES = [500, 800, 1200, 2000]


def _norm(s: str) -> str:
    return " ".join(s.strip().lower().split())


def gold_hit(triples, gold: list[str]) -> bool:
    """True if any gold answer string appears as a head or tail in `triples`."""
    surface = {_norm(h) for h, _, t in triples} | {_norm(t) for h, _, t in triples}
    return any(_norm(g) in surface for g in gold)


def sweep(dataset: str, n: int, seed: int) -> dict:
    rows = data.sample(dataset, n, seed=seed)
    encoder = get_encoder()
    results: dict[str, list[dict]] = {"max_rel_per_node": [], "max_triples": []}

    prepared = []
    for r in rows:
        graph = build_graph(r["graph"])
        anchors = link_entities(graph, r.get("q_entity", []))
        if not anchors:
            continue
        prepared.append((r["question"], anchors, graph, r["answer"]))

    for val in REL_VALUES:
        t0 = time.time()
        hits = 0
        for q, anchors, graph, gold in prepared:
            tri = typed_retrieve(graph, anchors, q, encoder,
                                 max_rel_per_node=val, max_triples=800)
            hits += gold_hit(tri, gold)
        results["max_rel_per_node"].append({
            "value": val, "n": len(prepared), "recall": hits / max(len(prepared), 1),
            "elapsed_s": round(time.time() - t0, 1),
        })
        print(f"[sweep] max_rel_per_node={val:>4}  "
              f"recall={hits/max(len(prepared),1):.3f}  ({len(prepared)} q)")

    for val in TRIPLE_VALUES:
        t0 = time.time()
        hits = 0
        for q, anchors, graph, gold in prepared:
            tri = typed_retrieve(graph, anchors, q, encoder,
                                 max_rel_per_node=12, max_triples=val)
            hits += gold_hit(tri, gold)
        results["max_triples"].append({
            "value": val, "n": len(prepared), "recall": hits / max(len(prepared), 1),
            "elapsed_s": round(time.time() - t0, 1),
        })
        print(f"[sweep] max_triples={val:>5}  "
              f"recall={hits/max(len(prepared),1):.3f}  ({len(prepared)} q)")

    return {"dataset": dataset, "n_requested": n, "n_used": len(prepared),
           "seed": seed, **results}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", required=True, choices=["webqsp", "cwq"])
    ap.add_argument("--n", type=int, default=150)
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--out", default="results")
    args = ap.parse_args()

    out = sweep(args.dataset, args.n, args.seed)
    path = os.path.join(args.out, f"sweep_retrieval_{args.dataset}.json")
    os.makedirs(args.out, exist_ok=True)
    with open(path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\n[sweep] wrote {path}")


if __name__ == "__main__":
    main()
