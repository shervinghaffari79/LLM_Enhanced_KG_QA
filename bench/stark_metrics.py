"""
Retrieval metrics for STaRK-MAG (Wu et al., NeurIPS D&B 2024).

STaRK is a RETRIEVAL benchmark: each query has a set of gold answer node ids,
and a method returns a ranked list of candidate node ids. We report the official
metrics: Hit@1, Hit@5, Recall@20, MRR.
"""

from typing import Iterable


def hit_at_k(ranked_ids: list[int], gold_ids: Iterable[int], k: int) -> float:
    """1.0 if any gold id appears in the top-k of the ranking, else 0.0."""
    gold = set(gold_ids)
    return 1.0 if any(i in gold for i in ranked_ids[:k]) else 0.0


def recall_at_k(ranked_ids: list[int], gold_ids: Iterable[int], k: int) -> float:
    """Fraction of gold ids recovered within the top-k."""
    gold = set(gold_ids)
    if not gold:
        return 0.0
    found = sum(1 for i in set(ranked_ids[:k]) if i in gold)
    return found / len(gold)


def mrr(ranked_ids: list[int], gold_ids: Iterable[int]) -> float:
    """Reciprocal rank of the first gold id in the ranking (0 if absent)."""
    gold = set(gold_ids)
    for rank, i in enumerate(ranked_ids, start=1):
        if i in gold:
            return 1.0 / rank
    return 0.0


def aggregate(records: list[dict]) -> dict:
    """
    records: list of {ranked_ids, gold_ids, input_tokens, llm_calls, latency_s}.
    Returns mean Hit@1/Hit@5/Recall@20/MRR (%) + efficiency averages.
    """
    n = len(records)
    if n == 0:
        return {"n": 0}

    def mean(f):
        return round(100 * sum(f(r) for r in records) / n, 2)

    def avg(key):
        return round(sum(r.get(key, 0) for r in records) / n, 1)

    return {
        "n": n,
        "hit@1": mean(lambda r: hit_at_k(r["ranked_ids"], r["gold_ids"], 1)),
        "hit@5": mean(lambda r: hit_at_k(r["ranked_ids"], r["gold_ids"], 5)),
        "recall@20": mean(lambda r: recall_at_k(r["ranked_ids"], r["gold_ids"], 20)),
        "mrr": mean(lambda r: mrr(r["ranked_ids"], r["gold_ids"])),
        "avg_input_tokens": avg("input_tokens"),
        "avg_llm_calls": avg("llm_calls"),
        "avg_latency_s": avg("latency_s"),
    }
