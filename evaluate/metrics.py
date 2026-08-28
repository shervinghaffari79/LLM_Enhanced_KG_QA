"""
Evaluation metrics aligned with the KG survey benchmarking protocol.

For KGQA / RAG tasks (our primary setting):
  - Hits@1, Hits@3, Hits@10  (standard: survey Section 3.1, 4.6)
  - MRR (Mean Reciprocal Rank) — filtered variant
  - F1 over answer sets (for multi-answer queries)
  - Exact Match

For pipeline-specific metrics:
  - Faithfulness: fraction of cited triples actually in retrieved set
  - Token efficiency: token savings from pruner

SOTA baselines from survey Section 4.6 (WebQSP Hits@1):
  ToG/GPT-4: 82.6, RoG/LLaMA2: 85.7, GNN-RAG: 85.7, GCR: 92.2
"""

from typing import Optional


def evaluate_hits_at_k(
    ranked_list: list[str],
    ground_truth: set[str],
    k: int,
) -> float:
    """
    Hits@k: 1.0 if any ground-truth answer appears in the top-k ranked results.
    Standard metric for KGQA (WebQSP, CWQ protocol — survey Section 3.1).
    """
    return float(any(r in ground_truth for r in ranked_list[:k]))


def evaluate_mrr(
    ranked_list: list[str],
    ground_truth: set[str],
    filter_set: Optional[set[str]] = None,
) -> float:
    """
    Mean Reciprocal Rank (filtered variant).
    filter_set: known true triples to remove from ranking before scoring
    (filtered MRR per Bordes et al. 2013 — survey Section 3.1).
    """
    filtered = [r for r in ranked_list if filter_set is None or r not in filter_set or r in ground_truth]
    for rank, item in enumerate(filtered, start=1):
        if item in ground_truth:
            return 1.0 / rank
    return 0.0


def evaluate_f1(
    predicted: set[str],
    ground_truth: set[str],
) -> dict[str, float]:
    """
    Precision, Recall, F1 over answer entity sets.
    Used for multi-answer KGQA (CWQ protocol — survey Section 4.6).
    """
    if not predicted and not ground_truth:
        return {"precision": 1.0, "recall": 1.0, "f1": 1.0}
    if not predicted or not ground_truth:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0}
    tp = len(predicted & ground_truth)
    precision = tp / len(predicted)
    recall = tp / len(ground_truth)
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    return {"precision": round(precision, 4), "recall": round(recall, 4), "f1": round(f1, 4)}


def evaluate_exact_match(predicted: str, ground_truth: str) -> float:
    """Exact string match (normalised lowercase)."""
    return float(predicted.strip().lower() == ground_truth.strip().lower())


def evaluate_faithfulness(cited_triples: list[str], retrieved_triples: list[str]) -> float:
    """
    Faithfulness: fraction of triples cited by the LLM that actually appear
    in the retrieved subgraph. Measures hallucination at the triple level.
    """
    if not cited_triples:
        return 1.0
    retrieved_set = set(retrieved_triples)
    faithful = sum(1 for t in cited_triples if t in retrieved_set)
    return round(faithful / len(cited_triples), 4)


def evaluate_batch(
    queries: list[dict],
) -> dict[str, float]:
    """
    Evaluate a batch of queries.

    Each query dict must have:
      - ranked_results: list[str]   — retrieved entity IDs, ranked
      - ground_truth: list[str]     — correct answer entity IDs

    Returns aggregate Hits@1, Hits@3, Hits@10, MRR, F1.
    Compares to survey SOTA (survey Section 4.6).
    """
    h1 = h3 = h10 = mrr = 0.0
    f1_scores = []
    n = len(queries)
    if n == 0:
        return {}

    for q in queries:
        ranked = q["ranked_results"]
        gt = set(q["ground_truth"])
        h1  += evaluate_hits_at_k(ranked, gt, k=1)
        h3  += evaluate_hits_at_k(ranked, gt, k=3)
        h10 += evaluate_hits_at_k(ranked, gt, k=10)
        mrr += evaluate_mrr(ranked, gt)
        f1_scores.append(evaluate_f1(set(ranked[:10]), gt)["f1"])

    results = {
        "Hits@1":  round(h1  / n * 100, 2),
        "Hits@3":  round(h3  / n * 100, 2),
        "Hits@10": round(h10 / n * 100, 2),
        "MRR":     round(mrr / n,       4),
        "F1":      round(sum(f1_scores) / n, 4),
        "n_queries": n,
    }

    # Print comparison table (survey Section 4.6 SOTA)
    sota = {
        "ToG (GPT-4)":          {"Hits@1": 82.6},
        "RoG (LLaMA2-7B)":      {"Hits@1": 85.7},
        "GNN-RAG":               {"Hits@1": 85.7},
        "GCR (frontier)":        {"Hits@1": 92.2},
    }
    print("\n" + "="*55)
    print(f"{'Method':<28} {'Hits@1':>8} {'MRR':>8} {'F1':>8}")
    print("-"*55)
    for name, scores in sota.items():
        print(f"  {name:<26} {scores['Hits@1']:>7.1f}%   {'—':>6}   {'—':>6}")
    print("-"*55)
    print(f"  {'HDQA (ours)':<26} {results['Hits@1']:>7.2f}% "
          f"{results['MRR']:>8.4f} {results['F1']:>8.4f}")
    print("="*55)
    return results
