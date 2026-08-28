"""
Stage 4 — Context Pruner.
Scores each triple from the assembled subgraph against the original query
using a cross-encoder, then keeps triples under a token budget.

Comparable to: KnowGPT's context construction, but with principled budget-aware pruning.
Metric reported: token_savings = (full_tokens - pruned_tokens) / full_tokens

Budget policy (v2)
------------------
The v1 pruner used a single fixed budget (600 tokens) for every query and
filled it greedily regardless of relevance. Ablation on WebQSP/CWQ showed this
*cost* accuracy versus not pruning at all (CWQ 26.8 -> 33.6 EM, McNemar
p=9.6e-10), for two reasons:

  1. A compositional query whose plan has k sub-questions needs roughly k times
     the evidence of a single-hop lookup, but received the same 600 tokens.
  2. Selection was budget-filling, not relevance-gated: observed runs retained
     triples scoring as low as -10.0 on the cross-encoder purely to consume the
     remaining budget, injecting distractors.

v2 addresses both:
  * `plan_size` scales the budget with decomposition complexity.
  * an optional *relative* score floor drops triples far below the best-scoring
    triple for the same query, so a query with little supporting evidence
    returns a short context instead of a padded one.
  * `min_keep` guarantees a non-empty context whenever candidates exist, so the
    floor can never induce a pathological abstention.

Why the floor is RELATIVE and off by default
--------------------------------------------
An absolute floor at 0.0 was tried first and is wrong for this data. Measured
over 1,303 candidate triples from 12 CWQ questions
(`bench/probe_scores.py`), ms-marco-MiniLM scores on short `head | rel | tail`
strings sit far below the range it produces on natural-language passages:

    all candidates    p50 = -8.28   p90 = -0.82   frac >= 0 :  8.7%
    gold-bearing      p50 = -6.74   p90 = +3.29   frac >= 0 : 17.3%

Answer-bearing triples do rank higher on average, but **83% of them still score
below zero**, so any absolute threshold near zero discards most of the evidence
the generator needs. The cross-encoder is usable as a *ranker* here and not as a
calibrated *classifier*. Budget-based top-k selection is therefore the right
mechanism, and the floor is expressed relative to each query's own top score
(`PRUNER_SCORE_MARGIN`), disabled unless explicitly set.

Set HDQA_PRUNER=v1 to restore the fixed-budget behaviour for ablation.
"""

import os
import threading
from typing import Optional

import numpy as np
import torch
from sentence_transformers import CrossEncoder

_cross_encoder: Optional[CrossEncoder] = None
# Serializes predict() across the parallel KG fan-out threads sharing the singleton.
_ce_lock = threading.Lock()

# --- Budget policy defaults (all overridable by env for sweeps) -------------
BASE_TOKEN_BUDGET = int(os.getenv("TOKEN_BUDGET", "600"))
# Additional budget granted per extra plan node, as a fraction of the base.
BUDGET_PER_PLAN_NODE = float(os.getenv("BUDGET_PER_PLAN_NODE", "0.6"))
# Hard ceiling so a pathological plan cannot blow up the context.
MAX_TOKEN_BUDGET = int(os.getenv("MAX_TOKEN_BUDGET", "2400"))
# Relative floor: drop triples scoring more than SCORE_MARGIN below this query's
# best-scoring triple. Disabled by default — see the module docstring for the
# measurement showing absolute thresholds discard most answer-bearing triples.
SCORE_MARGIN = float(os.getenv("PRUNER_SCORE_MARGIN", "inf"))
# Never return an empty context when candidates exist.
MIN_KEEP = int(os.getenv("PRUNER_MIN_KEEP", "5"))


def _best_device() -> str:
    # CPU by default: this cross-encoder scores ~1k pairs/s on CPU (measured
    # equal to MPS), and sharing the MPS pool with SPECTER2 under the hybrid
    # loop caused MPS OOM. Opt in via EMBEDDING_DEVICE.
    return os.getenv("EMBEDDING_DEVICE") or ("cuda" if torch.cuda.is_available() else "cpu")


def _get_cross_encoder() -> CrossEncoder:
    global _cross_encoder
    if _cross_encoder is None:
        model_name = os.getenv("CROSS_ENCODER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")
        device = _best_device()
        print(f"[Pruner] Loading cross-encoder: {model_name} on {device}")
        _cross_encoder = CrossEncoder(model_name, device=device)
    return _cross_encoder


def _estimate_tokens(text: str) -> int:
    """Rough token estimate: words * 1.3 (BPE approximation)."""
    return int(len(text.split()) * 1.3)


def adaptive_budget(plan_size: int, base: int = None) -> int:
    """
    Token budget scaled to decomposition complexity.

    plan_size == 1 (single-hop) yields the base budget; each additional plan
    node adds BUDGET_PER_PLAN_NODE * base, capped at MAX_TOKEN_BUDGET.
    """
    base = BASE_TOKEN_BUDGET if base is None else base
    k = max(1, int(plan_size))
    return int(min(MAX_TOKEN_BUDGET, base * (1.0 + BUDGET_PER_PLAN_NODE * (k - 1))))


def prune(
    triples: list[str],
    query: str,
    token_budget: int = None,
    plan_size: int = 1,
    score_margin: float = None,
    min_keep: int = None,
    legacy: bool = None,
) -> tuple[list[str], dict]:
    """
    Score triples against query with cross-encoder, keep the highest-scoring
    ones within a complexity-adaptive token budget.

    Args:
        triples:      candidate triple strings from the assembled subgraph
        query:        the original user query
        token_budget: explicit budget; if None, derived from plan_size
        plan_size:    number of nodes in the decomposition plan (1 = single-hop)
        score_margin: drop triples scoring more than this far below the query's
                      top-scoring triple. Default inf (no relevance filtering) —
                      the cross-encoder ranks well but is not calibrated on short
                      triples, see module docstring.
        min_keep:     always keep at least this many top-ranked triples
        legacy:       force v1 fixed-budget behaviour (pruner-policy ablation)

    Returns:
        pruned_triples: list of kept triple strings
        stats: dict with full_tokens, pruned_tokens, token_savings, n_total,
               n_kept, budget, plan_size, n_below_floor, top_score, min_kept_score
    """
    if legacy is None:
        legacy = os.getenv("HDQA_PRUNER", "v2").lower() == "v1"
    if score_margin is None:
        score_margin = float("inf") if legacy else SCORE_MARGIN
    if min_keep is None:
        min_keep = 0 if legacy else MIN_KEEP

    if not triples:
        return [], {
            "full_tokens": 0, "pruned_tokens": 0, "token_savings": 0.0,
            "n_total": 0, "n_kept": 0, "budget": 0, "plan_size": plan_size,
            "n_below_floor": 0,
        }

    if token_budget is None:
        token_budget = BASE_TOKEN_BUDGET if legacy else adaptive_budget(plan_size)

    full_token_count = sum(_estimate_tokens(t) for t in triples)

    ce = _get_cross_encoder()
    pairs = [(query, t) for t in triples]
    with _ce_lock:
        scores = ce.predict(pairs).tolist()

    ranked = sorted(zip(scores, triples), key=lambda x: x[0], reverse=True)

    # Relative floor, calibrated per query against its own best triple.
    top_score = ranked[0][0]
    score_floor = -float("inf") if score_margin == float("inf") else top_score - score_margin

    kept: list[str] = []
    kept_scores: list[float] = []
    budget_used = 0
    n_below_floor = 0

    for score, triple in ranked:
        cost = _estimate_tokens(triple)
        # Relevance gate — but honour min_keep so the context is never empty.
        if score < score_floor and len(kept) >= min_keep:
            n_below_floor += 1
            continue
        if budget_used + cost <= token_budget:
            kept.append(triple)
            kept_scores.append(score)
            budget_used += cost

    pruned_token_count = budget_used
    savings = (full_token_count - pruned_token_count) / max(full_token_count, 1)

    stats = {
        "full_tokens": full_token_count,
        "pruned_tokens": pruned_token_count,
        "token_savings": round(savings, 3),
        "n_total": len(triples),
        "n_kept": len(kept),
        "budget": token_budget,
        "plan_size": plan_size,
        "score_margin": score_margin,
        "n_below_floor": n_below_floor,
        "top_score": round(max(scores), 4) if scores else 0.0,
        "min_kept_score": round(min(kept_scores), 4) if kept_scores else 0.0,
    }

    floored = f" | floored={n_below_floor}" if n_below_floor else ""
    print(f"[Pruner] {len(triples)} → {len(kept)} triples | "
          f"{full_token_count} → {pruned_token_count} tokens | "
          f"budget={token_budget} (plan={plan_size}){floored} | "
          f"savings={savings:.1%}")

    return kept, stats
