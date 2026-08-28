"""
KGQA metrics aligned with KELDaR / RoG evaluation on WebQSP & CWQ.

- Hit / EM : a prediction is correct if ANY gold answer string appears in the
             model output (case/punctuation-normalized containment). This is the
             "Exact Match" used in KELDaR Table 2 and RoG's Hits@1.
- F1       : set-overlap F1 between predicted entities and gold entities
             (RoG also reports F1; handles multi-answer CWQ questions).
- Wilson 95% CI for the Hit/EM proportion (thesis-grade significance).
"""

import math
import re


def normalize(s: str) -> str:
    s = s.lower().strip()
    s = re.sub(r"[^\w\s]", " ", s)
    s = re.sub(r"\b(the|a|an)\b", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def hit(pred_text: str, pred_entities: list[str], gold: list[str]) -> int:
    """1 if any gold answer is matched (containment in output OR in a parsed entity)."""
    npred_text = normalize(pred_text)
    npred_ents = [normalize(p) for p in pred_entities]
    for g in gold:
        ng = normalize(g)
        if not ng:
            continue
        if ng in npred_text or any(ng == pe or ng in pe or pe in ng for pe in npred_ents):
            return 1
    return 0


def f1(pred_entities: list[str], gold: list[str]) -> float:
    """Greedy set-overlap F1 with relaxed (substring) entity matching."""
    P = [normalize(p) for p in pred_entities if normalize(p)]
    G = [normalize(g) for g in gold if normalize(g)]
    if not P and not G:
        return 1.0
    if not P or not G:
        return 0.0

    def matches(a, b):
        return a == b or a in b or b in a

    matched_gold = set()
    tp = 0
    for p in P:
        for j, g in enumerate(G):
            if j not in matched_gold and matches(p, g):
                matched_gold.add(j)
                tp += 1
                break
    precision = tp / len(P)
    recall = len(matched_gold) / len(G)
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def citation_faithfulness(cited: list[str], retrieved: list[str], n_invalid: int = 0) -> float:
    """
    Fraction of the model's citations that resolve to triples actually present
    in the retrieved context. `n_invalid` carries citations whose index fell
    outside the context (already dropped from `cited` during resolution).

    Returns 1.0 when the model cited nothing — an abstention is vacuously
    faithful; pair this with citation_rate() so abstentions are visible.
    """
    total = len(cited) + n_invalid
    if total == 0:
        return 1.0
    retrieved_set = set(retrieved)
    faithful = sum(1 for t in cited if t in retrieved_set)
    return faithful / total


def answer_groundedness(pred_entities: list[str], context: list[str]) -> float:
    """
    Fraction of predicted answer entities whose surface form appears somewhere
    in the retrieved context. This is the hallucination measure that matters for
    recommendation: an entity the graph never surfaced was invented.

    Undefined (returns 0.0) when nothing was predicted.
    """
    if not pred_entities:
        return 0.0
    blob = normalize(" ".join(context))
    grounded = sum(1 for p in pred_entities if normalize(p) and normalize(p) in blob)
    return grounded / len(pred_entities)


def percentile(values: list[float], q: float) -> float:
    """Linear-interpolated percentile; q in [0, 100]."""
    if not values:
        return 0.0
    s = sorted(values)
    if len(s) == 1:
        return s[0]
    pos = (len(s) - 1) * (q / 100.0)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return s[lo]
    return s[lo] + (s[hi] - s[lo]) * (pos - lo)


def mcnemar(hits_a: list[int], hits_b: list[int]) -> dict:
    """
    Continuity-corrected McNemar test for two systems evaluated on the SAME
    questions. This is the correct test for paired ablation comparisons —
    overlapping Wilson intervals do not establish absence of a difference.

    Returns n_a_only, n_b_only, chi2, p, and the direction.
    """
    if len(hits_a) != len(hits_b):
        raise ValueError("paired test requires equal-length hit vectors")
    n_a = sum(1 for a, b in zip(hits_a, hits_b) if a == 1 and b == 0)
    n_b = sum(1 for a, b in zip(hits_a, hits_b) if a == 0 and b == 1)
    discordant = n_a + n_b
    if discordant == 0:
        return {"n_a_only": 0, "n_b_only": 0, "chi2": 0.0, "p": 1.0,
                "significant": False, "direction": "identical"}
    chi2 = (abs(n_a - n_b) - 1) ** 2 / discordant
    p = math.erfc(math.sqrt(chi2 / 2))  # survival function of chi2(1)
    return {
        "n_a_only": n_a, "n_b_only": n_b,
        "chi2": round(chi2, 3), "p": p,
        "significant": p < 0.05,
        "direction": "a_better" if n_a > n_b else ("b_better" if n_b > n_a else "tie"),
    }


def selective_metrics(records: list[dict]) -> dict:
    """
    Selective-prediction view: a system that abstains is not simply "wrong".

    coverage          fraction of questions answered (non-empty prediction)
    selective_acc     accuracy restricted to answered questions
    risk              1 - selective_acc (error rate when the system commits)

    Reporting these alongside EM is what separates principled abstention from
    a recall failure, and it is the defence against "the no-KG baseline scores
    higher": that baseline answers everything at far lower precision.
    """
    n = len(records)
    if n == 0:
        return {"coverage": 0.0, "selective_acc": 0.0, "risk": 1.0, "n_answered": 0}
    answered = [r for r in records if r.get("pred")]
    n_ans = len(answered)
    sel = (sum(r["hit"] for r in answered) / n_ans) if n_ans else 0.0
    return {
        "coverage": round(100 * n_ans / n, 1),
        "selective_acc": round(100 * sel, 1),
        "risk": round(100 * (1 - sel), 1),
        "n_answered": n_ans,
    }


def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score 95% confidence interval for a binomial proportion."""
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def aggregate(records: list[dict]) -> dict:
    """records: list of {hit:int, f1:float, ...}. Returns EM/F1 with CI + efficiency."""
    n = len(records)
    if n == 0:
        return {"n": 0, "em": 0.0, "f1": 0.0, "em_ci": (0.0, 0.0)}
    k = sum(r["hit"] for r in records)
    em = k / n
    lo, hi = wilson_ci(k, n)

    def avg(key, default=0):
        return round(sum(r.get(key, default) for r in records) / n, 1)

    lat = [r.get("latency_s", 0.0) for r in records]
    out = {
        "n": n,
        "em": round(100 * em, 1),
        "em_ci": (round(100 * lo, 1), round(100 * hi, 1)),
        "f1": round(100 * sum(r["f1"] for r in records) / n, 1),
        "avg_context_tokens": avg("context_tokens"),
        "avg_input_tokens": avg("input_tokens"),
        "avg_output_tokens": avg("output_tokens"),
        "avg_llm_calls": avg("llm_calls"),
        "avg_latency_s": avg("latency_s"),
        # Latency is heavily right-skewed (observed singles at 107s/212s/273s
        # against a ~7s mean) — reporting only the mean understates the tail.
        "p50_latency_s": round(percentile(lat, 50), 1),
        "p95_latency_s": round(percentile(lat, 95), 1),
        "p99_latency_s": round(percentile(lat, 99), 1),
        "max_latency_s": round(max(lat), 1) if lat else 0.0,
        "avg_token_savings": round(100 * sum(r.get("token_savings", 0.0) for r in records) / n, 1),
    }
    out.update(selective_metrics(records))

    # Provenance metrics — only meaningful for configs that retrieve context.
    faith = [r["faithfulness"] for r in records if r.get("faithfulness") is not None]
    ground = [r["groundedness"] for r in records if r.get("groundedness") is not None]
    if faith:
        out["faithfulness"] = round(100 * sum(faith) / len(faith), 1)
    if ground:
        out["groundedness"] = round(100 * sum(ground) / len(ground), 1)
    cited_any = [r for r in records if r.get("n_cited") is not None]
    if cited_any:
        out["citation_rate"] = round(
            100 * sum(1 for r in cited_any if r["n_cited"] > 0) / len(cited_any), 1
        )
        out["avg_cited"] = round(sum(r["n_cited"] for r in cited_any) / len(cited_any), 1)
    return out
