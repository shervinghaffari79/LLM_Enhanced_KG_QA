"""
Post-hoc efficiency and answer-quality profile of HDQA vs the amendment-17 comparators, from STORED outputs only (no model calls).

    python3 -I bench/analyze_efficiency.py      # reads results/v2, results/v3; writes results/v3/v3_efficiency_profile.json

Status: exploratory and descriptive. None of these metrics was pre-registered; none enters the P1-P3 Holm families, and
the P1-P3 verdicts are unchanged. Every metric is reported for every set, whichever way it falls.

Cost accounting (HDQA vs ToG, same Qwen3.8-27B Q4 reader, same server):
  * calls, input tokens, output tokens as metered by each run.
  * HDQA WebQSP/CWQ runs (Exp 9) did not meter the decomposition call for plan = 1 items.  The call is counted, and its
    tokens are imputed at an UPPER bound: input = ceil(chars(prompt + question) / 3) + 20 (about 33 % above the usual
    4 chars/token), output = 192, the call's max_tokens cap.  For items that fall back to the complementary pass, both
    passes' metered tokens are added, which double-counts the shared decomposition call: both choices overstate HDQA.
  * Latency is NOT compared: ToG ran 8 items in parallel on a shared KV pool, HDQA's runs did not, so wall time per item
    reflects scheduling, not the method.  Output tokens (sequential decoding) and calls (sequential rounds) are the
    hardware-independent proxies.
Answer quality (all systems): KGQA's standard Hits@1 and entity-set precision / recall / F1 under exact match after
SQuAD normalisation (QID suffixes stripped, bench/metric_defs.py), plus "grounded accuracy" = correct under the primary
metric AND gold present in the system's own retrieved evidence.
"""
from __future__ import annotations

import json
import math
import random
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "bench"))
from external_comparators import boot_ci, mcnemar  # noqa: E402
from metric_defs import norm_squad  # noqa: E402

R2, R3 = REPO / "results/v2", REPO / "results/v3"
SEED, B = 16, 10000


def decomp_prompt() -> str:
    src = (REPO / "bench/llm.py").read_text()
    start = src.index('DECOMPOSE_SYSTEM = """') + len('DECOMPOSE_SYSTEM = """')
    return src[start:src.index('"""', start)]


DPROMPT = decomp_prompt()


def decomp_upper(q: str) -> tuple[int, int]:
    return math.ceil(len(DPROMPT + "Question: " + q) / 3) + 20, 192


# ------------------------------------------------------------------ per-item records
def hdqa(name: str) -> dict:
    """key -> {hit, gic, pred, calls, in_tok, out_tok, parametric, answered}"""
    out = {}

    def casc(st, cp):
        return st if st["pred"] else cp

    if name in ("webqsp", "cwq"):
        for it in json.loads((R3 / "v3_exp9_policy.json").read_text())["items_test"]:
            if it["dataset"] != name:
                continue
            st, cp = it["strict"], it["comp"]
            c = casc(st, cp)
            calls = st.get("llm_calls", 1) + (0 if st["pred"] else max(cp.get("llm_calls", 1) - 1, 1))
            i_t = st.get("input_tokens", 0) + (0 if st["pred"] else cp.get("input_tokens", 0))
            o_t = st.get("output_tokens", 0) + (0 if st["pred"] else cp.get("output_tokens", 0))
            if int(it.get("plan", 1)) <= 1:
                di, do = decomp_upper(it["question"])
                calls, i_t, o_t = calls + 1, i_t + di, o_t + do
            out[it["id"]] = {"hit": c["hit"], "gic": int(bool(it.get("gold_in_context"))), "pred": c["pred"], "calls": calls,
                             "in_tok": i_t, "out_tok": o_t, "parametric": int(c.get("source") == "parametric"),
                             "strict_pred": st["pred"], "strict_hit": st["hit"]}
    elif name == "metaqa3":
        for q in json.loads((R2 / "qwen_exp6b_metaqa_predhops.json").read_text())["metaqa3"]["per_question"]:
            st, ca = q["results"]["HDQA-strict (hops=pred)"], q["results"]["HDQA-cascade (hops=pred)"]
            out[q["question"]] = {"hit": ca["hit"], "gic": int(bool(st.get("gold_in_context"))), "pred": ca["pred"],
                                  "calls": ca.get("llm_calls", 0), "in_tok": ca.get("input_tokens", 0),
                                  "out_tok": ca.get("output_tokens", 0), "parametric": int(ca.get("source") == "parametric"),
                                  "strict_pred": st["pred"], "strict_hit": st["hit"]}
    elif name == "kgqagen":
        for q in json.loads((R2 / "qwen_exp4_kgqagen_stress_predicted_anchors.json").read_text())["per_question"][:100]:
            st, cp = q["results"]["complete_random__strict"], q["results"]["complete_random__comp"]
            c = casc(st, cp)
            calls = st.get("llm_calls", 1) + (0 if st["pred"] else max(cp.get("llm_calls", 1) - 1, 1))
            out[q["id"]] = {"hit": c["hit"], "gic": int(bool(st.get("gold_in_context"))), "pred": c["pred"], "calls": calls,
                            "in_tok": st.get("input_tokens", 0) + (0 if st["pred"] else cp.get("input_tokens", 0)),
                            "out_tok": st.get("output_tokens", 0) + (0 if st["pred"] else cp.get("output_tokens", 0)),
                            "parametric": int(c.get("source") == "parametric"), "strict_pred": st["pred"], "strict_hit": st["hit"]}
    return out


def key(name: str, rec: dict) -> str:
    return rec["question"] if name == "metaqa3" else rec["id"]


# ------------------------------------------------------------------ answer-quality metrics
def nset(xs) -> list[str]:
    seen, out = set(), []
    for x in xs or []:
        n = norm_squad(str(x))
        if n and n not in seen:
            seen.add(n); out.append(n)
    return out


def quality(pred, gold) -> dict:
    P, G = nset(pred), set(nset(gold))
    tp = sum(1 for p in P if p in G)
    prec = tp / len(P) if P else 0.0
    rec = tp / len(G) if G else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    # lenient variant (sensitivity): a predicted string matches a gold if either contains the other, so a free-text
    # fallback that mentions the gold is credited (favours ToG's unparsed answers)
    m = lambda p, g: p == g or g in p or p in g  # noqa: E731
    ltp_p = sum(1 for p in P if any(m(p, g) for g in G)); ltp_g = sum(1 for g in G if any(m(p, g) for p in P))
    lp = ltp_p / len(P) if P else 0.0; lr = ltp_g / len(G) if G else 0.0
    lf1 = 2 * lp * lr / (lp + lr) if lp + lr else 0.0
    return {"hits1": int(bool(P) and P[0] in G), "prec": prec, "rec": rec, "f1": f1, "n_pred": len(P), "answered": int(bool(P)),
            "f1_lenient": lf1}


def mean(x) -> float:
    return sum(x) / max(len(x), 1)


def pctl(x, q) -> float:
    s = sorted(x)
    return s[min(len(s) - 1, int(q * len(s)))] if s else 0.0


def sign_test(a, b) -> dict:
    """Exact two-sided sign test on paired values; ties dropped."""
    lo = sum(1 for u, v in zip(a, b) if u < v); hi = sum(1 for u, v in zip(a, b) if u > v)
    n = lo + hi
    p = 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(min(lo, hi) + 1)) / 2 ** n)
    return {"hdqa_lower": lo, "hdqa_higher": hi, "ties": len(a) - n, "p": p}


def boot_mean_diff(a, b) -> list[float]:
    rng, n = random.Random(SEED), len(a)
    d = [u - v for u, v in zip(a, b)]
    st = sorted(sum(d[rng.randrange(n)] for _ in range(n)) / n for _ in range(B))
    return [round(st[int(0.025 * B)], 3), round(st[int(0.975 * B) - 1], 3)]


def boot_ratio_cpc(cost_a, hit_a, cost_b, hit_b) -> list[float]:
    """CI of (HDQA cost per correct answer) / (comparator cost per correct answer), paired item resampling."""
    rng, n, st = random.Random(SEED), len(cost_a), []
    for _ in range(B):
        idx = [rng.randrange(n) for _ in range(n)]
        ha, hb = sum(hit_a[i] for i in idx), sum(hit_b[i] for i in idx)
        if ha and hb:
            st.append((sum(cost_a[i] for i in idx) / ha) / (sum(cost_b[i] for i in idx) / hb))
    st.sort()
    return [round(st[int(0.025 * len(st))], 3), round(st[int(0.975 * len(st)) - 1], 3)]


def holm(ps: list[float]) -> list[float]:
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    adj, run = [0.0] * len(ps), 0.0
    for k, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - k) * ps[i]))
        adj[i] = run
    return adj


def r1(x) -> float:
    return round(x, 1)


def qual_block(Q: list[dict], hits: list[int], gie: list[int]) -> dict:
    return {"acc_primary": r1(100 * mean(hits)), "hits1": r1(100 * mean([q["hits1"] for q in Q])),
            "precision": r1(100 * mean([q["prec"] for q in Q])), "recall": r1(100 * mean([q["rec"] for q in Q])),
            "f1": r1(100 * mean([q["f1"] for q in Q])), "f1_lenient": r1(100 * mean([q["f1_lenient"] for q in Q])), "mean_answers": round(mean([q["n_pred"] for q in Q]), 2),
            "answered": r1(100 * mean([q["answered"] for q in Q])),
            "grounded_acc": r1(100 * mean([h * g for h, g in zip(hits, gie)])),
            "wrong_answers": r1(100 * mean([int(q["answered"] and not h) for q, h in zip(Q, hits)]))}


def paired_quality(QA, QB, ha, hb, ga, gb) -> dict:
    out = {}
    for m in ("hits1",):
        a, b = [q[m] for q in QA], [q[m] for q in QB]
        out[m] = {**mcnemar(a, b), "ci": boot_ci(a, b)}
    a, b = [h * g for h, g in zip(ha, ga)], [h * g for h, g in zip(hb, gb)]
    out["grounded_acc"] = {**mcnemar(a, b), "ci": boot_ci(a, b)}
    fa, fb = [q["f1"] for q in QA], [q["f1"] for q in QB]
    out["f1"] = {"sign": sign_test([-x for x in fa], [-x for x in fb]), "ci_mean_diff_pp": [r1(100 * v) for v in boot_mean_diff(fa, fb)]}
    la, lb = [q["f1_lenient"] for q in QA], [q["f1_lenient"] for q in QB]
    out["f1_lenient"] = {"sign": sign_test([-x for x in la], [-x for x in lb]), "ci_mean_diff_pp": [r1(100 * v) for v in boot_mean_diff(la, lb)]}
    wa, wb = [int(q["answered"] and not h) for q, h in zip(QA, ha)], [int(q["answered"] and not h) for q, h in zip(QB, hb)]
    out["wrong_answers"] = {**mcnemar(wa, wb), "ci": boot_ci(wa, wb)}
    pa, pb = [q["prec"] for q in QA], [q["prec"] for q in QB]
    out["precision"] = {"ci_mean_diff_pp": [r1(100 * v) for v in boot_mean_diff(pa, pb)]}
    return out


# ------------------------------------------------------------------ main
def main() -> None:
    res = {"status": "post hoc, exploratory; not pre-registered; outside the P1-P3 Holm families",
           "decomp_imputation": {"prompt_chars": len(DPROMPT), "rule": "input ceil(chars/3)+20, output 192 (max_tokens cap)"},
           "vs_ToG": [], "vs_RoG": [], "vs_SGR": []}
    # ---------------- ToG: cost + quality
    for name in ("webqsp", "cwq", "metaqa3", "kgqagen"):
        T = json.loads((R3 / f"cmp_tog_{name}.json").read_text()); H = hdqa(name)
        recs = [r for r in T["items"] if key(name, r) in H]
        h = [H[key(name, r)] for r in recs]
        ha, hb = [x["hit"] for x in h], [r["hit"] for r in recs]
        ga, gb = [x["gic"] for x in h], [r["gold_in_evidence"] for r in recs]
        tot_a = [x["in_tok"] + x["out_tok"] for x in h]; tot_b = [r["in_tok"] + r["out_tok"] for r in recs]
        cost = {}
        for lab, A, Bv in (("calls", [x["calls"] for x in h], [r["calls"] for r in recs]),
                           ("in_tok", [x["in_tok"] for x in h], [r["in_tok"] for r in recs]),
                           ("out_tok", [x["out_tok"] for x in h], [r["out_tok"] for r in recs]),
                           ("total_tok", tot_a, tot_b)):
            cost[lab] = {"hdqa": {"mean": r1(mean(A)), "median": pctl(A, .5), "p90": pctl(A, .9), "max": max(A)},
                         "tog": {"mean": r1(mean(Bv)), "median": pctl(Bv, .5), "p90": pctl(Bv, .9), "max": max(Bv)},
                         "ratio_tog_over_hdqa": round(mean(Bv) / max(mean(A), 1e-9), 2),
                         "sign_test": sign_test(A, Bv), "ci_mean_diff": [r1(v) for v in boot_mean_diff(A, Bv)]}
        per_correct = {}
        for lab, A, Bv in (("calls", [x["calls"] for x in h], [r["calls"] for r in recs]), ("total_tok", tot_a, tot_b),
                           ("out_tok", [x["out_tok"] for x in h], [r["out_tok"] for r in recs])):
            per_correct[lab] = {"hdqa": r1(sum(A) / max(sum(ha), 1)), "tog": r1(sum(Bv) / max(sum(hb), 1)),
                                "ratio_hdqa_over_tog": round((sum(A) / sum(ha)) / (sum(Bv) / sum(hb)), 3),
                                "ci_ratio": boot_ratio_cpc(A, ha, Bv, hb)}
        correct_per_10k = {"hdqa": round(1e4 * sum(ha) / sum(tot_a), 2), "tog": round(1e4 * sum(hb) / sum(tot_b), 2)}
        QA = [quality(x["pred"], r["gold"]) for x, r in zip(h, recs)]
        QB = [quality(r["pred"], r["gold"]) for r in recs]
        tog_fallback = [int(r["stop_mode"].startswith(("depth_exhausted", "half_stop"))) for r in recs]
        # selective view: HDQA-strict (abstains) vs ToG restricted to evidence-terminated answers
        s_ans = [x for x in h if x["strict_pred"]]
        t_ev = [r for r, f in zip(recs, tog_fallback) if not f]
        res["vs_ToG"].append({
            "set": name, "n": len(recs), "cost": cost, "cost_per_correct": per_correct, "correct_per_10k_tokens": correct_per_10k,
            "worst_case": {"hdqa_max_calls": max(x["calls"] for x in h), "tog_max_calls": max(r["calls"] for r in recs),
                           "tog_items_over_10_calls": sum(1 for r in recs if r["calls"] > 10)},
            "quality": {"hdqa": qual_block(QA, ha, ga), "tog": qual_block(QB, hb, gb)},
            "paired_quality": paired_quality(QA, QB, ha, hb, ga, gb),
            "memory_fallback": {"hdqa_parametric_answers": r1(100 * mean([x["parametric"] for x in h])),
                                "hdqa_acc_when_parametric": r1(100 * mean([x["hit"] for x in h if x["parametric"]])) if any(x["parametric"] for x in h) else None,
                                "tog_fallback_answers": r1(100 * mean(tog_fallback)),
                                "tog_acc_when_fallback": r1(100 * mean([r["hit"] for r, f in zip(recs, tog_fallback) if f])) if any(tog_fallback) else None},
            "selective": {"hdqa_strict_coverage": r1(100 * len(s_ans) / len(h)),
                          "hdqa_strict_precision_when_answering": r1(100 * mean([x["strict_hit"] for x in s_ans])),
                          "tog_evidence_terminated_coverage": r1(100 * len(t_ev) / len(recs)),
                          "tog_precision_when_evidence_terminated": r1(100 * mean([r["hit"] for r in t_ev])) if t_ev else None}})
    # Holm across the four ToG sets, per post-hoc quality metric (lower wrong-answer rate counts as HDQA's direction)
    fam = {"hits1": lambda r: r["paired_quality"]["hits1"]["p"], "grounded_acc": lambda r: r["paired_quality"]["grounded_acc"]["p"],
           "f1": lambda r: r["paired_quality"]["f1"]["sign"]["p"], "f1_lenient": lambda r: r["paired_quality"]["f1_lenient"]["sign"]["p"],
           "wrong_answers": lambda r: r["paired_quality"]["wrong_answers"]["p"]}
    for m, get in fam.items():
        for row, ph in zip(res["vs_ToG"], holm([get(r) for r in res["vs_ToG"]])):
            row["paired_quality"][m]["p_holm4"] = ph
    # ---------------- RoG: quality only (RoG runs did not meter tokens)
    for name in ("metaqa3", "kgqagen"):
        T = json.loads((R3 / f"cmp_rog_{name}.json").read_text()); H = hdqa(name)
        recs = [r for r in T["items"] if key(name, r) in H]
        h = [H[key(name, r)] for r in recs]
        ha, ga = [x["hit"] for x in h], [x["gic"] for x in h]
        QA = [quality(x["pred"], r["gold"]) for x, r in zip(h, recs)]
        row = {"set": name, "n": len(recs), "hdqa": qual_block(QA, ha, ga)}
        for v in ("released", "relmap"):
            hb, gb = [r[v]["hit"] for r in recs], [r[v]["gold_in_evidence"] for r in recs]
            QB = [quality(r[v]["pred"], r["gold"]) for r in recs]
            row[f"rog_{v}"] = qual_block(QB, hb, gb)
            row[f"paired_vs_{v}"] = paired_quality(QA, QB, ha, hb, ga, gb)
        res["vs_RoG"].append(row)
    # ---------------- SubgraphRAG: same reader, HDQA-budget context; quality + reader cost
    for name in ("webqsp", "cwq"):
        T = json.loads((R3 / f"cmp_sgr_{name}.json").read_text()); H = hdqa(name)
        recs = [r for r in T["items"] if not r.get("missing") and r["id"] in H]
        h = [H[r["id"]] for r in recs]
        ha, ga = [x["hit"] for x in h], [x["gic"] for x in h]
        hb, gb = [r["budget"]["cascade"]["hit"] for r in recs], [r["budget"]["gold_in_context"] for r in recs]
        QA = [quality(x["pred"], r["gold"]) for x, r in zip(h, recs)]
        QB = [quality(r["budget"]["cascade"]["pred"], r["gold"]) for r in recs]
        res["vs_SGR"].append({"set": name, "n": len(recs), "hdqa": qual_block(QA, ha, ga), "sgr_budget": qual_block(QB, hb, gb),
                              "paired": paired_quality(QA, QB, ha, hb, ga, gb),
                              "reader_tokens_note": "context matched by design; SGR's retriever (trained per dataset) is not metered"})
    (R3 / "v3_efficiency_profile.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
