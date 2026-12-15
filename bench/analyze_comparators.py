"""
Amendment 17 analysis (stdlib only): HDQA (stored runs) vs C-ToG, C-RoG and C-SGR on the same items.

    python3 -I bench/analyze_comparators.py            # reads results/v3/cmp_*.json, writes results/v3/v3_comparators_summary.json

Reading rule (amendment 16): Holm p < 0.05 -> better / worse; else "comparable" if the 95 % paired bootstrap CI lies within +-5 pp;
else "not distinguishable at n = 100".  Items are matched by question id (WebQSP, CWQ, KGQAGen) or question text (MetaQA).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "bench"))
from external_comparators import boot_ci, mcnemar  # noqa: E402

R2, R3 = REPO / "results/v2", REPO / "results/v3"


def holm(ps: list[float]) -> list[float]:
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    adj, run = [0.0] * len(ps), 0.0
    for k, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - k) * ps[i]))
        adj[i] = run
    return adj


def verdict(p_holm: float, ci: list[float], a: float, b: float) -> str:
    if p_holm < 0.05:
        return "HDQA better" if a > b else "HDQA worse"
    if -5 <= ci[0] and ci[1] <= 5:
        return "comparable"
    return "not distinguishable at n = 100"


def hdqa(name: str) -> dict:
    """key -> {strict, cascade, gic, calls, in_tok}"""
    out = {}
    if name in ("webqsp", "cwq"):
        for it in json.loads((R3 / "v3_exp9_policy.json").read_text())["items_test"]:
            if it["dataset"] != name:
                continue
            st, cp = it["strict"], it["comp"]
            casc = st if st["pred"] else cp
            calls = st.get("llm_calls", 1) + (0 if st["pred"] else max(cp.get("llm_calls", 1) - 1, 1))
            calls += 1 if int(it.get("plan", 1)) <= 1 else 0   # Exp 9 counts the decomposition call only for plans > 1; it always runs
            out[it["id"]] = {"strict": st["hit"], "cascade": casc["hit"], "gic": int(bool(it.get("gold_in_context"))),
                             "calls": calls, "in_tok": st.get("input_tokens", 0) + (0 if st["pred"] else cp.get("input_tokens", 0))}
    elif name == "metaqa3":
        for q in json.loads((R2 / "qwen_exp6b_metaqa_predhops.json").read_text())["metaqa3"]["per_question"]:
            st, ca = q["results"]["HDQA-strict (hops=pred)"], q["results"]["HDQA-cascade (hops=pred)"]
            out[q["question"]] = {"strict": st["hit"], "cascade": ca["hit"], "gic": int(bool(st.get("gold_in_context"))),
                                  "calls": ca.get("llm_calls", 0), "in_tok": ca.get("input_tokens", 0)}
    elif name == "kgqagen":
        for q in json.loads((R2 / "qwen_exp4_kgqagen_stress_predicted_anchors.json").read_text())["per_question"][:100]:
            st, cp = q["results"]["complete_random__strict"], q["results"]["complete_random__comp"]
            casc = st if st["pred"] else cp
            calls = st.get("llm_calls", 1) + (0 if st["pred"] else max(cp.get("llm_calls", 1) - 1, 1))
            out[q["id"]] = {"strict": st["hit"], "cascade": casc["hit"], "gic": int(bool(st.get("gold_in_context"))),
                            "calls": calls, "in_tok": st.get("input_tokens", 0) + (0 if st["pred"] else cp.get("input_tokens", 0))}
    return out


def key(name: str, rec: dict) -> str:
    return rec["question"] if name == "metaqa3" else rec["id"]


def pct(x: list[int]) -> float:
    return round(100 * sum(x) / max(len(x), 1), 1)


def pair(H: dict, recs: list[dict], name: str, get) -> tuple[list[int], list[int], list[int], int]:
    a, b, gic, miss = [], [], [], 0
    for r in recs:
        h = H.get(key(name, r))
        if h is None:
            miss += 1
            continue
        a.append(h["cascade"]); b.append(get(r)); gic.append(h["gic"])
    return a, b, gic, miss


def main() -> None:
    res = {"primary": {}, "secondary": {}, "not_run": []}
    # ---------------- P1: HDQA-cascade vs ToG
    p1 = []
    for name in ("webqsp", "cwq", "metaqa3", "kgqagen"):
        f = R3 / f"cmp_tog_{name}.json"
        if not f.exists():
            invalid = R3 / f"cmp_tog_{name}_INVALID_freebase_mode.json"
            res["not_run"].append(f"C-ToG {name}" + (" (run invalid: Freebase-mode parser on Wikidata labels; amendment 17c)" if invalid.exists() else ""))
            continue
        T = json.loads(f.read_text()); H = hdqa(name)
        recs = [r for r in T["items"] if key(name, r) in H]
        a = [H[key(name, r)]["cascade"] for r in recs]; s = [H[key(name, r)]["strict"] for r in recs]
        b = [r["hit"] for r in recs]; bb = [r["hit_braces_only"] for r in recs]
        m = mcnemar(a, b)
        p1.append({"set": name, "n": len(recs), "n_unmatched": len(T["items"]) - len(recs), "hdqa_cascade": pct(a), "hdqa_strict": pct(s),
                   "tog": pct(b), "tog_braces_only": pct(bb), **m, "ci_cascade_minus_tog": boot_ci(a, b),
                   "strict_vs_tog": {**mcnemar(s, b), "ci": boot_ci(s, b)},
                   "gold_in_evidence": {"hdqa": pct([H[key(name, r)]["gic"] for r in recs]), "tog": pct([r["gold_in_evidence"] for r in recs])},
                   "cost": {"tog_calls": round(sum(r["calls"] for r in recs) / max(len(recs), 1), 2),
                            "tog_in_tok": round(sum(r["in_tok"] for r in recs) / max(len(recs), 1)),
                            "hdqa_calls": round(sum(H[key(name, r)]["calls"] for r in recs) / max(len(recs), 1), 2),
                            "hdqa_in_tok": round(sum(H[key(name, r)]["in_tok"] for r in recs) / max(len(recs), 1))},
                   "tog_stop_modes": T.get("stop_modes"), "tog_llm_errors": sum(r.get("errors", 0) for r in recs)})
    # P1's pre-registered family is four sets; a set without a valid run enters Holm as p = 1 (conservative)
    p1_ps = [r["p"] for r in p1] + [1.0] * (4 - len(p1))
    for row, ph in zip(p1, holm(p1_ps)):
        row["p_holm"] = ph; row["verdict"] = verdict(ph, row["ci_cascade_minus_tog"], row["hdqa_cascade"], row["tog"])
    res["primary"]["P1_cascade_vs_ToG"] = p1
    # ---------------- P2: HDQA-cascade vs RoG (released)
    p2, sec_map = [], []
    for name in ("metaqa3", "kgqagen"):
        f = R3 / f"cmp_rog_{name}.json"
        if not f.exists():
            res["not_run"].append(f"C-RoG {name}"); continue
        T = json.loads(f.read_text()); H = hdqa(name)
        recs = [r for r in T["items"] if key(name, r) in H]
        a = [H[key(name, r)]["cascade"] for r in recs]; s = [H[key(name, r)]["strict"] for r in recs]
        b = [r["released"]["hit"] for r in recs]; c = [r["relmap"]["hit"] for r in recs]
        p2.append({"set": name, "n": len(recs), "hdqa_cascade": pct(a), "hdqa_strict": pct(s), "rog_released": pct(b), **mcnemar(a, b),
                   "ci_cascade_minus_rog": boot_ci(a, b), "strict_vs_rog": {**mcnemar(s, b), "ci": boot_ci(s, b)},
                   "rog_items_with_paths": pct([int(r["released"]["n_paths"] > 0) for r in recs]),
                   "gold_in_evidence": {"hdqa": pct([H[key(name, r)]["gic"] for r in recs]), "rog": pct([r["released"]["gold_in_evidence"] for r in recs])}})
        sec_map.append({"set": name, "rog_relmap": pct(c), "items_with_paths": pct([int(r["relmap"]["n_paths"] > 0) for r in recs]),
                        "cascade_vs_relmap": {**mcnemar(a, c), "ci": boot_ci(a, c)},
                        "gold_in_evidence_relmap": pct([r["relmap"]["gold_in_evidence"] for r in recs])})
    for row, ph in zip(p2, holm([r["p"] for r in p2])):
        row["p_holm"] = ph; row["verdict"] = verdict(ph, row["ci_cascade_minus_rog"], row["hdqa_cascade"], row["rog_released"])
    res["primary"]["P2_cascade_vs_RoG_released"] = p2
    res["secondary"]["RoG_relation_mapping"] = sec_map
    # ---------------- P3: HDQA retrieval vs SubgraphRAG retrieval, same reader, cascade, HDQA budget
    p3, sec_100 = [], []
    for name in ("webqsp", "cwq"):
        f = R3 / f"cmp_sgr_{name}.json"
        if not f.exists():
            res["not_run"].append(f"C-SGR {name}"); continue
        T = json.loads(f.read_text()); H = hdqa(name)
        recs = [r for r in T["items"] if not r.get("missing") and r["id"] in H]
        a = [H[r["id"]]["cascade"] for r in recs]; s = [H[r["id"]]["strict"] for r in recs]
        b = [r["budget"]["cascade"]["hit"] for r in recs]; bs = [r["budget"]["strict"]["hit"] for r in recs]
        c = [r["top100"]["cascade"]["hit"] for r in recs]; cs = [r["top100"]["strict"]["hit"] for r in recs]
        p3.append({"set": name, "n": len(recs), "n_missing_scores": sum(1 for r in T["items"] if r.get("missing")),
                   "hdqa_cascade": pct(a), "sgr_budget_cascade": pct(b), **mcnemar(a, b), "ci_hdqa_minus_sgr": boot_ci(a, b),
                   "strict": {"hdqa": pct(s), "sgr_budget": pct(bs), **mcnemar(s, bs), "ci": boot_ci(s, bs)},
                   "gold_in_context": {"hdqa": pct([H[r["id"]]["gic"] for r in recs]), "sgr_budget": pct([r["budget"]["gold_in_context"] for r in recs]),
                                       "sgr_top100": pct([r["top100"]["gold_in_context"] for r in recs])},
                   "context_tokens": {"sgr_budget": round(sum(r["budget"]["context_tokens"] for r in recs) / max(len(recs), 1)),
                                      "sgr_top100": round(sum(r["top100"]["context_tokens"] for r in recs) / max(len(recs), 1))}})
        sec_100.append({"set": name, "sgr_top100_cascade": pct(c), "sgr_top100_strict": pct(cs),
                        "cascade_vs_top100": {**mcnemar(a, c), "ci": boot_ci(a, c)}, "strict_vs_top100": {**mcnemar(s, cs), "ci": boot_ci(s, cs)}})
    for row, ph in zip(p3, holm([r["p"] for r in p3])):
        row["p_holm"] = ph; row["verdict"] = verdict(ph, row["ci_hdqa_minus_sgr"], row["hdqa_cascade"], row["sgr_budget_cascade"])
    res["primary"]["P3_retrieval_vs_SGR_at_HDQA_budget"] = p3
    res["secondary"]["SGR_top100"] = sec_100
    (R3 / "v3_comparators_summary.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
