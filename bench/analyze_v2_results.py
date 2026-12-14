"""
Summarise the audit re-runs in results/v2/ (stdlib only). Prints markdown tables with exact paired tests.

    python3 -I bench/analyze_v2_results.py > docs/revision/R1_V2_RESULTS.md
"""
from __future__ import annotations

import json
import statistics
from math import comb
from pathlib import Path

V2 = Path(__file__).resolve().parent.parent / "results" / "v2"
V1 = Path(__file__).resolve().parent.parent / "results"


def mc(a: int, b: int) -> float:
    n = a + b
    if n == 0:
        return 1.0
    k = min(a, b)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)


def load(name: str, base: Path = V2):
    p = base / name
    return json.loads(p.read_text()) if p.exists() else None


def paired(pq, a, b, key="hit"):
    x = sum(1 for q in pq if q["results"][a][key] and not q["results"][b][key])
    y = sum(1 for q in pq if q["results"][b][key] and not q["results"][a][key])
    return x, y, mc(x, y)


def pct(v, n):
    return f"{100*v/n:.1f}"


def sec_exp1():
    d = load("qwen_exp1_5_cross_backbone_cot.json")
    if not d:
        return
    print("\n## Exp 1/5 (re-run): CoT comparator with 1024-token budget and format-strict scoring\n")
    for ds in ("webqsp", "cwq"):
        pq = d[ds]["per_question"]
        n = len(pq)
        print(f"**{ds.upper()}**, n={n}\n")
        print("| Arm | acc (containment) | acc format-strict | non-compliant % | coverage | LLM calls | avg input tok |")
        print("|---|---:|---:|---:|---:|---:|---:|")
        for arm, s in d[ds]["summary"].items():
            rs = [q["results"][arm] for q in pq]
            print(f"| {arm} | {s['acc']} | {s.get('acc_format_strict','n/a')} | {s.get('format_noncompliance_pct','n/a')} | {s['coverage']} | "
                  f"{statistics.mean(r['llm_calls'] for r in rs):.1f} | {s['avg_input_tokens']} |")
        print("\n| Paired comparison (a vs b) | a-only | b-only | exact McNemar p |\n|---|---:|---:|---:|")
        for a, b in [("HDQA-strict", "CoT + Relation-Guided"), ("HDQA-strict", "CoT + Dense RAG"), ("HDQA-strict", "Dense RAG (matched budget)"),
                     ("HDQA-strict", "No decomposition"), ("HDQA-strict", "IO (no-KG)"), ("HDQA-complementary", "HDQA-strict"),
                     ("HDQA-complementary", "IO (no-KG)")]:
            x, y, p = paired(pq, a, b)
            print(f"| {a} vs {b} | {x} | {y} | {p:.4f} |")
        if "hit_fmt" in pq[0]["results"]["HDQA-strict"]:
            print("\n*Format-strict paired (non-compliant counted as miss):*\n\n| Comparison | a-only | b-only | p |\n|---|---:|---:|---:|")
            for a, b in [("HDQA-strict", "CoT + Relation-Guided"), ("HDQA-complementary", "HDQA-strict"), ("HDQA-strict", "IO (no-KG)")]:
                x, y, p = paired(pq, a, b, key="hit_fmt")
                print(f"| {a} vs {b} | {x} | {y} | {p:.4f} |")
        print()


def sec_exp4():
    d = load("qwen_exp4_kgqagen_stress_predicted_anchors.json")
    if not d:
        return
    o = load("qwen_exp4_kgqagen_stress.json", V1)
    print("\n## Exp 4 (re-run): KGQAGen stress with question-derived (predicted) anchors\n")
    print(f"n={d['n']} (anchor_mode={d.get('anchor_mode')}). Oracle-anchor v1 run: n={o['n'] if o else 'n/a'}.\n")
    print("| Regime | Dense EM | HDQA-strict EM | HDQA-comp EM | strict-vs-dense (a/b, p) | ctx recall dense / strict | oracle-anchor strict EM (v1, first 80) |")
    print("|---|---:|---:|---:|---|---|---:|")
    pq = d["per_question"]
    for r in ("complete_random", "proof75_random", "proof50_random", "complete_hard"):
        s = d["summary"]
        x, y, p = paired(pq, f"{r}__strict", f"{r}__dense")
        ov = o["summary"][f"{r}__strict"]["acc"] if o else "n/a"
        print(f"| {r} | {s[f'{r}__dense']['acc']} | {s[f'{r}__strict']['acc']} | {s[f'{r}__comp']['acc']} | {x}/{y}, p={p:.4f} | "
              f"{s[f'{r}__dense']['gold_recall_context']} / {s[f'{r}__strict']['gold_recall_context']} | {ov} |")
    print(f"\nIO (no-KG) EM: {d['summary']['IO (no-KG)']['acc']}\n")


def _grp(rows, key):
    out = {}
    for r in rows:
        out.setdefault(r[key], []).append(r)
    return out


def sec_dcm_real():
    print("\n## DCM vs Flat-RAG on real benchmarks (same Qwen reader, same items, top_k=20)\n")
    lo = load("qwen_dcm_locomo.json")
    if lo:
        rows = [r for r in lo["per_question"] if not r["is_adversarial"] and "flat_judge_self_qwen" in r]
        if rows:
            print(f"**LoCoMo** answerable n={len(rows)}\n\n| Category | n | DCM F1 | Flat F1 | DCM J(self) | Flat J(self) | DCM-only / Flat-only correct | p |\n|---|---:|---:|---:|---:|---:|---:|---:|")
            for cat, sub in [("overall", rows)] + sorted(_grp(rows, "category").items()):
                x = sum(1 for r in sub if r["judge_self_qwen"] and not r["flat_judge_self_qwen"])
                y = sum(1 for r in sub if r["flat_judge_self_qwen"] and not r["judge_self_qwen"])
                print(f"| {cat} | {len(sub)} | {statistics.mean(r['token_f1'] for r in sub):.1f} | {statistics.mean(r['flat_token_f1'] for r in sub):.1f} | "
                      f"{pct(sum(r['judge_self_qwen'] for r in sub), len(sub))} | {pct(sum(r['flat_judge_self_qwen'] for r in sub), len(sub))} | {x}/{y} | {mc(x, y):.3f} |")
            adv = [r for r in lo["per_question"] if r["is_adversarial"] and "flat_abstained" in r]
            if adv:
                print(f"\nAdversarial abstention: DCM {pct(sum(r['abstained'] for r in adv), len(adv))}% vs Flat {pct(sum(r['flat_abstained'] for r in adv), len(adv))}% (n={len(adv)})")
            print(f"\nStore: {lo['store_stats_aggregate']}\n")
    lm = load("qwen_dcm_longmemeval.json")
    if lm and "flat_judge_self_qwen" in lm["per_question"][0]:
        rows = lm["per_question"]
        print(f"**LongMemEval-S** n={len(rows)}\n\n| Type | n | DCM F1 | Flat F1 | DCM J(self) | Flat J(self) | DCM-only / Flat-only | p |\n|---|---:|---:|---:|---:|---:|---:|---:|")
        for qt, sub in [("overall", rows)] + sorted(_grp(rows, "question_type").items()):
            x = sum(1 for r in sub if r["judge_self_qwen"] and not r["flat_judge_self_qwen"])
            y = sum(1 for r in sub if r["flat_judge_self_qwen"] and not r["judge_self_qwen"])
            print(f"| {qt} | {len(sub)} | {statistics.mean(r['token_f1'] for r in sub):.1f} | {statistics.mean(r['flat_token_f1'] for r in sub):.1f} | "
                  f"{pct(sum(r['judge_self_qwen'] for r in sub), len(sub))} | {pct(sum(r['flat_judge_self_qwen'] for r in sub), len(sub))} | {x}/{y} | {mc(x, y):.3f} |")
        print(f"\nStore (avg per question): raw {lm['overall']['avg_raw_writes']}, active {lm['overall']['avg_active_entries']}, inactive {lm['overall']['avg_inactive_entries']}\n")


def sec_blind():
    for k in (3, 12):
        d = load(f"qwen_dcm_blind_consolidation_k{k}.json")
        if not d:
            continue
        print(f"\n## Blind consolidation benchmark, top_k={k} (no slot labels; hard negatives)\n")
        print(f"LLM extractor stats: {d.get('llm_extractor_stats')}\n")
        tasks = list(next(iter(d["arms"].values()))["qa_by_task"].keys())
        print("| Arm | active/total | KB | conflict P | conflict R | FP (hard-neg etc.) | " + " | ".join(tasks) + " |")
        print("|---|---|---:|---:|---:|---:|" + "---:|" * len(tasks))
        for a, v in d["arms"].items():
            sm, wd = v["store_metrics"], v["write_diagnostics"]
            print(f"| {a} | {sm['active_canonical']}/{sm['total_stored_entries']} | {sm['serialized_kb']} | {wd['conflict_precision']} | {wd['conflict_recall']} | {wd['fp']} | "
                  + " | ".join(str(v["qa_by_task"][t]["subem"]) for t in tasks) + " |")
        n = {t: v for t, v in next(iter(d["arms"].values()))["qa_by_task"].items()}
        print("\nper-task n: " + ", ".join(f"{t}={x['n']}" for t, x in n.items()) + "\n")


def sec_exp23():
    for nm, title in (("qwen_exp2_retrieval_bounds.json", "Exp 2 (re-run)"), ("qwen_exp3_entity_linking.json", "Exp 3 (re-run)")):
        d = load(nm)
        if not d:
            continue
        print(f"\n## {title}\n")
        for ds in ("webqsp", "cwq"):
            if ds not in d:
                continue
            pq = d[ds]["per_question"]
            print(f"**{ds.upper()}** n={len(pq)}\n\n| Config | acc | coverage | retrieved recall | context recall | vs first config (a/b, p) |\n|---|---:|---:|---:|---:|---|")
            names = list(d[ds]["summary"].keys())
            for pol in ("strict", "comp"):
                base = [k for k in names if k.endswith(pol)][0]
                for k in [k for k in names if k.endswith(pol)]:
                    s = d[ds]["summary"][k]
                    x, y, p = paired(pq, base, k) if k != base else (0, 0, 1.0)
                    print(f"| {k} | {s['acc']} | {s['coverage']} | {s.get('gold_recall_retrieved')} | {s.get('gold_recall_context')} | {x}/{y}, p={p:.3f} |")
            print()


def sec_cascade_and_decomp():
    d = load("qwen_exp1_5_cross_backbone_cot.json")
    if not d:
        return
    print("\n## Strict-first cascade (derived from stored arms) and where decomposition helps\n")
    print("Cascade = HDQA-strict answer if it answered, else the complementary answer (tagged fallback). Computed post hoc from the n=200 run; "
          "`_derive_cascade` in `colab_qwen_kgqa.py` produces the same arm in new runs.\n")
    print("| Dataset | Cascade | Strict | Complementary | IO | cascade-vs-IO (a/b, p) | cascade-vs-strict (a/b, p) | fallback used |\n|---|---:|---:|---:|---:|---|---|---:|")
    for ds in ("webqsp", "cwq"):
        pq = d[ds]["per_question"]; n = len(pq)
        R = lambda q, a: q["results"][a]
        casc = [R(q, "HDQA-strict")["hit"] if R(q, "HDQA-strict")["pred"] else R(q, "HDQA-complementary")["hit"] for q in pq]
        io = [R(q, "IO (no-KG)")["hit"] for q in pq]; st = [R(q, "HDQA-strict")["hit"] for q in pq]; cp = [R(q, "HDQA-complementary")["hit"] for q in pq]
        a = sum(1 for x, y in zip(casc, io) if x and not y); b = sum(1 for x, y in zip(casc, io) if y and not x)
        a2 = sum(1 for x, y in zip(casc, st) if x and not y); b2 = sum(1 for x, y in zip(casc, st) if y and not x)
        fb = sum(1 for q in pq if not R(q, "HDQA-strict")["pred"])
        print(f"| {ds} | {pct(sum(casc), n)} | {pct(sum(st), n)} | {pct(sum(cp), n)} | {pct(sum(io), n)} | {a}/{b}, p={mc(a, b):.4f} | {a2}/{b2}, p={mc(a2, b2):.2g} | {fb}/{n} |")
    import re as _re
    rows = []
    for ds in ("webqsp", "cwq"):
        for q in d[ds]["per_question"]:
            R = q["results"]; s_ = R["HDQA-strict"]; n_ = R["No decomposition"]
            rows.append(dict(ds=ds, q=q["question"], plan=len(q["sub_questions"]), s=s_["hit"], n=n_["hit"],
                             sc=bool(s_.get("gold_in_context")), nc=bool(n_.get("gold_in_context"))))
    rel = _re.compile(r"\b(that|which|who|whose|where)\b", _re.I)
    groups = [("all (WebQSP+CWQ)", rows), ("WebQSP", [r for r in rows if r["ds"] == "webqsp"]), ("CWQ", [r for r in rows if r["ds"] == "cwq"]),
              ("plan = 1", [r for r in rows if r["plan"] == 1]), ("plan = 2", [r for r in rows if r["plan"] == 2]), ("plan >= 3", [r for r in rows if r["plan"] >= 3]),
              ("relative clause in question", [r for r in rows if rel.search(r["q"])]),
              ("question >= 14 words", [r for r in rows if len(r["q"].split()) >= 14])]
    print("\nDecomposition vs no decomposition (same retrieval/generator), by subgroup:\n")
    print("| Subgroup | n | strict acc | no-decomp acc | acc a/b, p | gold-in-context a/b, p |\n|---|---:|---:|---:|---|---|")
    for name, sub in groups:
        if len(sub) < 8:
            continue
        a = sum(1 for r in sub if r["s"] and not r["n"]); b = sum(1 for r in sub if r["n"] and not r["s"])
        ca = sum(1 for r in sub if r["sc"] and not r["nc"]); cb = sum(1 for r in sub if r["nc"] and not r["sc"])
        print(f"| {name} | {len(sub)} | {pct(sum(r['s'] for r in sub), len(sub))} | {pct(sum(r['n'] for r in sub), len(sub))} | {a}/{b}, p={mc(a, b):.3f} | {ca}/{cb}, p={mc(ca, cb):.3f} |")
    print()


def sec_metaqa():
    d = load("qwen_exp6_metaqa.json")
    if not d:
        return
    print("\n## Exp 6: MetaQA 2-hop / 3-hop (controlled hop depth)\n")
    for k, v in d.items():
        pq = v["per_question"]; n = len(pq)
        print(f"**{k}**, n={n}, median graph {sorted(q['graph_size'] for q in pq)[n // 2]} triples\n")
        print("| Arm | acc | coverage | gold-in-context % | avg ctx tokens |\n|---|---:|---:|---:|---:|")
        for arm, s_ in v["summary"].items():
            print(f"| {arm} | {s_['acc']} | {s_['coverage']} | {s_.get('gold_recall_context')} | {s_['avg_context_tokens']} |")
        print("\n| Comparison | a-only | b-only | p |\n|---|---:|---:|---:|")
        for a, b in [("HDQA-strict (hops=hop)", "HDQA-strict (hops=2)"), ("HDQA-strict (hops=hop)", "No decomposition"),
                     ("HDQA-strict (hops=hop)", "Dense RAG (matched budget)"), ("HDQA-strict (hops=hop)", "IO (no-KG)"),
                     ("HDQA-cascade (hops=hop)", "IO (no-KG)")]:
            if a in pq[0]["results"] and b in pq[0]["results"]:
                x, y, p_ = paired(pq, a, b)
                print(f"| {a} vs {b} | {x} | {y} | {p_:.4f} |")
        print()


def sec_fc():
    d = load("qwen_dcm_factconsolidation.json")
    if not d:
        return
    print("\n## MemoryAgentBench FactConsolidation (later fact overrides earlier; sub-EM %)\n")
    print("| Context | #facts | Arm | single-hop | multi-hop | active/inactive |\n|---|---:|---|---:|---:|---|")
    for sz, v in d["sizes"].items():
        for arm, ss in v["store_stats"].items():
            print(f"| {sz} | {v['n_facts']} | {arm} | {v['summary'][arm + '__sh']['subem']} | {v['summary'][arm + '__mh']['subem']} | {ss['active_canonical']}/{ss['inactive_superseded']} |")
    print()


if __name__ == "__main__":
    print("# R1 audit re-run results (v2)\n\nGenerated by `bench/analyze_v2_results.py` from `results/v2/*.json`.")
    sec_blind()
    sec_dcm_real()
    sec_exp1()
    sec_cascade_and_decomp()
    sec_exp4()
    sec_exp23()
    sec_metaqa()
    sec_fc()
