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


if __name__ == "__main__":
    print("# R1 audit re-run results (v2)\n\nGenerated by `bench/analyze_v2_results.py` from `results/v2/*.json`.")
    sec_blind()
    sec_dcm_real()
    sec_exp1()
    sec_exp4()
    sec_exp23()
