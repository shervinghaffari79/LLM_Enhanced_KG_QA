"""
Summarise the audit re-runs in results/v2/ (stdlib only). Prints markdown tables with exact paired tests.

    python3 -I bench/analyze_v2_results.py > docs/revision/R1_V2_RESULTS.md
"""
from __future__ import annotations

import json
import statistics
from math import comb
from pathlib import Path

import os
V2 = Path(os.environ.get("V2_DIR") or Path(__file__).resolve().parent.parent / "results" / "v2")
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
    for k, fn in [(k, f) for k in (3, 12) for f in (f"qwen_dcm_blind_consolidation_k{k}.json", f"qwen_dcm_blind_history_k{k}.json")]:
        d = load(fn)
        if not d:
            continue
        print(f"\n## Blind consolidation benchmark, top_k={k} (no slot labels; hard negatives) [{fn}]\n")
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


def sec_blind_learned():
    """Blind benchmark with the learned (fine-tuned NLI) pair classifier on the write path, trained only on the slot-/entity-disjoint luna set."""
    for k in (3, 12):
        fn = f"qwen_dcm_blind_learned_k{k}.json"
        d = load(fn)
        if not d:
            continue
        arms = d["arms"]
        names = list(arms)
        tasks = list(arms[names[0]]["qa_by_task"].keys())
        print(f"\n## Blind consolidation benchmark with a learned write-path classifier, top_k={k} [{fn}]\n")
        print("| Arm | active/total | conflict P | conflict R | conflict F1 | false forgetting % (FP / hard negatives+other) | avg reader tokens | " + " | ".join(tasks) + " |")
        print("|---|---|---:|---:|---:|---:|---:|" + "---:|" * len(tasks))
        for a, v in arms.items():
            sm, wd = v["store_metrics"], v["write_diagnostics"]
            toks = statistics.mean(q["input_tokens"] for q in v["per_question"])
            print(f"| {a} | {sm['active_canonical']}/{sm['total_stored_entries']} | {wd['conflict_precision']} | {wd['conflict_recall']} | {wd['conflict_f1']} | "
                  f"{wd['false_forgetting_rate_pct']} ({wd['fp']}/{wd['fp'] + wd['tn']}) | {toks:.0f} | " + " | ".join(str(v["qa_by_task"][t]["subem"]) for t in tasks) + " |")
        print("\nPaired exact McNemar per task (A-only / B-only; same 240 questions):\n")
        print("| contrast | " + " | ".join(tasks) + " |")
        print("|---|" + "---|" * len(tasks))
        for a, b in [(names[i], names[j]) for i, j in ((1, 0), (2, 1), (2, 0)) if len(names) > max(i, j)]:
            cells = []
            for t in tasks:
                pa = [q for q in arms[a]["per_question"] if q["task"] == t]
                pb = [q for q in arms[b]["per_question"] if q["task"] == t]
                x = sum(1 for u, w in zip(pa, pb) if u["subem"] and not w["subem"])
                y = sum(1 for u, w in zip(pa, pb) if w["subem"] and not u["subem"])
                cells.append(f"{x}/{y} (p={mc(x, y):.3f})")
            print(f"| {a} vs {b} | " + " | ".join(cells) + " |")
    print()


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


def sec_metaqa_predhops():
    d = load("qwen_exp6b_metaqa_predhops.json")
    if not d:
        return
    print("\n## Exp 6b: MetaQA with predicted hop depth, budget-matched (amendment 15; fresh seed-31 items)\n")
    print("Primary (pre-registered, single test): HDQA-strict (hops=pred) vs Dense RAG (budget = HDQA), 3-hop, exact McNemar.\n")
    for k, v in d.items():
        pq = v["per_question"]; n = len(pq)
        print(f"**{k}**, n={n}, hop depth predicted correctly for {v.get('hops_pred_correct_pct')}% of questions\n")
        print("| Arm | acc | coverage | gold-in-context % | avg ctx tokens |\n|---|---:|---:|---:|---:|")
        for arm, s_ in v["summary"].items():
            print(f"| {arm} | {s_['acc']} | {s_['coverage']} | {s_.get('gold_recall_context')} | {s_['avg_context_tokens']} |")
        print("\n| Comparison | a-only | b-only | p |\n|---|---:|---:|---:|")
        s = "HDQA-strict (hops=pred)"
        for b in ["Dense RAG (budget = HDQA)", "No decomposition (hops=pred, budget = HDQA)",
                  "HDQA-complementary (hops=pred)", "HDQA-cascade (hops=pred)"]:
            if s in pq[0]["results"] and b in pq[0]["results"]:
                x, y, p_ = paired(pq, s, b)
                print(f"| {s} vs {b} | {x} | {y} | {p_:.4f} |")
        a = "HDQA-cascade (hops=pred)"; b = "Dense RAG (budget = HDQA)"
        if a in pq[0]["results"] and b in pq[0]["results"]:
            x, y, p_ = paired(pq, a, b)
            print(f"| {a} vs {b} | {x} | {y} | {p_:.4f} |")
        print()


def sec_fc():
    d = load("qwen_dcm_factconsolidation.json")
    if not d:
        return
    print("\n## MemoryAgentBench FactConsolidation (later fact overrides earlier; sub-EM %)\n")
    tks = d.get("top_ks") or [None]
    print("| Context | #facts | Arm | k | single-hop | multi-hop | active/inactive |\n|---|---:|---|---:|---:|---:|---|")
    for sz, v in d["sizes"].items():
        arms = list(v["store_stats"].keys())
        for arm in arms:
            ss = v["store_stats"][arm]
            for k in tks:
                sfx = f"__k{k}" if k else ""
                try:
                    sh, mh = v["summary"][f"{arm}__sh{sfx}"], v["summary"][f"{arm}__mh{sfx}"]
                except KeyError:
                    continue
                print(f"| {sz} | {v['n_facts']} | {arm} | {k} | {sh['subem']} (n={sh['n']}) | {mh['subem']} (n={mh['n']}) | {ss['active_canonical']}/{ss['inactive_superseded']} |")
    # paired tests vs Flat-RAG, per (size, kind, k)
    print("\nPaired sub-EM > 0 differences vs Flat-RAG (exact McNemar on correct/incorrect at sub-EM>=1):\n")
    print("| Context | kind | k | arm | arm acc | Flat acc | a/b | p |\n|---|---|---:|---|---:|---:|---|---:|")
    for sz, v in d["sizes"].items():
        rec = {}
        for r in v["per_question"]:
            rec.setdefault((r["kind"], r.get("k"), r["arm"]), []).append(r)
        for (kind, k, arm), rs in sorted(rec.items(), key=lambda x: str(x[0])):
            if arm == "Flat-RAG":
                continue
            base = rec.get((kind, k, "Flat-RAG"))
            if not base or len(base) != len(rs):
                continue
            a = sum(1 for x, y in zip(rs, base) if x["subem"] and not y["subem"]); b = sum(1 for x, y in zip(rs, base) if y["subem"] and not x["subem"])
            print(f"| {sz} | {kind} | {k} | {arm} | {pct(sum(1 for x in rs if x['subem']), len(rs))} | {pct(sum(1 for x in base if x['subem']), len(base))} | {a}/{b} | {mc(a, b):.3f} |")
    print()


def sec_exp7():
    d = load("qwen_exp7_decomp_matched.json")
    if not d:
        return
    pq = d["per_question"]
    print("\n## Exp 7: matched-budget decomposition control (held-out CWQ items 200..)\n")
    print(f"n={d['n']}; {d.get('dataset')}. Same retrieval, pruner, generator and strict policy; only the plan (decomposed vs single question) and the token budget differ.\n")
    print("| Arm | acc | fmt-strict | gold-in-context | avg ctx tokens |\n|---|---:|---:|---:|---:|")
    for a, v in d["summary"].items():
        print(f"| {a} | {v['acc']} | {v.get('acc_format_strict')} | {v.get('gold_recall_context')} | {v['avg_context_tokens']} |")
    def sub(pred):
        return [q for q in pq if pred(q)]
    groups = [("all", pq), ("plan >= 2", sub(lambda q: len(q["sub_questions"]) >= 2)), ("plan = 1", sub(lambda q: len(q["sub_questions"]) == 1))]
    pairs = [("decomp @adaptive", "no-decomp @adaptive (matched)"), ("decomp @600", "no-decomp @600"), ("decomp @1000", "no-decomp @1000"),
             ("decomp @adaptive", "dense @adaptive (matched)"), ("decomp @1000", "dense @1000"), ("decomp @adaptive", "IO (no-KG)")]
    rows = []
    for gname, qs in groups:
        for x_, y_ in pairs:
            if not qs:
                continue
            for key, lab in (("hit", "accuracy"), ("gold_in_context", "gold-in-context")):
                try:
                    a = sum(1 for q in qs if q["results"][x_][key] and not q["results"][y_][key]); b = sum(1 for q in qs if q["results"][y_][key] and not q["results"][x_][key])
                except KeyError:
                    continue
                rows.append((gname, len(qs), x_, y_, lab, a, b, mc(a, b)))
    print("\nPaired comparisons (exact McNemar; Holm-adjusted p over the PRE-REGISTERED primary family = plan>=2, accuracy, "
          "decomp@{adaptive,600,1000} vs no-decomp at the same budget):\n")
    prim = [r for r in rows if r[0] == "plan >= 2" and r[4] == "accuracy" and r[3].startswith("no-decomp")]
    ps = sorted(r[7] for r in prim)
    def holm(p):
        m = len(ps); k = ps.index(p)
        return min(1.0, max((m - i) * ps[i] for i in range(k + 1)))
    print("| Subgroup | n | A | B | metric | A-only / B-only | p | Holm p (primary) |\n|---|---:|---|---|---|---|---:|---:|")
    for r in rows:
        hp = f"{holm(r[7]):.3f}" if r in prim else ""
        print(f"| {r[0]} | {r[1]} | {r[2]} | {r[3]} | {r[4]} | {r[5]}/{r[6]} | {r[7]:.3f} | {hp} |")
    print()


def sec_luna():
    d = load("qwen_dcm_luna_conflict.json")
    l = load("learned_conflict_router.json")
    if not d and not l:
        return
    print("\n## Write-path conflict detection on an independent gpt-6-luna-authored set (Wilson 95% CIs)\n")
    if d:
        print(f"Generator: {d['generator']}; {d['n_entities']} entities, {d['n_writes']} writes (1 update, 3 hard negatives, 1 coexisting fact each). "
              f"Closed-schema stats {d['closed_stats']}; open-schema stats {d['open_stats']}.\n")
    print("| Write-path detector | precision | recall | false forgetting | FF on hard negatives | FF on coexisting |\n|---|---|---|---|---|---|")
    def row(name, v):
        bk = v["by_negative_kind"]
        print(f"| {name} | {v['precision']} {v['precision_ci95']} | {v['recall']} {v['recall_ci95']} | {v['false_forgetting_pct']}% {v['false_forgetting_ci95']} | "
              f"{bk['hard_negative']['wrongly_superseded']}/{bk['hard_negative']['n']} | {bk['coexisting']['wrongly_superseded']}/{bk['coexisting']['n']} |")
    if d:
        for n_, v in d["arms"].items():
            row(n_, v)
    if l:
        print(f"\nLearned pair classifiers (train: {l['n_train_pairs']} pairs / {l['n_train_positives']} positives from a slot- and entity-DISJOINT luna set; threshold fixed at {l['threshold']}):\n")
        print("| Detector | precision | recall | false forgetting | FF on hard negatives | FF on coexisting |\n|---|---|---|---|---|---|")
        for n_, v in l["arms"].items():
            if "seeds" in v:
                for r in v["seeds"]:
                    row(f"{n_} seed {r['seed']}", r)
            else:
                row(n_, v)
    print()


def sec_attribution():
    d = load("qwen_exp1_5_cross_backbone_cot.json")
    if not d:
        return
    print("\n## Error attribution from the SHIPPED pipeline's own logs (v2 harness)\n")
    print("Each stage flag (`gold_in_retrieved`, `gold_in_context`) is logged inside the same `_retrieve_and_prune` call that produced the answer, so "
          "unlike `bench/revision_diagnostics.py` (which re-runs `typed_retrieve` on the full question only, not per sub-question, and calls the "
          "pruner separately) it cannot diverge from the decomposed pipeline. Hierarchical first-failure attribution; n=200 per dataset.\n")
    print("| Dataset | Arm | correct | abstained (strict, answerable context) | gold not retrieved | retrieved, pruned out | in context but wrong/abstained |\n|---|---|---:|---:|---:|---:|---:|")
    for ds in ("webqsp", "cwq"):
        pq = d[ds]["per_question"]
        for arm in ("HDQA-strict", "No decomposition", "HDQA-complementary"):
            if "gold_in_retrieved" not in pq[0]["results"][arm]:
                continue
            c = {"ok": 0, "nr": 0, "pr": 0, "rd": 0}
            for q in pq:
                r = q["results"][arm]
                if r["hit"]:
                    c["ok"] += 1
                elif not r.get("gold_in_retrieved"):
                    c["nr"] += 1
                elif not r.get("gold_in_context"):
                    c["pr"] += 1
                else:
                    c["rd"] += 1
            n = len(pq)
            ab = sum(1 for q in pq if not q["results"][arm]["pred"] and q["results"][arm].get("gold_in_context"))
            print(f"| {ds} | {arm} | {pct(c['ok'], n)} | {ab} | {pct(c['nr'], n)} | {pct(c['pr'], n)} | {pct(c['rd'], n)} |")
    print()


def sec_dedup():
    d = load("dedup_audit.json")
    if not d:
        return
    print("\n## Dedup precision on the synthetic consolidation benchmark (415 writes: 40 labelled duplicates, 200 background distractors)\n")
    print("The 220 \"merges\" of the original ablation = 40 true duplicates + 180 FALSE merges of distinct templated background facts "
          "(`attended <x> session number 120 discussing quarterly milestone 3` collapsed into `... 121 ... 4`). Dedup *recall* 100 % hid dedup *precision* 18.2 %.\n")
    print("| cos threshold | numeric guard | merges | true duplicates merged | false merges | dedup precision % | recall % |\n|---:|---|---:|---:|---:|---:|---:|")
    for r in d:
        print(f"| {r['thr']} | {r['guard']} | {r['merges']} | {r['true_dups_merged']} | {r['false_merges']} | {r['precision']} | {r['recall']} |")
    print()


if __name__ == "__main__":
    print("# R1 audit re-run results (v2)\n\nGenerated by `bench/analyze_v2_results.py` from `results/v2/*.json`.")
    sec_blind()
    sec_blind_learned()
    sec_dcm_real()
    sec_exp1()
    sec_cascade_and_decomp()
    sec_exp4()
    sec_exp23()
    sec_metaqa()
    sec_metaqa_predhops()
    sec_fc()
    sec_exp7()
    sec_luna()
    sec_attribution()
    sec_dedup()
