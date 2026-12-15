"""
Summarise the v3 experiments in results/v3/ (stdlib only). Pre-registered tests: docs/revision/V3_PREREGISTRATION.md.

    python3 -I bench/analyze_v3_results.py > docs/revision/V3_RESULTS.md
"""
from __future__ import annotations

import json
import os
import random
import statistics
from math import comb
from pathlib import Path

V3 = Path(os.environ.get("V3_DIR") or Path(__file__).resolve().parent.parent / "results" / "v3")
V2 = Path(os.environ.get("V2_DIR") or Path(__file__).resolve().parent.parent / "results" / "v2")


def mc(a: int, b: int) -> float:
    n = a + b
    if n == 0:
        return 1.0
    k = min(a, b)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)


def load(name):
    p = V3 / name
    return json.loads(p.read_text()) if p.exists() else None


def holm(ps: list[float]) -> list[float]:
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    out, run = [1.0] * len(ps), 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - rank) * ps[i]))
        out[i] = run
    return out


def boot_diff(a: list[float], b: list[float], B: int = 2000, seed: int = 1):
    rng = random.Random(seed)
    n = len(a)
    d = [x - y for x, y in zip(a, b)]
    m = statistics.mean(d)
    bs = sorted(statistics.mean(d[rng.randrange(n)] for _ in range(n)) for _ in range(B))
    return m, bs[int(0.025 * B)], bs[int(0.975 * B)]


# ---------------------------------------------------------------------------------------------------------------
def sec_exp8():
    d = load("v3_exp8_ppap.json")
    g = load("v3_exp8_dev_grid.json")
    if not (d or g):
        return
    print("\n## Exp 8: Path-Preserving Adaptive Pruning (PPAP) vs cross-encoder top-k\n")
    if g:
        print(f"DEV (n={g['n_dev']}; CWQ items 400.., MetaQA seed 29 disjoint from test), 36-point grid, selected by gold-in-context only. "
              f"CE top-k dev gold-in-context {g['baseline_ce_topk']['dev_gold_in_context']} {g['baseline_ce_topk']['per_stratum']}; "
              f"chosen {g['chosen']} -> {g['grid'][g['chosen_index']]['dev_gold_in_context']} {g['grid'][g['chosen_index']]['per_stratum']}. "
              f"Grid median {sorted(t['dev_gold_in_context'] for t in g['grid'])[len(g['grid'])//2]}, range "
              f"[{min(t['dev_gold_in_context'] for t in g['grid'])}, {max(t['dev_gold_in_context'] for t in g['grid'])}].\n")
    if not d:
        return
    if d.get("mode") == "retrieval_only":
        print("**TEST mode: retrieval-only.** The pre-registered primary family (gold-in-context) needs no reader; the secondary accuracy comparison was not run "
              "(CU cap; see V3_PREREGISTRATION amendment 8).\n")
    prim = []
    rows = []
    print("| Test set | Budget | CE-topk acc | PPAP acc | acc A/B, p | CE gold-in-ctx | PPAP gold-in-ctx | ctx A/B, p | tokens CE / PPAP |\n|---|---|---:|---:|---|---:|---:|---|---|")
    for sname, s in d["sets"].items():
        pq = s["per_question"]
        for b in ("adaptive", "600", "1000"):
            ce, pp = f"CE-topk @{b}", f"PPAP @{b}"
            if ce not in pq[0]["results"]:
                continue
            has_acc = "hit" in pq[0]["results"][ce]      # absent in the retrieval-only TEST (no reader calls)
            aa = sum(1 for q in pq if q["results"][pp]["hit"] and not q["results"][ce]["hit"]) if has_acc else None
            ab = sum(1 for q in pq if q["results"][ce]["hit"] and not q["results"][pp]["hit"]) if has_acc else None
            ca = sum(1 for q in pq if q["results"][pp]["gold_in_context"] and not q["results"][ce]["gold_in_context"])
            cb = sum(1 for q in pq if q["results"][ce]["gold_in_context"] and not q["results"][pp]["gold_in_context"])
            sm = s["summary"]
            prim.append((sname, b, mc(ca, cb), ca, cb))
            rows.append((sname, b, sm[ce]["acc"], sm[pp]["acc"], aa, ab, sm[ce]["gold_recall_context"], sm[pp]["gold_recall_context"], ca, cb, sm[ce]["avg_context_tokens"], sm[pp]["avg_context_tokens"]))
    hp = holm([p[2] for p in prim])
    for r, h in zip(rows, hp):
        acc_cells = f"{r[2]} | {r[3]} | {r[4]}/{r[5]}, p={mc(r[4], r[5]):.3f}" if r[4] is not None else "n/a | n/a | not run (retrieval-only)"
        print(f"| {r[0]} (n={d['sets'][r[0]]['n']}) | {r[1]} | {acc_cells} | {r[6]} | {r[7]} | {r[8]}/{r[9]}, p={mc(r[8], r[9]):.3f} (Holm {h:.3f}) | {r[10]} / {r[11]} |")
    wins = sum(1 for p in prim if p[3] > p[4])
    print(f"\nPre-registered primary family (gold-in-context, Holm over {len(prim)}): PPAP-only > CE-only in {wins}/{len(prim)} cells; "
          f"Holm-significant cells: {sum(1 for h in hp if h < 0.05)}.\n")
    # plan >= 2 subgroup on CWQ
    if "cwq_test" in d["sets"]:
        pq = [q for q in d["sets"]["cwq_test"]["per_question"] if len(q["sub_questions"]) >= 2]
        if pq:
            print(f"CWQ plan >= 2 subgroup (n={len(pq)}):")
            for b in ("adaptive", "600", "1000"):
                ce, pp = f"CE-topk @{b}", f"PPAP @{b}"
                ca = sum(1 for q in pq if q["results"][pp]["gold_in_context"] and not q["results"][ce]["gold_in_context"]); cb = sum(1 for q in pq if q["results"][ce]["gold_in_context"] and not q["results"][pp]["gold_in_context"])
                if "hit" in pq[0]["results"][ce]:
                    aa = sum(1 for q in pq if q["results"][pp]["hit"] and not q["results"][ce]["hit"]); ab = sum(1 for q in pq if q["results"][ce]["hit"] and not q["results"][pp]["hit"])
                    print(f"- @{b}: gold-in-context {ca}/{cb} (p={mc(ca, cb):.3f}); accuracy {aa}/{ab} (p={mc(aa, ab):.3f})")
                else:
                    print(f"- @{b}: gold-in-context {ca}/{cb} (p={mc(ca, cb):.3f}); accuracy not run (retrieval-only)")
            print()


# ---------------------------------------------------------------------------------------------------------------
def _choose(it, hi, lo, low):
    p = it["p_hat"]
    s, c, io = it["strict"], it["comp"], it["io"]
    if p >= hi:
        return s if s.get("pred") else c
    if p >= lo:
        return c
    return io if low == "io" else None


def sec_exp9():
    d = load("v3_exp9_policy.json")
    if not d:
        return
    print("\n## Exp 9: evidence-aware source selection (thresholds frozen on DEV)\n")
    print(f"Predictor AUC for 'strict answer is correct': dev {d['auc_dev']:.3f}, test {d['auc_test']:.3f}. Frozen thresholds: {d['thresholds_frozen_on_dev']}.\n")
    print("| Policy (TEST, pooled WebQSP+CWQ) | accuracy | coverage | selective acc | wrong-answer rate | non-graph answers | LLM calls | answer input tokens |\n|---|---:|---:|---:|---:|---:|---:|---:|")
    for k, v in d["test_policies"].items():
        print(f"| {k} | {v['acc']} | {v['coverage']} | {v['selective_acc']} | {v['wrong_answer_rate']} | {v['non_graph_answer_rate']} | {v['avg_llm_calls']} | {v['avg_answer_input_tokens']} |")
    items = d["items_test"]
    t = d["thresholds_frozen_on_dev"]["io"]
    ea = [(_choose(it, t["thr_hi"], t["thr_lo"], "io") or {}).get("hit", 0) for it in items]
    casc = [(it["strict"] if it["strict"].get("pred") else it["comp"])["hit"] for it in items]
    comp = [it["comp"]["hit"] for it in items]
    strict = [it["strict"]["hit"] for it in items]
    print("\nPaired exact McNemar on the pooled TEST set (primary family: first two rows, Holm over 2):\n")
    print("| Comparison | A-only / B-only | p | Holm p |\n|---|---|---:|---:|")
    prs = []
    for name, other in (("evidence-aware vs cascade", casc), ("evidence-aware vs complementary", comp), ("evidence-aware vs strict", strict)):
        a = sum(1 for x, y in zip(ea, other) if x and not y); b = sum(1 for x, y in zip(ea, other) if y and not x)
        prs.append((name, a, b, mc(a, b)))
    hp = holm([p[3] for p in prs[:2]]) + [None]
    for (name, a, b, p), h in zip(prs, hp):
        print(f"| {name} | {a}/{b} | {p:.4f} | {'' if h is None else f'{h:.4f}'} |")
    print("\nBy dataset (TEST):\n")
    for ds, v in d["by_dataset_test"].items():
        print(f"- {ds}: " + "; ".join(f"{k} {x['acc']}" for k, x in v.items()))
    print()


# ---------------------------------------------------------------------------------------------------------------
def sec_dcm_ablation():
    d = load("v3_dcm_ablation.json")
    if not d:
        return
    print("\n## DCM component ablation (blind consolidation benchmark; learned supersession; same history-aware read path)\n")
    ks = d["top_ks"]
    print("| Configuration | dedup P/R/F1 | false merges | conflict P/R/F1 | false forgetting % | active/total | KB | emb-index KB | " + " | ".join(f"k={k}: SH-update / History / overall" for k in ks) + " |")
    print("|---|---|---:|---|---:|---|---:|---:|" + "---|" * len(ks))
    for name, c in d["configs"].items():
        w, s = c["write_metrics"], c["storage"]
        qa = " | ".join("{} / {} / {}".format(c["qa"][f"k{k}"]["by_task"].get("FC-SH-update", {}).get("subem"), c["qa"][f"k{k}"]["by_task"].get("Historical-Recovery", {}).get("subem"), c["qa"][f"k{k}"]["overall_subem"]) for k in ks)
        print(f"| {name} | {w['dedup_precision']}/{w['dedup_recall']}/{w['dedup_f1']} | {w['false_merges']} | {w['conflict_precision']}/{w['conflict_recall']}/{w['conflict_f1']} | {w['false_forgetting_pct']} | {s['active_entries']}/{s['total_stored_entries']} | {s['serialized_kb']} | {s['embedding_index_kb']} | {qa} |")
    print("\nWrite-path metrics with the shipped regex router (no QA) for the same structures:\n")
    print("| Configuration | dedup P/R | conflict P/R | false forgetting % |\n|---|---|---|---:|")
    for name, c in d["configs"].items():
        w = c.get("write_metrics_regex_router")
        if w:
            print(f"| {name} | {w['dedup_precision']}/{w['dedup_recall']} | {w['conflict_precision']}/{w['conflict_recall']} | {w['false_forgetting_pct']} |")
    # paired tests vs Full DCM at k=3 (rule in the pre-registration: >= 3 points and p < .05)
    full = d["configs"].get("Full DCM (learned supersession + guard)")
    if full:
        print("\nPaired test of each ablated structure vs Full DCM (all QA items, k=3 and k=12):\n")
        print("| Configuration | k | acc Full | acc config | Full-only / config-only | p |\n|---|---:|---:|---:|---|---:|")
        for name, c in d["configs"].items():
            if c is full:
                continue
            for k in ks:
                fa, ca = full["qa"][f"k{k}"]["per_item"], c["qa"][f"k{k}"]["per_item"]
                a = sum(1 for x, y in zip(fa, ca) if x["subem"] and not y["subem"]); b = sum(1 for x, y in zip(fa, ca) if y["subem"] and not x["subem"])
                print(f"| {name} | {k} | {full['qa'][f'k{k}']['overall_subem']} | {c['qa'][f'k{k}']['overall_subem']} | {a}/{b} | {mc(a, b):.3f} |")
    print()


# ---------------------------------------------------------------------------------------------------------------
def sec_joint():
    d = load("v3_joint_eval.json")
    if not d:
        return
    print(f"\n## Joint HDQA + DCM benchmark ({d['n_conversations']} conversations; real OpenAlex KG)\n")
    print("| System | rec. relevance % | stale-violating conversations % | stale rec rate % | year-violation % | history recovery % | citation support % | tokens in |\n|---|---:|---:|---:|---:|---:|---:|---:|")
    for s, v in d["summary"].items():
        print(f"| {s} | {v['rec_relevance']} | {v['stale_violation_conv_pct']} | {v['stale_rec_rate']} | {v['year_violation_rate']} | {v['history_recovery']} | {v['citation_support']} | {v['avg_tokens_in']} |")
    print("\nBy scenario type (relevance / stale-violating % / history recovery %): S = switch, C = coexist (false-forgetting control), T = temporary\n")
    print("| System | S | C | T |\n|---|---|---|---|")
    for s, v in d["summary"].items():
        cells = []
        for t in ("S", "C", "T"):
            x = v.get(f"type_{t}")
            cells.append(f"{x['rec_relevance']} / {x['stale_violation_conv_pct']} / {x['history_recovery']}" if x else "-")
        print(f"| {s} | " + " | ".join(cells) + " |")
    by = {}
    for r in d["per_item"]:
        by.setdefault(r["system"], {})[r["id"]] = r
    full = by.get("HDQA + full DCM")
    if full:
        print("\nPaired comparisons vs HDQA + full DCM (primary: stale-violation on S+T conversations, exact McNemar, Holm over the first two):\n")
        print("| Other system | stale-viol. other-only / full-only, p | relevance diff (full - other) [95% CI] | history recovery full-only / other-only, p |\n|---|---|---|---|")
        prs = []
        rows = []
        for s, other in by.items():
            if s == "HDQA + full DCM":
                continue
            ids = [i for i in full if i in other]
            st = [i for i in ids if full[i]["type"] in ("S", "T")]
            a = sum(1 for i in st if other[i]["stale_free"] == 0 and full[i]["stale_free"] == 1); b = sum(1 for i in st if full[i]["stale_free"] == 0 and other[i]["stale_free"] == 1)
            m, lo, hi = boot_diff([full[i]["n_relevant"] / 5 for i in ids], [other[i]["n_relevant"] / 5 for i in ids])
            ha = sum(1 for i in ids if full[i]["hist_correct"] and not other[i]["hist_correct"]); hb = sum(1 for i in ids if other[i]["hist_correct"] and not full[i]["hist_correct"])
            rows.append((s, a, b, mc(a, b), m, lo, hi, ha, hb, mc(ha, hb)))
        order = ["HDQA + flat memory", "HDQA + DCM without supersession"]
        prim = [r for r in rows if r[0] in order]
        hp = dict(zip([r[0] for r in prim], holm([r[3] for r in prim])))
        for r in rows:
            h = f" (Holm {hp[r[0]]:.4f})" if r[0] in hp else ""
            print(f"| {r[0]} | {r[1]}/{r[2]}, p={r[3]:.4f}{h} | {100*r[4]:+.1f} pp [{100*r[5]:+.1f}, {100*r[6]:+.1f}] | {r[7]}/{r[8]}, p={r[9]:.4f} |")
    print()

# ---------------------------------------------------------------------------------------------------------------
def sec_counterfactual():
    d = load("v3_counterfactual.json")
    if not d:
        return
    s = d["summary"]
    print(f"\n## Counterfactual grounding of the strict vs complementary readers (H9; held-out CWQ items, {s['n_eligible']} eligible of {d['n_scanned']} scanned)\n")
    print("Eligible = the pruned context contains a gold answer inside a triple. `del_supp` removes every triple that mentions a gold answer; `del_irr` removes the same number of random non-supporting triples; "
          "`swap` replaces the gold string in the supporting triples by a distractor taken from the same context. Follow = the ANSWER names the planted entity; edit-induced = it did not already name it with the unedited graph.\n")
    print("| reader | context | n | acc % | acc, format-strict % | abstain % | no `ANSWER:` % | swap: follow % | edit-induced follow % | still names original gold % |\n|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for pol, v in s["policies"].items():
        for c in ("full", "del_supp", "del_irr", "swap"):
            if c in v:
                x = v[c]
                print(f"| {pol} | {c} | {x['n']} | {x['acc']} | {x['acc_format_strict']} | {x['abstain']} | {x['unparsed']} | {x.get('follow_distractor', '')} | {x.get('follow_induced', '')} | {x.get('persist_original', '')} |")
    print(f"\nEvidence-removal effect ERE = acc(del_irr) - acc(del_supp): " + ", ".join(f"{p} {v['ERE_pts']} pts" for p, v in s["policies"].items())
          + f"; parametric-only accuracy on the same items {s['io_acc_on_same_items']} %.\n")
    print("| pre-registered test (exact McNemar, Holm over 3) | A-only / B-only | p | Holm p |\n|---|---|---|---|")
    for k, v in s["tests"].items():
        print(f"| {k} | {v['a_only']} / {v['b_only']} | {v['p']:.4g} | {v['holm_p']:.4g} |")
    # post-hoc sensitivity (added after the result; not part of the pre-registered family): restrict each paired test to items where
    # both compared outputs carry an ANSWER: line, because unparsed replies count as neither following nor persisting
    import math as _m
    def _ex(a, b):
        n = a + b
        return 1.0 if n == 0 else min(1.0, 2 * sum(_m.comb(n, i) for i in range(min(a, b) + 1)) / 2 ** n)
    it = d["items"]
    def _pair(get_a, get_b, key):
        a = b = n = 0
        for x in it:
            ra, rb = get_a(x), get_b(x)
            if ra is None or rb is None or ra["unparsed"] or rb["unparsed"]:
                continue
            n += 1
            a += int(bool(ra[key]) and not rb[key])
            b += int(bool(rb[key]) and not ra[key])
        return n, a, b, _ex(a, b)
    rows = [("H9a parsed-only: strict del_irr vs del_supp, accuracy", lambda x: x["res"]["strict"]["del_irr"], lambda x: x["res"]["strict"]["del_supp"], "hit"),
            ("H9b parsed-only: del_supp abstention, strict vs complementary", lambda x: x["res"]["strict"]["del_supp"], lambda x: x["res"]["complementary"]["del_supp"], "abstain"),
            ("H9c parsed-only: swap edit-induced follow, strict vs complementary", lambda x: x["res"]["strict"].get("swap"), lambda x: x["res"]["complementary"].get("swap"), "follow_induced"),
            ("exploratory: swap keeps original gold, strict vs complementary", lambda x: x["res"]["strict"].get("swap"), lambda x: x["res"]["complementary"].get("swap"), "persist")]
    print("\nPost-hoc sensitivity, only items where both outputs have an `ANSWER:` line (not part of the pre-registered family):\n")
    print("| comparison | n | A-only / B-only | exact p |\n|---|---:|---|---:|")
    for name, ga, gb, key in rows:
        n, a, b, p_ = _pair(ga, gb, key)
        print(f"| {name} | {n} | {a} / {b} | {p_:.3g} |")
    print()


def _cluster_boot(by_conv: dict, B: int = 10000, seed: int = 3):
    keys = sorted(by_conv)
    rng = random.Random(seed)
    tot = {k: (sum(v), len(v)) for k, v in by_conv.items()}
    stats = []
    for _ in range(B):
        a = n = 0
        for _ in keys:
            x, m = tot[keys[rng.randrange(len(keys))]]
            a += x
            n += m
        stats.append(a / n)
    stats.sort()
    allv = [x for v in by_conv.values() for x in v]
    return sum(allv) / len(allv), stats[int(0.025 * B)], stats[int(0.975 * B)]


def sec_rawrag():
    d = load("v3_rawrag_lite.json")
    if not d:
        return
    print("\n## RAW-RAG-lite (flat verbatim store + cross-encoder rerank of 60 dense candidates -> top 20) vs the stored flat and DCM arms\n")
    print("Same items, encoder, reader prompt, top_k = 20 and Qwen self-judge as the stored arms; only the cross-encoder rerank differs from the flat arm.\n")
    if "locomo" in d:
        st = json.loads((V2 / "qwen_dcm_locomo.json").read_text())["per_question"]
        rg = d["locomo"]["per_question"]
        n_cmp = min(len(st), len(rg))
        ok = all(a["question"] == b["question"] for a, b in zip(st[:n_cmp], rg[:n_cmp]))
        print(f"**LoCoMo** ({n_cmp} items paired{'' if ok else ', WARNING: question order differs from the stored file'}).\n")
        ans = [(a, b) for a, b in zip(st, rg) if not a["is_adversarial"]]
        n = len(ans)
        print("| arm | self-judge acc % | token F1 | cluster-bootstrap 95% CI of (arm - RAW-RAG-lite), pp | arm-only / RAW-RAG-only (p) |\n|---|---:|---:|---|---|")
        arms = {"RAW-RAG-lite": ("rag_judge_self_qwen", "rag_token_f1", 1), "flat": ("flat_judge_self_qwen", "flat_token_f1", 0), "DCM": ("judge_self_qwen", "token_f1", 0)}
        for name, (jk, fk, from_rag) in arms.items():
            vals = [(b[jk] if from_rag else a[jk]) for a, b in ans]
            f1 = [(b[fk] if from_rag else a[fk]) for a, b in ans]
            cell, ci = "-", "-"
            if name != "RAW-RAG-lite":
                x = sum(1 for a, b in ans if a[jk] and not b["rag_judge_self_qwen"])
                y = sum(1 for a, b in ans if b["rag_judge_self_qwen"] and not a[jk])
                cell = f"{x}/{y} (p={mc(x, y):.3f})"
                by = {}
                for a, b in ans:
                    by.setdefault(a["conv_id"], []).append(float(a[jk]) - float(b["rag_judge_self_qwen"]))
                m, lo, hi = _cluster_boot(by)
                ci = f"{100*m:+.1f} [{100*lo:+.1f}, {100*hi:+.1f}]"
            print(f"| {name} | {100*sum(vals)/n:.1f} | {statistics.mean(f1):.1f} | {ci} | {cell} |")
        print(f"\nn = {n} answerable questions in {len({a['conv_id'] for a, _ in ans})} conversations.")
        adv = [(a, b) for a, b in zip(st, rg) if a["is_adversarial"]]
        if adv:
            print(f"Adversarial abstention (n = {len(adv)}): RAW-RAG-lite {100*sum(1 for _, b in adv if b['rag_abstained'])/len(adv):.1f} %, flat {100*sum(1 for a, _ in adv if a['flat_abstained'])/len(adv):.1f} %, DCM {100*sum(1 for a, _ in adv if a['abstained'])/len(adv):.1f} %.")
        cats = sorted({a["category"] for a, _ in ans})
        print("\n| category | n | RAW-RAG-lite | flat | DCM |\n|---|---:|---:|---:|---:|")
        for c in cats:
            sub = [(a, b) for a, b in ans if a["category"] == c]
            print(f"| {c} | {len(sub)} | {100*sum(b['rag_judge_self_qwen'] for _, b in sub)/len(sub):.1f} | {100*sum(a['flat_judge_self_qwen'] for a, _ in sub)/len(sub):.1f} | {100*sum(a['judge_self_qwen'] for a, _ in sub)/len(sub):.1f} |")
        print()
    if "longmemeval" in d:
        st = json.loads((V2 / "qwen_dcm_longmemeval.json").read_text())["per_question"]
        rg = d["longmemeval"]["per_question"]
        n_cmp = min(len(st), len(rg))
        pairs = [(a, b) for a, b in zip(st[:n_cmp], rg[:n_cmp]) if a["question_id"] == b["question_id"]]
        n = len(pairs)
        print(f"**LongMemEval-S subset** ({n} items paired; independent questions).\n")
        print("| arm | self-judge acc % | token F1 | arm-only / RAW-RAG-only (p) |\n|---|---:|---:|---|")
        for name, jk, fk, from_rag in (("RAW-RAG-lite", "rag_judge_self_qwen", "rag_token_f1", 1), ("flat", "flat_judge_self_qwen", "flat_token_f1", 0), ("DCM", "judge_self_qwen", "token_f1", 0)):
            vals = [(b[jk] if from_rag else a[jk]) for a, b in pairs]
            f1 = [(b[fk] if from_rag else a[fk]) for a, b in pairs]
            cell = "-"
            if not from_rag:
                x = sum(1 for a, b in pairs if a[jk] and not b["rag_judge_self_qwen"])
                y = sum(1 for a, b in pairs if b["rag_judge_self_qwen"] and not a[jk])
                cell = f"{x}/{y} (p={mc(x, y):.3f})"
            print(f"| {name} | {100*sum(vals)/n:.1f} | {statistics.mean(f1):.1f} | {cell} |")
        types = sorted({a["question_type"] for a, _ in pairs})
        print("\n| question type | n | RAW-RAG-lite | flat | DCM |\n|---|---:|---:|---:|---:|")
        for t in types:
            sub = [(a, b) for a, b in pairs if a["question_type"] == t]
            print(f"| {t} | {len(sub)} | {100*sum(b['rag_judge_self_qwen'] for _, b in sub)/len(sub):.1f} | {100*sum(a['flat_judge_self_qwen'] for a, _ in sub)/len(sub):.1f} | {100*sum(a['judge_self_qwen'] for a, _ in sub)/len(sub):.1f} |")
        print()


def _wilson(k: int, n: int, z: float = 1.96):
    if n == 0:
        return (0.0, 0.0)
    ph = k / n
    d = 1 + z * z / n
    c = (ph + z * z / (2 * n)) / d
    h = z * (ph * (1 - ph) / n + z * z / (4 * n * n)) ** 0.5 / d
    return 100 * (c - h), 100 * (c + h)


def sec_overlay_real():
    """H12: DCM overlay (shipped write path + guard, lossless capped read + re-rank) on the RAW-RAG-lite items."""
    d, rg = load("v3_dcm_overlay_real.json"), load("v3_rawrag_lite.json")
    if not d:
        return
    print("\n## H12: DCM overlay on real conversations (shipped write path + dedup guard; superseded entries kept and tagged, at most 5 in the top 20; cross-encoder re-rank)\n")
    print("Same items, reader prompt, top_k = 20 and Qwen self-judge as RAW-RAG-lite and the stored flat / DCM arms. Exploratory (pre-registered H12).\n")
    if "locomo" in d and rg and "locomo" in rg:
        st = json.loads((V2 / "qwen_dcm_locomo.json").read_text())["per_question"]
        ov, rr = d["locomo"]["per_question"], rg["locomo"]["per_question"]
        n = min(len(st), len(ov), len(rr))
        trip = [(a, b, c) for a, b, c in zip(st[:n], ov[:n], rr[:n]) if a["question"] == b["question"] == c["question"]]
        ans = [t for t in trip if not t[0]["is_adversarial"]]
        m = len(ans)
        print(f"**LoCoMo** ({m} answerable questions, {len({a['conv_id'] for a, _, _ in ans})} conversations; superseded entries in context: mean {statistics.mean(b['n_superseded_in_ctx'] for _, b, _ in trip):.2f}).\n")
        print("| arm | self-judge acc % | token F1 | DCM-overlay-only : arm-only (p) | cluster-bootstrap 95% CI of (DCM-overlay - arm), pp |\n|---|---:|---:|---|---|")
        ovj = [b["rag_judge_self_qwen"] for _, b, _ in ans]
        print(f"| DCM-overlay | {100*sum(ovj)/m:.1f} | {statistics.mean(b['rag_token_f1'] for _, b, _ in ans):.1f} | - | - |")
        for name, get, f1 in (("RAW-RAG-lite", lambda a, c: c["rag_judge_self_qwen"], lambda a, c: c["rag_token_f1"]),
                              ("flat (stored)", lambda a, c: a["flat_judge_self_qwen"], lambda a, c: a["flat_token_f1"]),
                              ("DCM (stored)", lambda a, c: a["judge_self_qwen"], lambda a, c: a["token_f1"])):
            v = [get(a, c) for a, _, c in ans]
            x = sum(1 for (a, b, c) in ans if b["rag_judge_self_qwen"] and not get(a, c))
            y = sum(1 for (a, b, c) in ans if get(a, c) and not b["rag_judge_self_qwen"])
            by = {}
            for a, b, c in ans:
                by.setdefault(a["conv_id"], []).append(float(b["rag_judge_self_qwen"]) - float(get(a, c)))
            mm, lo, hi = _cluster_boot(by)
            print(f"| {name} | {100*sum(v)/m:.1f} | {statistics.mean(f1(a, c) for a, _, c in ans):.1f} | {x} : {y} (p={mc(x, y):.3f}) | {100*mm:+.1f} [{100*lo:+.1f}, {100*hi:+.1f}] |")
        adv = [t for t in trip if t[0]["is_adversarial"]]
        if adv:
            print(f"\nAdversarial abstention (n = {len(adv)}): DCM-overlay {100*sum(1 for _, b, _ in adv if b['rag_abstained'])/len(adv):.1f} %, RAW-RAG-lite {100*sum(1 for _, _, c in adv if c['rag_abstained'])/len(adv):.1f} %.")
        print("\n| category | n | DCM-overlay | RAW-RAG-lite | flat | DCM |\n|---|---:|---:|---:|---:|---:|")
        for cat in sorted({a["category"] for a, _, _ in ans}):
            sub = [t for t in ans if t[0]["category"] == cat]
            k = len(sub)
            print(f"| {cat} | {k} | {100*sum(b['rag_judge_self_qwen'] for _, b, _ in sub)/k:.1f} | {100*sum(c['rag_judge_self_qwen'] for _, _, c in sub)/k:.1f} | {100*sum(a['flat_judge_self_qwen'] for a, _, _ in sub)/k:.1f} | {100*sum(a['judge_self_qwen'] for a, _, _ in sub)/k:.1f} |")
        print()
    if "longmemeval" in d and rg and "longmemeval" in rg:
        st = json.loads((V2 / "qwen_dcm_longmemeval.json").read_text())["per_question"]
        ov, rr = d["longmemeval"]["per_question"], rg["longmemeval"]["per_question"]
        n = min(len(st), len(ov), len(rr))
        trip = [(a, b, c) for a, b, c in zip(st[:n], ov[:n], rr[:n]) if a["question_id"] == b["question_id"] == c["question_id"]]
        m = len(trip)
        print(f"**LongMemEval-S subset** ({m} questions; superseded entries in context: mean {statistics.mean(b['n_superseded_in_ctx'] for _, b, _ in trip):.2f}).\n")
        print("| arm | self-judge acc % | token F1 | DCM-overlay-only : arm-only (p) |\n|---|---:|---:|---|")
        print(f"| DCM-overlay | {100*sum(b['rag_judge_self_qwen'] for _, b, _ in trip)/m:.1f} | {statistics.mean(b['rag_token_f1'] for _, b, _ in trip):.1f} | - |")
        for name, jk, fk, src in (("RAW-RAG-lite", "rag_judge_self_qwen", "rag_token_f1", 2), ("flat (stored)", "flat_judge_self_qwen", "flat_token_f1", 0), ("DCM (stored)", "judge_self_qwen", "token_f1", 0)):
            g = lambda t: t[src][jk]
            x = sum(1 for t in trip if t[1]["rag_judge_self_qwen"] and not g(t))
            y = sum(1 for t in trip if g(t) and not t[1]["rag_judge_self_qwen"])
            print(f"| {name} | {100*sum(g(t) for t in trip)/m:.1f} | {statistics.mean(t[src][fk] for t in trip):.1f} | {x} : {y} (p={mc(x, y):.3f}) |")
        print("\n| question type | n | DCM-overlay | RAW-RAG-lite | flat | DCM |\n|---|---:|---:|---:|---:|---:|")
        for ty in sorted({a["question_type"] for a, _, _ in trip}):
            sub = [t for t in trip if t[0]["question_type"] == ty]
            k = len(sub)
            print(f"| {ty} | {k} | {100*sum(b['rag_judge_self_qwen'] for _, b, _ in sub)/k:.1f} | {100*sum(c['rag_judge_self_qwen'] for _, _, c in sub)/k:.1f} | {100*sum(a['flat_judge_self_qwen'] for a, _, _ in sub)/k:.1f} | {100*sum(a['judge_self_qwen'] for a, _, _ in sub)/k:.1f} |")
        print()


OV_FLAT, OV_REGEX, OV_LCAP, OV_LMIX = ("Flat-RAG+rerank", "DCM-overlay-capped+rerank (regex router + guard)",
                                       "DCM-overlay-capped+rerank (learned + guard)", "DCM-overlay-uncapped+rerank (learned + guard)")


def sec_overlay_blind():
    """H11: lossless overlay + re-ranking on the blind consolidation benchmark (results/v2/qwen_dcm_blind_overlay_k*.json)."""
    runs = {k: (json.loads((V2 / f"qwen_dcm_blind_overlay_k{k}.json").read_text()) if (V2 / f"qwen_dcm_blind_overlay_k{k}.json").exists() else None) for k in (3, 12)}
    if not any(runs.values()):
        return
    print("\n## H11: lossless DCM overlay + cross-encoder re-ranking on the blind consolidation benchmark (no oracle flag in any arm)\n")
    tasks = ("FC-SH-update", "FC-MH-update", "FC-polarity", "Historical-Recovery", "FC-Retention")
    prim = []
    for k, d in runs.items():
        if not d:
            continue
        arms = d["arms"]
        print(f"**k = {k}**\n")
        print("| arm | active / total | conflict P / R | false forgetting % | SH-update | MH-update | polarity | Historical | Retention | overall (240) | reader tokens |\n|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        for name, a in arms.items():
            sm, wd, qt = a["store_metrics"], a["write_diagnostics"], a["qa_by_task"]
            pq = a["per_question"]
            print(f"| {name} | {sm['active_canonical']} / {sm['total_stored_entries']} | {wd['conflict_precision']} / {wd['conflict_recall']} | {wd['false_forgetting_rate_pct']} | "
                  + " | ".join(f"{qt[t]['subem']}" if t in qt else "-" for t in tasks)
                  + f" | {100*statistics.mean(r['subem'] for r in pq):.1f} | {statistics.mean(r['input_tokens'] for r in pq):.0f} |")
        if OV_FLAT in arms:
            base = arms[OV_FLAT]["per_question"]
            print("\n| comparison vs Flat-RAG+rerank (same questions) | update (SH+MH, n=120) DCM-only : flat-only (p) | Historical (n=40) | Retention (n=40) | overall (n=240) |\n|---|---|---|---|---|")
            for name in (OV_LCAP, OV_REGEX, OV_LMIX):
                if name not in arms:
                    continue
                pq = arms[name]["per_question"]
                cells = []
                for sel in (("FC-SH-update", "FC-MH-update"), ("Historical-Recovery",), ("FC-Retention",), None):
                    idx = [i for i, r in enumerate(base) if sel is None or r["task"] in sel]
                    x = sum(1 for i in idx if pq[i]["subem"] and not base[i]["subem"])
                    y = sum(1 for i in idx if base[i]["subem"] and not pq[i]["subem"])
                    cells.append(f"{x} : {y} (p={mc(x, y):.3g})")
                    if name == OV_LCAP and sel == ("FC-SH-update", "FC-MH-update"):
                        prim.append((k, x, y, mc(x, y)))
                print(f"| {name} | " + " | ".join(cells) + " |")
            for t in ("Historical-Recovery", "FC-Retention"):
                for name in (OV_FLAT, OV_LCAP):
                    if name in arms:
                        sub = [r for r in arms[name]["per_question"] if r["task"] == t]
                        kk = sum(r["subem"] for r in sub)
                        lo, hi = _wilson(kk, len(sub))
                        print(f"\n{t} {name}: {100*kk/len(sub):.1f} % (Wilson {lo:.0f}-{hi:.0f})", end="")
            print("\n")
    if prim:
        hp = holm([p for _, _, _, p in prim])
        print("**Primary (H11): current-state update accuracy, overlay-capped (learned + guard) vs Flat-RAG+rerank, Holm over k.**\n")
        for (k, x, y, p), h in zip(prim, hp):
            print(f"* k = {k}: DCM-only {x} vs flat-only {y}, exact p = {p:.4g}, Holm p = {h:.4g} -> {'success' if (h < 0.05 and x > y) else 'not met'}")
        print()


def sec_fc_v3():
    """C2 (WINNING_REGIMES_PREREGISTRATION) under amendment 11: MemoryAgentBench FactConsolidation, sizes 6k/32k, k = 20."""
    p = V2 / "qwen_dcm_factconsolidation_v3.json"
    if not p.exists():
        return
    d = json.loads(p.read_text())
    print("\n## FactConsolidation (MemoryAgentBench, third-party conflict benchmark), plan v3: sizes 6k / 32k, k = 20\n")
    print("Sub-string EM against the LATEST value. Primary (pre-registered C2): DCM-Full + LLM slots vs Flat-RAG, single-hop, Holm over the two sizes.\n")
    prim, sec = [], []
    for sz, x in d["sizes"].items():
        recs = x["per_question"]
        arms = sorted({r["arm"] for r in recs}, key=lambda a: ("DCM" in a, "rerank" in a, a))
        print(f"**{sz}** ({x['n_facts']} facts; LLM slots: {x.get('llm_slot_stats')}).\n")
        print("| arm | active / inactive | single-hop | multi-hop |\n|---|---|---:|---:|")
        for a in arms:
            ss = x["store_stats"][a]
            cells = []
            for kind in ("sh", "mh"):
                sub = [r for r in recs if r["arm"] == a and r["kind"] == kind and r["k"] == 20]
                cells.append(f"{100*statistics.mean(r['subem'] for r in sub):.1f} (n={len(sub)})" if sub else "-")
            print(f"| {a} | {ss['active_canonical']} / {ss['inactive_superseded']} | " + " | ".join(cells) + " |")
        def pair(a1, a2, kind):
            m1 = {r["question"]: r["subem"] for r in recs if r["arm"] == a1 and r["kind"] == kind and r["k"] == 20}
            m2 = {r["question"]: r["subem"] for r in recs if r["arm"] == a2 and r["kind"] == kind and r["k"] == 20}
            qs = [q for q in m1 if q in m2]
            xx = sum(1 for q in qs if m1[q] and not m2[q])
            yy = sum(1 for q in qs if m2[q] and not m1[q])
            return xx, yy, mc(xx, yy)
        print()
        for kind in ("sh", "mh"):
            for a1, a2, bucket in (("DCM-Full+LLM-slot", "Flat-RAG", prim if kind == "sh" else sec),
                                   ("DCM-Full+LLM-slot+rerank", "Flat-RAG+rerank", sec)):
                if any(r["arm"] == a1 for r in recs) and any(r["arm"] == a2 for r in recs):
                    xx, yy, pp = pair(a1, a2, kind)
                    bucket.append((f"{sz} {kind} {a1} vs {a2}", xx, yy, pp))
                    print(f"* {kind}: {a1} vs {a2}: {xx} : {yy} (exact p = {pp:.4g})")
        print()
    old = V2 / "qwen_dcm_factconsolidation_v3.PROMPTv1_6k_only.json"
    if old.exists():
        o = json.loads(old.read_text())["sizes"].get("6k", {}).get("summary", {})
        cells = ", ".join(f"{k.replace('__k20', '')} {v['subem']}" for k, v in o.items())
        print(f"Protocol finding (amendment 14, not a C2 test): with our own reader prompt the 6k run scored {cells} (n = 100 each; 87-91 % "
              "'I don't know' replies with the gold fact retrieved); the numbers above use the MemoryAgentBench reference prompt.\n")
    if prim:
        print("**Primary family (Holm over sizes):**\n")
        for (lab, xx, yy, pp), h in zip(prim, holm([q[3] for q in prim])):
            print(f"* {lab}: {xx} : {yy}, Holm p = {h:.4g} -> {'success' if (h < 0.05 and xx > yy) else 'not met'}")
        print()


if __name__ == "__main__":
    print("# v3 results (separate implementation: PPAP, evidence-aware source policy, DCM ablation, joint benchmark)\n\nGenerated by `bench/analyze_v3_results.py` from `results/v3/*.json`; tests pre-registered in `V3_PREREGISTRATION.md`.")
    sec_exp8()
    sec_exp9()
    sec_dcm_ablation()
    sec_joint()
    sec_counterfactual()
    sec_rawrag()
    sec_overlay_real()
    sec_overlay_blind()
    sec_fc_v3()
