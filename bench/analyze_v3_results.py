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
    prim = []
    rows = []
    print("| Test set | Budget | CE-topk acc | PPAP acc | acc A/B, p | CE gold-in-ctx | PPAP gold-in-ctx | ctx A/B, p | tokens CE / PPAP |\n|---|---|---:|---:|---|---:|---:|---|---|")
    for sname, s in d["sets"].items():
        pq = s["per_question"]
        for b in ("adaptive", "600", "1000"):
            ce, pp = f"CE-topk @{b}", f"PPAP @{b}"
            if ce not in pq[0]["results"]:
                continue
            aa = sum(1 for q in pq if q["results"][pp]["hit"] and not q["results"][ce]["hit"]); ab = sum(1 for q in pq if q["results"][ce]["hit"] and not q["results"][pp]["hit"])
            ca = sum(1 for q in pq if q["results"][pp]["gold_in_context"] and not q["results"][ce]["gold_in_context"])
            cb = sum(1 for q in pq if q["results"][ce]["gold_in_context"] and not q["results"][pp]["gold_in_context"])
            sm = s["summary"]
            prim.append((sname, b, mc(ca, cb), ca, cb))
            rows.append((sname, b, sm[ce]["acc"], sm[pp]["acc"], aa, ab, sm[ce]["gold_recall_context"], sm[pp]["gold_recall_context"], ca, cb, sm[ce]["avg_context_tokens"], sm[pp]["avg_context_tokens"]))
    hp = holm([p[2] for p in prim])
    for r, h in zip(rows, hp):
        print(f"| {r[0]} (n={d['sets'][r[0]]['n']}) | {r[1]} | {r[2]} | {r[3]} | {r[4]}/{r[5]}, p={mc(r[4], r[5]):.3f} | {r[6]} | {r[7]} | {r[8]}/{r[9]}, p={mc(r[8], r[9]):.3f} (Holm {h:.3f}) | {r[10]} / {r[11]} |")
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
                aa = sum(1 for q in pq if q["results"][pp]["hit"] and not q["results"][ce]["hit"]); ab = sum(1 for q in pq if q["results"][ce]["hit"] and not q["results"][pp]["hit"])
                print(f"- @{b}: gold-in-context {ca}/{cb} (p={mc(ca, cb):.3f}); accuracy {aa}/{ab} (p={mc(aa, ab):.3f})")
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


if __name__ == "__main__":
    print("# v3 results (separate implementation: PPAP, evidence-aware source policy, DCM ablation, joint benchmark)\n\nGenerated by `bench/analyze_v3_results.py` from `results/v3/*.json`; tests pre-registered in `V3_PREREGISTRATION.md`.")
    sec_exp8()
    sec_exp9()
    sec_dcm_ablation()
    sec_joint()
