"""
Data layer for the R1 revision figures: every plotted number is read from a stored result file (or, for the
original gpt-5.4-nano runs, from the submitted manuscript's tables, named as such), checked against the value quoted
in the response documents, and written to results/figures_r1/<figure>.csv.

    python3 -I bench/figures_r1/data.py      # writes CSVs and results/figures_r1/verification.csv; fails on any mismatch
"""
from __future__ import annotations

import csv
import json
import statistics
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
R, R2, R3 = REPO / "results", REPO / "results/v2", REPO / "results/v3"
OUT = REPO / "results/figures_r1"
CHECKS: list[tuple] = []


def J(p: Path) -> dict:
    return json.loads(p.read_text())


def check(name: str, value: float, expected: float, source: str, tol: float = 0.051) -> float:
    ok = abs(float(value) - float(expected)) <= tol
    CHECKS.append((name, round(float(value), 3), expected, source, "ok" if ok else "MISMATCH"))
    if not ok:
        raise SystemExit(f"verification failed: {name} = {value}, documented {expected} ({source})")
    return value


def pct(xs) -> float:
    xs = list(xs)
    return round(100 * sum(xs) / len(xs), 1)


def write(name: str, rows: list[dict]) -> list[dict]:
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / f"{name}.csv", "w", newline="") as f:
        fields = list(dict.fromkeys(k for r in rows for k in r))
        w = csv.DictWriter(f, fieldnames=fields, restval="")
        w.writeheader()
        w.writerows(rows)
    return rows


def cascade_hit(res: dict, strict: str, comp: str) -> int:
    st, cp = res[strict], res[comp]
    return st["hit"] if st["pred"] else cp["hit"]


# --------------------------------------------------------------------------------------------- R1 comparators
def comparators() -> dict:
    ext = J(R3 / "v3_external_comparators.json")["datasets"]
    a16 = []
    for ds in ("webqsp", "cwq"):
        for sysname, v in ext[ds]["systems"].items():
            a16.append({"set": ds, "system": sysname, "acc": v["acc"], "gold_in_evidence": v.get("gold_in_evidence", ""),
                        "n": ext[ds]["n"]})
    check("A16 WebQSP HDQA cascade", ext["webqsp"]["systems"]["HDQA-cascade"]["acc"], 77.8, "[P] §9")
    check("A16 CWQ RoG", ext["cwq"]["systems"]["RoG"]["acc"], 63.5, "[P] §9")
    s = J(R3 / "v3_comparators_summary.json")["primary"]
    p1 = [{"set": r["set"], "n": r["n"], "hdqa": r["hdqa_cascade"], "tog": r["tog"], "a_only": r["a_only"], "b_only": r["b_only"],
           "ci_lo": r["ci_cascade_minus_tog"][0], "ci_hi": r["ci_cascade_minus_tog"][1], "p_holm": r["p_holm"], "verdict": r["verdict"],
           "gie_hdqa": r["gold_in_evidence"]["hdqa"], "gie_tog": r["gold_in_evidence"]["tog"]} for r in s["P1_cascade_vs_ToG"]]
    for r, (h, t) in zip(p1, ((75, 80), (45, 39), (71, 51), (86, 81))):
        check(f"P1 {r['set']} HDQA", r["hdqa"], h, "[X] P1"); check(f"P1 {r['set']} ToG", r["tog"], t, "[X] P1")
    sec = {r["set"]: r for r in J(R3 / "v3_comparators_summary.json")["secondary"]["RoG_relation_mapping"]}
    p2 = [{"set": r["set"], "n": r["n"], "hdqa": r["hdqa_cascade"], "rog": r["rog_released"], "rog_relmap": sec[r["set"]]["rog_relmap"],
           "rog_paths_pct": r["rog_items_with_paths"], "p_holm": r["p_holm"], "gie_hdqa": r["gold_in_evidence"]["hdqa"],
           "gie_rog": r["gold_in_evidence"]["rog"]} for r in s["P2_cascade_vs_RoG_released"]]
    check("P2 metaqa RoG", p2[0]["rog"], 32, "[X] P2"); check("P2 kgqagen RoG", p2[1]["rog"], 11, "[X] P2")
    p3 = [{"set": r["set"], "n": r["n"], "hdqa": r["hdqa_cascade"], "sgr": r["sgr_budget_cascade"], "p_holm": r["p_holm"],
           "gic_hdqa": r["gold_in_context"]["hdqa"], "gic_sgr": r["gold_in_context"]["sgr_budget"]} for r in s["P3_retrieval_vs_SGR_at_HDQA_budget"]]
    check("P3 webqsp SGR", p3[0]["sgr"], 94, "[X] P3"); check("P3 cwq SGR gic", p3[1]["gic_sgr"], 74, "[X] P3")
    return {"a16": write("fig_r1a_identical_questions", a16), "p1": write("fig_r1d_tog", p1),
            "p2": write("fig_r1c_rog_transfer", p2), "p3": write("fig_r1b_sgr_retrieval", p3)}


# --------------------------------------------------------------------------------------------- R2 efficiency
def efficiency() -> dict:
    E = J(R3 / "v3_efficiency_profile.json")["vs_ToG"]
    rows, ratio, qual = [], [], []
    for r in E:
        c = r["cost"]
        rows.append({"set": r["set"], "calls_hdqa": c["calls"]["hdqa"]["mean"], "calls_tog": c["calls"]["tog"]["mean"],
                     "calls_max_hdqa": c["calls"]["hdqa"]["max"], "calls_max_tog": c["calls"]["tog"]["max"],
                     "calls_p90_tog": c["calls"]["tog"]["p90"], "out_tok_hdqa": c["out_tok"]["hdqa"]["mean"], "out_tok_tog": c["out_tok"]["tog"]["mean"],
                     "tot_tok_hdqa": c["total_tok"]["hdqa"]["mean"], "tot_tok_tog": c["total_tok"]["tog"]["mean"]})
        for m in ("calls", "total_tok", "out_tok"):
            pc = r["cost_per_correct"][m]
            ratio.append({"set": r["set"], "metric": m, "ratio": pc["ratio_hdqa_over_tog"], "ci_lo": pc["ci_ratio"][0], "ci_hi": pc["ci_ratio"][1]})
        q = r["quality"]
        qual.append({"set": r["set"], "wrong_hdqa": q["hdqa"]["wrong_answers"], "wrong_tog": q["tog"]["wrong_answers"],
                     "unanswered_hdqa": round(100 - q["hdqa"]["answered"], 1), "unanswered_tog": round(100 - q["tog"]["answered"], 1),
                     "p_holm_wrong": r["paired_quality"]["wrong_answers"]["p_holm4"]})
    check("W20 CWQ calls ratio", [x for x in ratio if x["set"] == "cwq" and x["metric"] == "calls"][0]["ratio"], 0.205, "[X] W20", 0.006)
    check("W20 CWQ wrong HDQA", qual[1]["wrong_hdqa"], 31, "[X] W20"); check("W20 CWQ wrong ToG", qual[1]["wrong_tog"], 61, "[X] W20")
    return {"cost": write("fig_r2a_cost", rows), "ratio": write("fig_r2b_cost_per_correct", ratio), "qual": write("fig_r2c_wrong_answers", qual)}


# --------------------------------------------------------------------------------------------- R3 backbones
NANO = {  # submitted manuscript, Table 6 (main) and Table E (derived cascade); n = 1,000 per dataset, gpt-5.4-nano
    "webqsp": {"IO": 71.4, "strict": 69.3, "complementary": 85.5, "cascade": 81.5},
    "cwq": {"IO": 45.5, "strict": 29.1, "complementary": 58.9, "cascade": 52.5},
}


def backbones() -> list[dict]:
    rows = []
    for ds in ("webqsp", "cwq"):
        for pol, v in NANO[ds].items():
            rows.append({"set": ds, "backbone": "gpt-5.4-nano", "items": "manuscript sample (n=1,000)", "policy": pol, "acc": v,
                         "source": "manuscript Tables 6, E"})
        L = J(R / "gpt6_luna_replication.json")[ds]
        pq = L["per_question"]
        acc = {"IO": L["summary"]["IO (no-KG)"]["acc"], "strict": L["summary"]["HDQA-strict"]["acc"],
               "complementary": L["summary"]["HDQA-complementary"]["acc"],
               "cascade": pct(cascade_hit(q["results"], "HDQA-strict", "HDQA-complementary") for q in pq)}
        for pol, v in acc.items():
            rows.append({"set": ds, "backbone": "gpt-6-luna", "items": f"items 0-149 (n={L['n']})", "policy": pol, "acc": v,
                         "source": "results/gpt6_luna_replication.json"})
        Q = J(R2 / "qwen_exp1_5_cross_backbone_cot.json")[ds]
        acc = {"IO": Q["summary"]["IO (no-KG)"]["acc"], "strict": Q["summary"]["HDQA-strict"]["acc"],
               "complementary": Q["summary"]["HDQA-complementary"]["acc"],
               "cascade": pct(cascade_hit(q["results"], "HDQA-strict", "HDQA-complementary") for q in Q["per_question"])}
        check(f"Qwen {ds} cascade", acc["cascade"], {"webqsp": 80.0, "cwq": 51.0}[ds], "[A] §8.1 R2-5")
        for pol, v in acc.items():
            rows.append({"set": ds, "backbone": "Qwen3.8-27B", "items": f"items 0-199 (n={Q['n']})", "policy": pol, "acc": v,
                         "source": "results/v2/qwen_exp1_5_cross_backbone_cot.json"})
        rows.append({"set": ds, "backbone": "Qwen3.8-27B", "items": "items 0-199 (n=200)", "policy": "complementary_format_strict",
                     "acc": Q["summary"]["HDQA-complementary"]["acc_format_strict"], "source": "results/v2/qwen_exp1_5_cross_backbone_cot.json"})
        E = J(R3 / "v3_exp9_policy.json")["by_dataset_test"][ds]
        for pol, key in (("IO", "parametric-only (IO)"), ("strict", "strict"), ("complementary", "complementary"),
                         ("cascade", "cascade strict -> complementary")):
            rows.append({"set": ds, "backbone": "Qwen3.8-27B held-out", "items": "items 200-399 (n=200)", "policy": pol,
                         "acc": E[key]["acc"], "source": "results/v3/v3_exp9_policy.json"})
    check("luna CWQ comp", [r for r in rows if r["backbone"] == "gpt-6-luna" and r["set"] == "cwq" and r["policy"] == "complementary"][0]["acc"], 76.0, "[A] §6.1")
    check("Exp9 WebQSP cascade", [r for r in rows if r["backbone"].endswith("held-out") and r["set"] == "webqsp" and r["policy"] == "cascade"][0]["acc"], 75.5, "[A] §8.3")
    return write("fig_r3_backbones", rows)


# --------------------------------------------------------------------------------------------- R4 stages
def stages() -> list[dict]:
    rows = []
    for ds in ("webqsp", "cwq"):
        Q = J(R2 / "qwen_exp1_5_cross_backbone_cot.json")[ds]["per_question"]
        for pol, arm in (("strict", "HDQA-strict"), ("complementary", "HDQA-complementary")):
            cnt = {"correct": 0, "in_context_missed": 0, "pruned_out": 0, "not_retrieved": 0}
            for q in Q:
                r = q["results"][arm]
                st = q["results"]["HDQA-strict"]   # both policies share retrieval and the pruned context (checked below);
                assert bool(st["gold_in_context"]) == bool(r["gold_in_context"])   # only the strict arm logs gold_in_retrieved
                if r["hit"]:
                    cnt["correct"] += 1
                elif not st.get("gold_in_retrieved"):
                    cnt["not_retrieved"] += 1
                elif not st.get("gold_in_context"):
                    cnt["pruned_out"] += 1
                else:
                    cnt["in_context_missed"] += 1
            n = len(Q)
            row = {"set": ds, "policy": pol, "n": n, **{k: round(100 * v / n, 1) for k, v in cnt.items()}}
            rows.append(row)
    s = {(r["set"], r["policy"]): r for r in rows}
    for k, v in (("correct", 72.0), ("not_retrieved", 19.0), ("pruned_out", 2.5), ("in_context_missed", 6.5)):
        check(f"stage webqsp strict {k}", s[("webqsp", "strict")][k], v, "[A] §8.1 R2-3")
    for k, v in (("correct", 34.0), ("not_retrieved", 35.0), ("pruned_out", 2.5), ("in_context_missed", 28.5)):
        check(f"stage cwq strict {k}", s[("cwq", "strict")][k], v, "[A] §8.1 R2-3")
    return write("fig_r4_stages", rows)


# --------------------------------------------------------------------------------------------- R5 counterfactual
def counterfactual() -> list[dict]:
    C = J(R3 / "v3_counterfactual.json")["summary"]
    rows = []
    for pol in ("strict", "complementary"):
        for cond in ("full", "del_irr", "del_supp", "swap"):
            v = C["policies"][pol][cond]
            rows.append({"policy": pol, "condition": cond, "n": v["n"], "acc": v["acc"], "abstain": v["abstain"],
                         "unparsed": v["unparsed"], "persist_original": v.get("persist_original", ""), "follow_induced": v.get("follow_induced", "")})
    g = {(r["policy"], r["condition"]): r for r in rows}
    check("H9 strict del_supp", g[("strict", "del_supp")]["acc"], 4.6, "[A] §8.3 item 10")
    check("H9 strict del_irr", g[("strict", "del_irr")]["acc"], 50.8, "[A] §8.3 item 10")
    check("H9 strict abstain", g[("strict", "del_supp")]["abstain"], 60.0, "[A] §8.3 item 10")
    check("H9 comp abstain", g[("complementary", "del_supp")]["abstain"], 16.2, "[A] §8.3 item 10")
    return write("fig_r5_counterfactual", rows)


# --------------------------------------------------------------------------------------------- R6 stress test
def stress() -> list[dict]:
    S = J(R2 / "qwen_exp4_kgqagen_stress_predicted_anchors.json")["summary"]
    rows = []
    for reg in ("complete_hard", "complete_random", "proof75_random", "proof50_random"):
        for arm in ("strict", "dense", "comp"):
            v = S[f"{reg}__{arm}"]
            rows.append({"regime": reg, "arm": arm, "n": v["n"], "acc": v["acc"], "ci_lo": v["ci95"][0], "ci_hi": v["ci95"][1],
                         "noncompliance": v["format_noncompliance_pct"]})
    rows.append({"regime": "all", "arm": "IO", "n": S["IO (no-KG)"]["n"], "acc": S["IO (no-KG)"]["acc"], "ci_lo": S["IO (no-KG)"]["ci95"][0],
                 "ci_hi": S["IO (no-KG)"]["ci95"][1], "noncompliance": S["IO (no-KG)"]["format_noncompliance_pct"]})
    g = {(r["regime"], r["arm"]): r["acc"] for r in rows}
    for k, v in ((("complete_random", "strict"), 87.0), (("complete_random", "dense"), 84.0), (("complete_hard", "strict"), 87.5),
                 (("proof75_random", "strict"), 76.5), (("proof75_random", "dense"), 78.0), (("proof50_random", "strict"), 62.5),
                 (("proof50_random", "dense"), 65.5)):
        check(f"Exp4 {k}", g[k], v, "[P] §6")
    return write("fig_r6_stress", rows)


# --------------------------------------------------------------------------------------------- R7 retrieval bounds
def bounds() -> dict:
    sweep = []
    for ds in ("webqsp", "cwq"):
        big = J(R / f"sweep_retrieval_{ds}.json")
        for x in big["max_rel_per_node"]:
            sweep.append({"set": ds, "bound": "relations_per_node", "value": x["value"], "recall": x["recall"], "n": x["n"],
                          "source": f"results/sweep_retrieval_{ds}.json"})
        small = J(R / f"modal_sweep_{ds}.json")
        for x in small["relations_and_triples"]["max_rel_per_node"]:
            sweep.append({"set": ds, "bound": "relations_per_node_n150", "value": x["value"], "recall": round(x["recall"], 3), "n": x["n"],
                          "source": f"results/modal_sweep_{ds}.json (manuscript Table C.19)"})
        for x in small["hops"]["results"]:
            sweep.append({"set": ds, "bound": "hops", "value": x["hops"], "recall": round(x["recall"], 3), "n": x["n"],
                          "source": f"results/modal_sweep_{ds}.json (manuscript Table C.19)", "avg_triples": x["avg_triples"]})
        for x in big["max_triples"]:
            sweep.append({"set": ds, "bound": "triple_cap", "value": x["value"], "recall": x["recall"], "n": x["n"],
                          "source": f"results/sweep_retrieval_{ds}.json"})
    g = {(r["set"], r["bound"], r["value"]): r["recall"] for r in sweep}
    check("C.19 webqsp hops 4", g[("webqsp", "hops", 4)], 0.893, "manuscript Table C.19", 0.0006)
    check("C.19 cwq rel 20 (n=150)", g[("cwq", "relations_per_node_n150", 20)], 0.693, "manuscript Table C.19", 0.0006)
    E2 = J(R / "qwen_exp2_retrieval_bounds.json")
    e2 = []
    for ds in ("webqsp", "cwq"):
        for cfg, lab in (("shipped_h2_r12", "(2, 12) shipped"), ("rel_h2_r20", "(2, 20)"), ("hop_h3_r12", "(3, 12)"), ("hop_h4_r12", "(4, 12)")):
            st, cp = E2[ds]["summary"][cfg + "_strict"], E2[ds]["summary"][cfg + "_comp"]
            e2.append({"set": ds, "setting": lab, "n": st["n"], "acc_strict": st["acc"], "acc_comp": cp["acc"],
                       "gold_recall_retrieved": st["gold_recall_retrieved"], "gold_recall_context": st["gold_recall_context"],
                       "avg_retrieved": st["avg_retrieved"], "avg_input_tokens": st["avg_input_tokens"]})
    check("Exp2 webqsp h4 retrieved", e2[3]["gold_recall_retrieved"], 91.7, "[A] §8.1 R2-3")
    check("Exp2 webqsp context", e2[3]["gold_recall_context"], 76.7, "[A] §8.1 R2-3")
    return {"sweep": write("fig_r7a_recall_sweep", sweep), "e2": write("fig_r7b_end_to_end", e2)}


# --------------------------------------------------------------------------------------------- R8 decomposition
def decomposition() -> dict:
    X = J(R2 / "qwen_exp7_decomp_matched.json")["summary"]
    e7 = []
    for b, sfx in (("adaptive", "@adaptive"), ("600", "@600"), ("1000", "@1000")):
        for arm, key in (("decomposition + relation-guided", f"decomp {sfx}"),
                         ("no decomposition + relation-guided", f"no-decomp {sfx}" + (" (matched)" if b == "adaptive" else "")),
                         ("dense", f"dense {sfx}" + (" (matched)" if b == "adaptive" else ""))):
            v = X[key]
            e7.append({"budget": b, "arm": arm, "n": v["n"], "acc": v["acc"], "gold_in_context": v["gold_recall_context"],
                       "avg_context_tokens": v["avg_context_tokens"]})
    M = J(R2 / "qwen_exp6b_metaqa_predhops.json")
    mq = []
    for ds in ("metaqa2", "metaqa3"):
        for arm in ("Dense RAG (budget = HDQA)", "No decomposition (hops=pred, budget = HDQA)", "HDQA-strict (hops=pred)", "HDQA-cascade (hops=pred)"):
            v = M[ds]["summary"][arm]
            mq.append({"set": ds, "arm": arm, "n": v["n"], "acc": v["acc"], "gold_in_context": v["gold_recall_context"],
                       "ci_lo": v["ci95"][0], "ci_hi": v["ci95"][1]})
    check("Exp6b 3-hop strict", mq[6]["acc"], 62.0, "[A] §8.3 item 11"); check("Exp6b 3-hop dense", mq[4]["acc"], 42.0, "[A] §8.3 item 11")
    cot = []
    for ds in ("webqsp", "cwq"):
        S = J(R2 / "qwen_exp1_5_cross_backbone_cot.json")[ds]["summary"]
        for arm in ("CoT + Dense RAG", "CoT + Relation-Guided", "No decomposition", "HDQA-strict"):
            cot.append({"set": ds, "arm": arm, "n": S[arm]["n"], "acc": S[arm]["acc"]})
    check("CoT+RG webqsp", cot[1]["acc"], 67.0, "[A] §8.2 R5-4"); check("CoT+RG cwq", cot[5]["acc"], 27.5, "[A] §8.2 R5-4")
    return {"e7": write("fig_r8a_exp7", e7), "mq": write("fig_r8b_metaqa", mq), "cot": write("fig_r8c_cot", cot)}


# --------------------------------------------------------------------------------------------- R9 memory write path
def memory_write() -> dict:
    det = []
    B = J(R2 / "qwen_dcm_blind_learned_k3.json")["arms"]
    for lab, arm in (("Regex router (shipped)", "DCM-Full+dedup-guard (regex router)"),
                     ("Fine-tuned pair classifier", "DCM-Full+dedup-guard+learned pair classifier")):
        w = B[arm]["write_diagnostics"]
        det.append({"set": "blind benchmark", "detector": lab, "precision": w["conflict_precision"], "recall": w["conflict_recall"],
                    "false_forgetting": w["false_forgetting_rate_pct"]})
    Lc = J(R2 / "qwen_dcm_luna_conflict.json")["arms"]
    Lr = J(R2 / "learned_conflict_router.json")["arms"]
    ft = Lr["NLI fine-tuned (deberta-v3-base, slot-disjoint train)"]
    for lab, v in (("Regex router (shipped)", Lc["DCM regex router (shipped)"]),
                   ("LLM extractor, closed schema", Lc["DCM + LLM extractor (closed 8-slot schema)"]),
                   ("LLM extractor, open schema", Lc["DCM + LLM extractor (open subject|relation)"]),
                   ("Zero-shot NLI", Lr["NLI zero-shot (deberta-v3-base, P(contradiction))"])):
        det.append({"set": "independent (luna) set", "detector": lab, "precision": v["precision"], "recall": v["recall"],
                    "false_forgetting": v["false_forgetting_pct"]})
    det.append({"set": "independent (luna) set", "detector": "Fine-tuned pair classifier", "precision": ft["mean_precision"],
                "recall": ft["mean_recall"], "false_forgetting": ft["mean_false_forgetting_pct"]})
    check("blind regex P", det[0]["precision"], 55.8, "[P] §1"); check("blind learned FF", det[1]["false_forgetting"], 25.89, "[P] §1")
    A = J(R3 / "v3_dcm_ablation.json")["configs"]
    abl = []
    for name, v in A.items():
        abl.append({"config": name, "k3": v["qa"]["k3"]["overall_subem"], "k12": v["qa"]["k12"]["overall_subem"],
                    "active_entries": v["storage"]["active_entries"], "active_tokens": v["storage"]["active_store_est_tokens"]})
    F = J(R2 / "qwen_dcm_factconsolidation_v3.json")["sizes"]
    fc = []
    for sz in ("6k", "32k"):
        for task in ("sh", "mh"):
            for arm, lab in (("Flat-RAG", "Flat memory"), ("DCM-Full+LLM-slot", "DCM (LLM slots)")):
                fc.append({"size": sz, "task": task, "arm": lab, "n": F[sz]["summary"][f"{arm}__{task}__k20"]["n"],
                           "subem": F[sz]["summary"][f"{arm}__{task}__k20"]["subem"]})
    g = {(r["size"], r["task"], r["arm"]): r["subem"] for r in fc}
    check("C2 32k SH DCM", g[("32k", "sh", "DCM (LLM slots)")], 95.0, "[P] §1"); check("C2 32k SH flat", g[("32k", "sh", "Flat memory")], 87.0, "[P] §1")
    check("C2 6k MH", g[("6k", "mh", "DCM (LLM slots)")], 35.0, "[P] §1")
    ov = []
    for k in (3, 12):
        O = J(R2 / f"qwen_dcm_blind_overlay_k{k}.json")["arms"]
        for lab, arm in (("Flat memory + rerank", "Flat-RAG+rerank"), ("DCM overlay + rerank", "DCM-overlay-capped+rerank (learned + guard)")):
            t = O[arm]["qa_by_task"]
            ov.append({"k": k, "arm": lab, "update_sh": t["FC-SH-update"]["subem"], "update_mh": t["FC-MH-update"]["subem"],
                       "history": t["Historical-Recovery"]["subem"], "retention": t["FC-Retention"]["subem"]})
    check("H11 k3 history", ov[1]["history"], 92.5, "[P] §4"); check("H11 k12 history", ov[3]["history"], 85.0, "[P] §4")
    return {"det": write("fig_r9a_detectors", det), "abl": write("fig_r9b_ablation", abl), "fc": write("fig_r9c_factconsolidation", fc),
            "ov": write("fig_r9d_overlay", ov)}


# --------------------------------------------------------------------------------------------- R10 memory, real conversations
def memory_real() -> dict:
    real = []
    lo = J(R2 / "qwen_dcm_locomo.json")["per_question"]
    lo_ans = [q for q in lo if not q.get("is_adversarial")]
    rr = [q for q in J(R3 / "v3_rawrag_lite.json")["locomo"]["per_question"] if not q.get("is_adversarial")]
    ov = [q for q in J(R3 / "v3_dcm_overlay_real.json")["locomo"]["per_question"] if not q.get("is_adversarial")]
    lm = J(R2 / "qwen_dcm_longmemeval.json")["per_question"]
    rr2 = J(R3 / "v3_rawrag_lite.json")["longmemeval"]["per_question"]
    ov2 = J(R3 / "v3_dcm_overlay_real.json")["longmemeval"]["per_question"]
    for bench, a, r_, o_ in (("LoCoMo (n=%d)" % len(lo_ans), lo_ans, rr, ov), ("LongMemEval-S (n=%d)" % len(lm), lm, rr2, ov2)):
        vals = {"Flat memory": pct(q["flat_judge_self_qwen"] for q in a), "DCM (stored read path)": pct(q["judge_self_qwen"] for q in a),
                "Flat + rerank (RAW-RAG-lite)": pct(q["rag_judge_self_qwen"] for q in r_), "DCM overlay + rerank": pct(q["rag_judge_self_qwen"] for q in o_)}
        for arm, v in vals.items():
            real.append({"benchmark": bench, "arm": arm, "judged_acc": v})
    g = {(r["benchmark"].split(" ")[0], r["arm"]): r["judged_acc"] for r in real}
    for k, v in ((("LoCoMo", "Flat memory"), 34.5), (("LoCoMo", "DCM (stored read path)"), 34.2), (("LoCoMo", "Flat + rerank (RAW-RAG-lite)"), 37.1),
                 (("LoCoMo", "DCM overlay + rerank"), 37.8), (("LongMemEval-S", "Flat memory"), 56.9), (("LongMemEval-S", "DCM (stored read path)"), 52.8),
                 (("LongMemEval-S", "Flat + rerank (RAW-RAG-lite)"), 63.2), (("LongMemEval-S", "DCM overlay + rerank"), 61.8)):
        check(f"real {k}", g[k], v, "[A] §6.9 H10/H12 table")
    Jd = J(R2 / "dcm_independent_judge_v2.json")
    judge = []
    for b, lab in (("locomo", "LoCoMo"), ("longmemeval", "LongMemEval-S")):
        a = Jd[b]["agreement_with_self_judge"]
        judge.append({"benchmark": lab, "arm": "DCM", "kappa": a["dcm_kappa"], "agree_pct": a["dcm_pct"],
                      "self_acc": Jd[b]["self"]["dcm_acc"], "indep_acc": Jd[b]["indep"]["dcm_acc"]})
        judge.append({"benchmark": lab, "arm": "Flat", "kappa": a["flat_kappa"], "agree_pct": a["flat_pct"],
                      "self_acc": Jd[b]["self"]["flat_acc"], "indep_acc": Jd[b]["indep"]["flat_acc"]})
    check("judge locomo dcm kappa", judge[0]["kappa"], 0.928, "[A] §8.1 R2-8", 0.006)
    S = J(R3 / "v3_joint_eval.json")["summary"]
    joint = [{"system": k, "history_recovery": v["history_recovery"], "stale_violation_conv_pct": v["stale_violation_conv_pct"],
              "rec_relevance": v["rec_relevance"], "avg_tokens_in": v["avg_tokens_in"]} for k, v in S.items()]
    check("H8 full DCM history", S["HDQA + full DCM"]["history_recovery"], 98.3, "[A] §8.3 item 6")
    check("H8 flat history", S["HDQA + flat memory"]["history_recovery"], 88.3, "[A] §8.3 item 6")
    return {"real": write("fig_r10a_real_conversations", real), "judge": write("fig_r10b_judge_agreement", judge),
            "joint": write("fig_r10c_joint", joint)}


# --------------------------------------------------------------------------------------------- R11 entity linking
def linking() -> list[dict]:
    E = J(R2 / "qwen_exp3_entity_linking.json")
    rows = []
    for ds in ("webqsp", "cwq"):
        for cond in ("gold_anchors", "drop20_anchors", "drop40_anchors", "predicted_open_anchors"):
            for pol in ("strict", "comp"):
                v = E[ds]["summary"][f"{cond}_{pol}"]
                rows.append({"set": ds, "anchors": cond, "policy": pol, "n": v["n"], "acc": v["acc"], "ci_lo": v["ci95"][0], "ci_hi": v["ci95"][1]})
        rows.append({"set": ds, "anchors": "open_linker_anchor_recall", "policy": "", "n": E[ds]["n"], "acc": E[ds]["open_linker_anchor_recall_pct"],
                     "ci_lo": "", "ci_hi": ""})
    g = {(r["set"], r["anchors"], r["policy"]): r["acc"] for r in rows}
    check("Exp3 webqsp pred strict", g[("webqsp", "predicted_open_anchors", "strict")], 69, "[P] §6a")
    check("Exp3 cwq gold strict", g[("cwq", "gold_anchors", "strict")], 37, "[P] §6a")
    return write("fig_r11_linking", rows)


# --------------------------------------------------------------------------------------------- per-question call counts
def calls_per_question() -> list[dict]:
    """LLM calls for every question, HDQA (accounting of bench/analyze_efficiency.py) and Think-on-Graph (metered)."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("ae", REPO / "bench/analyze_efficiency.py")
    ae = importlib.util.module_from_spec(spec); spec.loader.exec_module(ae)
    rows = []
    for name in ("webqsp", "cwq", "metaqa3", "kgqagen"):
        T = J(R3 / f"cmp_tog_{name}.json")["items"]; H = ae.hdqa(name)
        for r in T:
            k = ae.key(name, r)
            if k in H:
                rows.append({"set": name, "system": "HDQA", "calls": H[k]["calls"]})
                rows.append({"set": name, "system": "Think-on-Graph", "calls": r["calls"]})
    for name, (h, t) in (("webqsp", (2.2, 6.9)), ("cwq", (2.8, 11.8)), ("kgqagen", (2.0, 5.6))):
        check(f"calls mean {name} HDQA", statistics.mean(x["calls"] for x in rows if x["set"] == name and x["system"] == "HDQA"), h, "[X] W20", 0.06)
        check(f"calls mean {name} ToG", statistics.mean(x["calls"] for x in rows if x["set"] == name and x["system"] == "Think-on-Graph"), t, "[X] W20", 0.06)
    return write("fig_calls_per_question", rows)


# --------------------------------------------------------------------------------------------- judge confusion matrices
def judge_confusion() -> list[dict]:
    Jd = J(R2 / "dcm_independent_judge_v2.json")
    lo = {(q["conv_id"], q["question"]): q for q in J(R2 / "qwen_dcm_locomo.json")["per_question"] if not q.get("is_adversarial")}
    lm = {q["question_id"]: q for q in J(R2 / "qwen_dcm_longmemeval.json")["per_question"]}
    rows = []
    def lo_get(v):   # verdict questions are truncated: match on conversation id and question prefix, uniquely
        hits = [q for (c, text), q in lo.items() if c == v["i"] and text.startswith(v["q"])]
        assert len(hits) == 1, (v["i"], v["q"], len(hits))
        return hits[0]

    for bench, lab, getself in (("locomo", "LoCoMo", lo_get), ("longmemeval", "LongMemEval-S", lambda v: lm[v["i"]])):
        for arm, sk in (("dcm", "judge_self_qwen"), ("flat", "flat_judge_self_qwen")):
            m = {(a, b): 0 for a in (0, 1) for b in (0, 1)}
            for v in Jd[bench]["verdicts"]:
                m[(int(getself(v)[sk]), int(v[arm]))] += 1
            n = sum(m.values()); po = (m[(0, 0)] + m[(1, 1)]) / n
            pe = ((m[(1, 0)] + m[(1, 1)]) * (m[(0, 1)] + m[(1, 1)]) + (m[(0, 0)] + m[(0, 1)]) * (m[(0, 0)] + m[(1, 0)])) / n ** 2
            kappa = (po - pe) / (1 - pe)
            ref = Jd[bench]["agreement_with_self_judge"][f"{arm}_kappa"]
            check(f"kappa {bench} {arm} from verdicts", kappa, ref, "dcm_independent_judge_v2.json", 0.006)
            rows.append({"benchmark": lab, "arm": "DCM" if arm == "dcm" else "Flat", "n": n, "self0_indep0": m[(0, 0)], "self0_indep1": m[(0, 1)],
                         "self1_indep0": m[(1, 0)], "self1_indep1": m[(1, 1)], "kappa": round(kappa, 3)})
    return write("fig_judge_confusion", rows)


def load_all() -> dict:
    d = {"comparators": comparators(), "efficiency": efficiency(), "backbones": backbones(), "stages": stages(),
         "counterfactual": counterfactual(), "stress": stress(), "bounds": bounds(), "decomposition": decomposition(),
         "memory_write": memory_write(), "memory_real": memory_real(), "linking": linking(),
         "calls": calls_per_question(), "judge_cm": judge_confusion()}
    with open(OUT / "verification.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["quantity", "value_from_result_file", "documented_value", "documented_in", "status"])
        w.writerows(CHECKS)
    return d


if __name__ == "__main__":
    load_all()
    print(f"{len(CHECKS)} checks passed; CSVs in {OUT.relative_to(REPO)}")
