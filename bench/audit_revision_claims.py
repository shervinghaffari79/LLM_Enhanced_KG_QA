"""
Zero-cost, stdlib-only audit of the R1-revision claims against the stored raw JSONs.

Re-derives (rather than trusts) the headline numbers in docs/revision/REVISION_RESULTS_SUMMARY.md and
flags validity risks found in the per-question records. Usage:

    python3 -I bench/audit_revision_claims.py            # prints the audit
    python3 -I bench/audit_revision_claims.py --sheet    # also writes the blind human-annotation CSV

Output of a run is quoted in docs/revision/R1_RESPONSE_VALIDATION_AUDIT.md.
"""
from __future__ import annotations

import csv
import json
import random
import re
import sys
from collections import Counter
from math import comb
from pathlib import Path

R = Path(__file__).resolve().parent.parent / "results"


def mcnemar_exact(a_only: int, b_only: int) -> float:
    n = a_only + b_only
    if n == 0:
        return 1.0
    k = min(a_only, b_only)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)


def paired(pq, a, b, key="hit"):
    x = sum(1 for q in pq if q["results"][a][key] and not q["results"][b][key])
    y = sum(1 for q in pq if q["results"][b][key] and not q["results"][a][key])
    return x, y, mcnemar_exact(x, y)


def has_answer_line(text: str) -> bool:
    return re.search(r"ANSWER:", text or "", re.I) is not None


def audit_exp1():
    print("\n[A1] Qwen cross-backbone + CoT comparator (exp1_5) -- recompute & format audit")
    d = json.load(open(R / "qwen_exp1_5_cross_backbone_cot.json"))
    for ds in ("webqsp", "cwq"):
        pq = d[ds]["per_question"]
        n = len(pq)
        print(f"  == {ds} (n={n})")
        for arm in pq[0]["results"]:
            rs = [q["results"][arm] for q in pq]
            raw = sum(r["hit"] for r in rs)
            noncomp = [r for r in rs if not has_answer_line(r["answer_text"])]
            nc_hits = sum(r["hit"] for r in noncomp)
            trunc = sum(1 for r in rs if r["output_tokens"] >= 250) if "CoT" in arm else None
            print(f"   {arm:28s} acc={raw/n*100:5.1f} | no-ANSWER-line={len(noncomp):2d} (hits from them={nc_hits:2d})"
                  f" | acc if non-compliant=miss={(raw-nc_hits)/n*100:5.1f}" + (f" | CoT out>=250tok={trunc}" if trunc is not None else ""))
        for a, b in [("HDQA-strict", "Dense RAG (matched budget)"), ("HDQA-strict", "CoT + Relation-Guided"),
                     ("HDQA-strict", "CoT + Dense RAG"), ("HDQA-strict", "No decomposition"),
                     ("HDQA-strict", "IO (no-KG)"), ("HDQA-complementary", "HDQA-strict"),
                     ("HDQA-complementary", "IO (no-KG)")]:
            x, y, p = paired(pq, a, b)
            print(f"   paired {a} vs {b}: {x}/{y}  exact-McNemar p={p:.4f}")
        fb = sum(1 for q in pq if len(q["sub_questions"]) == 1)
        print(f"   decomposition produced a single sub-question for {fb}/{n} items; mean #sub-q={sum(len(q['sub_questions']) for q in pq)/n:.2f}")


def audit_exp2_exp3():
    print("\n[A2] Retrieval bounds (exp2): is any shipped-vs-alternative difference significant?")
    d = json.load(open(R / "qwen_exp2_retrieval_bounds.json"))
    for ds in ("webqsp", "cwq"):
        pq = d[ds]["per_question"]
        for pol in ("strict", "comp"):
            for cfg in ("rel_h2_r20", "hop_h3_r12", "hop_h4_r12"):
                x, y, p = paired(pq, f"shipped_h2_r12_{pol}", f"{cfg}_{pol}")
                print(f"   {ds:6s} {pol:6s} shipped vs {cfg}: {x}/{y} p={p:.3f}")
    print("\n[A3] Entity-linking (exp3): instrumentation + significance of drops")
    d = json.load(open(R / "qwen_exp3_entity_linking.json"))
    for ds in ("webqsp", "cwq"):
        s = d[ds]["summary"]
        print(f"   {ds}: avg_retrieved(gold)={s['gold_anchors_strict']['avg_retrieved']}  gold_recall_retrieved={s['gold_anchors_strict']['gold_recall_retrieved']}  (None/0 => not instrumented in stored run)")
        pq = d[ds]["per_question"]
        for reg in ("drop20_anchors", "drop40_anchors", "predicted_open_anchors"):
            x, y, p = paired(pq, "gold_anchors_comp", f"{reg}_comp")
            print(f"   {ds:6s} comp gold vs {reg}: {x}/{y} p={p:.3f}")


def audit_exp4():
    print("\n[A4] KGQAGen stress (exp4): significance + leakage indicators")
    d = json.load(open(R / "qwen_exp4_kgqagen_stress.json"))
    pq = d["per_question"]
    for reg in ("complete_random", "proof75_random", "proof50_random", "complete_hard"):
        x, y, p = paired(pq, f"{reg}__strict", f"{reg}__dense")
        s = d["summary"]
        print(f"   {reg:16s} strict_ctx_recall={s[f'{reg}__strict']['gold_recall_context']} dense_ctx_recall={s[f'{reg}__dense']['gold_recall_context']}  strict-vs-dense {x}/{y} p={p:.4f}")
    for reg in ("proof75_random", "proof50_random"):
        x, y, p = paired(pq, f"{reg}__strict", f"{reg}__comp")
        print(f"   {reg:16s} strict vs complementary (strict set-EM): {x}/{y} p={p:.4f}")
    print("   NOTE: bench/data.py sets q_entity = subjects of the GOLD PROOF; strict ctx recall of 100% here vs ~77% on WebQSP "
          "with true topic entities indicates oracle-anchor leakage in the relation-guided arms only.")


def audit_provenance(write_sheet: bool):
    print("\n[A5] Provenance audit -- summary vs file")
    p = json.load(open(R / "provenance_audit_90.json"))
    print(f"   auditor={p['auditor_model']} n_total={p['n_total']} (file name says 90)")
    for k, v in p["by_declared_source"].items():
        print(f"   declared={k:10s} n={v['n']:2d} full={v['full_entailment_pct']}% partial={v['partial_entailment_pct']}% none={v['none_entailment_pct']}%  source_label_valid(auditor)={v['source_label_valid_pct']}%")
    par = [i for i in p["items"] if i["declared_source"] == "parametric"]
    print(f"   'parametric avoided false graph claim' (=1-full%)={100*(1-sum(1 for i in par if i['audit_entailment']=='FULL')/len(par)):.1f}%  vs auditor-defined validity {100*sum(i['audit_source_valid'] for i in par)/len(par):.1f}%")
    if write_sheet:
        rng = random.Random(7)
        items = list(p["items"])
        rng.shuffle(items)  # blind: shuffled, no declared source / auditor verdict columns
        out = R / "provenance_human_annotation_sheet.csv"
        with open(out, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["item_no", "dataset", "id", "question", "gold", "model_answer",
                        "annotator_1_entailment(FULL/PARTIAL/NONE)", "annotator_2_entailment(FULL/PARTIAL/NONE)",
                        "annotator_1_answer_uses_graph(yes/no/partly)", "annotator_2_answer_uses_graph(yes/no/partly)", "notes"])
            key = []
            for k, it in enumerate(items, 1):
                w.writerow([k, it["dataset"], it["id"], it["question"], "; ".join(map(str, it["gold"])) if isinstance(it["gold"], list) else it["gold"],
                            "; ".join(map(str, it["pred"])) if isinstance(it["pred"], list) else it["pred"], "", "", "", "", ""])
                key.append({"item_no": k, "id": it["id"], "dataset": it["dataset"], "declared_source": it["declared_source"],
                            "auditor_entailment": it["audit_entailment"]})
        json.dump(key, open(R / "provenance_human_annotation_key.json", "w"), indent=1)
        print(f"   wrote blind sheet {out.name} (+ key json). NOTE: annotators also need the retrieved triples per item; "
              "provenance_audit_90.json stores only n_context_triples, NOT the triples: regenerate the retrieved context for these item ids before annotation (not yet implemented).")


def audit_dcm():
    print("\n[A6] DCM -- real-data store behaviour and consolidation benchmark construction")
    lo = json.load(open(R / "qwen_dcm_locomo.json"))["store_stats_aggregate"]
    print(f"   LoCoMo: raw={lo['total_raw_writes']} active={lo['total_active_canonical']} superseded={lo['total_inactive_superseded']} "
          f"-> active reduction {100*(1-lo['total_active_canonical']/lo['total_raw_writes']):.1f}%, store-size vs flat {100*(1-lo['avg_dcm_kb']/lo['avg_flat_kb']):.2f}%")
    lme = json.load(open(R / "qwen_dcm_longmemeval.json"))["overall"]
    print(f"   LongMemEval-S: raw={lme['avg_raw_writes']} active={lme['avg_active_entries']} inactive={lme['avg_inactive_entries']} "
          f"-> active reduction {100*(1-lme['avg_active_entries']/lme['avg_raw_writes']):.1f}%")
    ab = json.load(open(R / "qwen_dcm_consolidation_ablation.json"))["arms"]
    for a, v in ab.items():
        wd = v["write_diagnostics"]
        print(f"   {a:22s} conflict P/R={wd['conflict_precision']}/{wd['conflict_recall']} FP={wd['fp']} (benchmark passes gold `attribute` slot labels into the write path)")
    print("   Consolidation benchmark is hand-templated: 20 entities x fixed sentence templates; per-task n = 40/20/20/20 -> 1 item = 2.5-5 pp.")
    print("   No Flat-RAG-vs-DCM accuracy comparison exists on LoCoMo/LongMemEval with the Qwen reader.")


def main():
    audit_exp1()
    audit_exp2_exp3()
    audit_exp4()
    audit_provenance("--sheet" in sys.argv)
    audit_dcm()


if __name__ == "__main__":
    main()
