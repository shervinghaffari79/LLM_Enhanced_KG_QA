"""
v3 DCM component ablation on the BLIND consolidation benchmark (720 writes, 240 QA, hard negatives, paraphrased duplicates).

Question per row: does each architectural element earn its place?

  Flat memory                           baseline retrieval
  Dedup only (no guard)                 the shipped dedup (shows false merges)
  Dedup only (+numeric guard)           safe dedup
  Supersession only (learned)           stale-fact retirement without dedup
  Single cylinder                       no polarity-separated cylinders
  Dual cylinder, no layers              cylinders but one abstraction layer
  Unrestricted semantic links           dedup / conflict comparisons across layers
  Full DCM                              dedup(+guard) + learned supersession, dual cylinders, three layers

The write-path conflict detector is the learned pair classifier (trained on a slot-/entity-disjoint luna set, never on this
benchmark).  The same regex-router write path is also scored (write-path metrics only, no QA) for comparison.  All QA uses
the same history-aware read path, so differences come from the memory structure.

    python bench/v3/dcm_ablation.py --outdir /content/results_v3 --workers 4 --encoder-device cuda
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "bench"))
import colab_qwen_dcm as D   # noqa: E402

CONFIGS = [
    # name, store kwargs, uses learned pair scorer
    ("Flat memory",                              dict(enable_dedup=False, enable_supersession=False), False),
    ("Dedup only (no guard)",                    dict(enable_dedup=True, enable_supersession=False), False),
    ("Dedup only (+numeric guard)",              dict(enable_dedup=True, enable_supersession=False, dedup_guard=True), False),
    ("Supersession only (learned)",              dict(enable_dedup=False, enable_supersession=True), True),
    ("Single cylinder",                          dict(enable_dedup=True, enable_supersession=True, dedup_guard=True, single_cylinder=True), True),
    ("Dual cylinder, no layers",                 dict(enable_dedup=True, enable_supersession=True, dedup_guard=True, single_layer=True), True),
    ("Unrestricted semantic links",              dict(enable_dedup=True, enable_supersession=True, dedup_guard=True, cross_layer=True), True),
    ("Full DCM (learned supersession + guard)",  dict(enable_dedup=True, enable_supersession=True, dedup_guard=True), True),
]
POS = ("update", "polarity_conflict")
NEG = ("coexisting", "background", "initial", "initial_pref", "hard_negative")


def write_metrics(store, n_writes: int) -> dict:
    tp = fp = fn = tn = 0
    d_tp = d_fn = d_fp = 0
    n_nondup = 0
    merge_pairs = []
    for lg in store.write_log:
        gt = lg["gt_type"]
        sup, con = lg["action"] == "superseded", lg["action"] == "consolidated"
        if gt in POS:
            tp, fn = (tp + 1, fn) if sup else (tp, fn + 1)
        elif gt in NEG:
            fp, tn = (fp + 1, tn) if sup else (fp, tn + 1)
        if gt == "duplicate":
            d_tp, d_fn = (d_tp + 1, d_fn) if con else (d_tp, d_fn + 1)
        else:
            n_nondup += 1
            if con:
                d_fp += 1
        if con and gt != "duplicate" and len(merge_pairs) < 8:
            merge_pairs.append({"gt": gt, "merged_into": lg.get("merged_into_text"), "sim": lg.get("sim")})
    f1 = lambda p, r: round(2 * p * r / max(p + r, 1e-9), 1)
    cp, cr = 100 * tp / max(tp + fp, 1), 100 * tp / max(tp + fn, 1)
    dp, dr = 100 * d_tp / max(d_tp + d_fp, 1), 100 * d_tp / max(d_tp + d_fn, 1)
    return {"conflict_precision": round(cp, 1), "conflict_recall": round(cr, 1), "conflict_f1": f1(cp, cr),
            "false_forgetting_pct": round(100 * fp / max(fp + tn, 1), 2), "tp": tp, "fp": fp, "fn": fn,
            "dedup_precision": round(dp, 1), "dedup_recall": round(dr, 1), "dedup_f1": f1(dp, dr),
            "false_merge_rate_pct": round(100 * d_fp / max(n_nondup, 1), 2), "false_merges": d_fp, "example_false_merges": merge_pairs}


def storage_metrics(store, st: dict) -> dict:
    dim = 384
    n_entries = st["total_stored_entries"]
    return {"active_entries": st["active_canonical"], "total_stored_entries": n_entries, "serialized_kb": st["serialized_kb"],
            "embedding_index_kb": round(n_entries * dim * 4 / 1024, 1), "active_store_est_tokens": st["active_store_est_tokens"]}


def run(outdir: Path, top_ks=(3, 12), workers: int = 4, qa_limit: int = 0):
    writes, qa_items = D._build_blind_consolidation_benchmark(seed=13)
    if qa_limit:   # smoke test only: keep the first N QA items per task family
        seen, keep = {}, []
        for it in qa_items:
            seen[it['task']] = seen.get(it['task'], 0) + 1
            if seen[it['task']] <= qa_limit:
                keep.append(it)
        qa_items = keep
    writes = [{**{k: v for k, v in w.items() if k not in ("attribute",)}, "attribute": None} for w in writes]
    print(f"[v3 DCM ablation] {len(writes)} writes, {len(qa_items)} QA items", flush=True)
    scorer = D._get_learned_pair_scorer()
    out = {"top_ks": list(top_ks), "n_writes": len(writes), "configs": {}}
    for name, kw, learned in CONFIGS:
        t0 = time.time()
        kw_l = dict(kw, **({"pair_scorer": scorer} if learned else {}))
        store = D.FastDCMStore(**kw_l)
        st = store.batch_ingest(writes)
        rec = {"write_metrics": write_metrics(store, len(writes)), "storage": storage_metrics(store, st), "qa": {}}
        if learned:   # regex-router counterpart of the same structure (write-path metrics only)
            kw_r = dict(kw)
            s2 = D.FastDCMStore(**kw_r)
            s2.batch_ingest(writes)
            rec["write_metrics_regex_router"] = write_metrics(s2, len(writes))
        for k in top_ks:
            def eval_qa(item, k=k):
                ret = store.retrieve_history_aware(item["question"], top_k=k)
                ctx = D._format_mem_context(ret)
                r = D._llm_chat(D.MEMORY_READER_SYSTEM, f"RETRIEVED MEMORY:\n{ctx}\n\nQUESTION:\n{item['question']}", max_tokens=96)
                p_low = r["text"].lower()
                if item["task"] == "FC-MH-update":
                    subem = int(all(part.lower() in p_low for part in item["gold_parts"]))
                elif item["task"] == "FC-polarity":
                    subem = int(any(w in p_low for w in ("dislike", "stopped", "does not like", "doesn't like", "no longer")))
                else:
                    subem = int(item["gold"].lower() in p_low)
                return {"task": item["task"], "subem": subem, "input_tokens": r["input_tokens"], "pred": r["text"], "question": item["question"]}
            with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
                recs = list(ex.map(eval_qa, qa_items))
            by = {}
            for task in sorted({r["task"] for r in recs}):
                sub = [r for r in recs if r["task"] == task]
                by[task] = {"n": len(sub), "subem": round(100 * statistics.mean(r["subem"] for r in sub), 1)}
            rec["qa"][f"k{k}"] = {"by_task": by, "avg_reader_input_tokens": round(statistics.mean(r["input_tokens"] for r in recs), 1),
                                  "overall_subem": round(100 * statistics.mean(r["subem"] for r in recs), 1), "per_item": recs}
        out["configs"][name] = rec
        (outdir / "v3_dcm_ablation.json").write_text(json.dumps(out, indent=1))
        wm = rec["write_metrics"]
        print(f"  {name:42s} conflictP/R={wm['conflict_precision']}/{wm['conflict_recall']} FF={wm['false_forgetting_pct']}% dedupP/R={wm['dedup_precision']}/{wm['dedup_recall']} "
              f"active/total={rec['storage']['active_entries']}/{rec['storage']['total_stored_entries']} "
              + " ".join(f"k{k}:{rec['qa'][f'k{k}']['overall_subem']}" for k in top_ks) + f" ({time.time()-t0:.0f}s)", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--model", default="Qwen/Qwen3.8-27B")
    ap.add_argument("--encoder-device", default="cpu")
    ap.add_argument("--outdir", default="/content/results_v3")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--qa-limit", type=int, default=0, help="smoke test: QA items per task family (0 = all)")
    a = ap.parse_args()
    outdir = Path(a.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    D.init_models(a.base_url, a.model, encoder_device=a.encoder_device)
    run(outdir, workers=a.workers, qa_limit=a.qa_limit)
    print("\n[V3 DCM ABLATION COMPLETE]")


if __name__ == "__main__":
    main()
