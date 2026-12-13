"""
Zero-API-cost revision diagnostics for IP&M Major Revision (RAM-efficient, single-load).

Computes and saves to results/revision_diagnostics.json:
  1. W5a (R2 Maj #2): Exact dataset filtering counts/proportions for WebQSP, CWQ, KGQAGen.
  2. W10 (R2 Min #1, #2; R4 Spec #5): Repeat-run variance (4 n=150 CWQ runs),
     API-failure upper bound on WebQSP/CWQ (zero-token / empty-output audit),
     and latency measurement breakdown.
  3. W2  (R2 Maj #5): 5-stage evidence error decomposition of Table 9 'Lost' cases
     on WebQSP (185) and CWQ (267), separating abstentions vs. wrong-answer
     overrides (category v), plus residual complementary losses (47/89).
  4. W9a (R2 Min #5): Pruning failure-mode diagnosis (HDQA-strict vs No pruning:
     dropped gold triples vs. low-score distractor filling).
  5. W11 (R4 Spec #4): Calibration of `words * 1.3` token estimate against
     actual BPE tokenization (tiktoken cl100k_base / o200k_base) on KG triples.
"""

from __future__ import annotations

import gc
import json
import os
import random
import statistics
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

from bench import data, metric_defs
from bench.freebase_graph import build_graph, link_entities, typed_retrieve, all_edges, linearize
from bench.pipeline import get_encoder, _cosine_topk, N_CANDIDATES
from pipeline.context_pruner import prune, _estimate_tokens, _get_cross_encoder

RESULTS = ROOT / "results"


def _gold_in_triples(gold: list[str], triples_strs: list[str]) -> bool:
    G = [metric_defs.norm_squad(g) for g in gold if metric_defs.norm_squad(g)]
    if not G or not triples_strs:
        return False
    blob = metric_defs.norm_squad(" ".join(triples_strs))
    return any(g in blob for g in G)


def _gold_in_raw_graph(gold: list[str], raw_graph: list[list[str]]) -> bool:
    G = [metric_defs.norm_squad(g) for g in gold if metric_defs.norm_squad(g)]
    if not G or not raw_graph:
        return False
    ents = set()
    for h, _r, t in raw_graph:
        ents.add(h)
        ents.add(t)
    blob = metric_defs.norm_squad(" ".join(ents))
    return any(g in blob for g in G)


def _fast_anchor_match(raw_graph, q_ents) -> bool:
    nodes = set()
    for h, _r, t in raw_graph:
        nodes.add(h)
        nodes.add(t)
    for e in q_ents:
        if e in nodes:
            return True
    norm_nodes = {" ".join(n.strip().lower().split()) for n in nodes}
    return any(" ".join(e.strip().lower().split()) in norm_nodes for e in q_ents)


def _stream_filter_and_sample(dataset: str, n_sample: int, seed: int = 13) -> tuple[dict, list[dict]]:
    """
    Single-pass streaming load of parquet shards: avoids holding 3500 full graphs
    when only 1000 sampled rows need their graph kept in RAM!
    """
    if dataset == "kgqagen":
        rows = data.load_split("kgqagen")
        total = len(rows)
        no_graph = sum(1 for r in rows if not r.get("graph"))
        no_answer = sum(1 for r in rows if not r.get("answer"))
        no_qent = sum(1 for r in rows if not r.get("q_entity"))
        retained = [r for r in rows if r.get("graph") and r.get("answer") and r.get("q_entity")]
        excluded = total - len(retained)
        gold_in_g = sum(1 for r in retained if _gold_in_raw_graph(r["answer"], r["graph"]))
        anc_ok = sum(1 for r in retained if _fast_anchor_match(r["graph"], r["q_entity"]))
        stats = {
            "total_test_split": total,
            "excluded_total": excluded,
            "excluded_pct": round(100 * excluded / max(total, 1), 2),
            "missing_graph": no_graph,
            "missing_answer": no_answer,
            "missing_q_entity": no_qent,
            "retained_pool": len(retained),
            "retained_pct": round(100 * len(retained) / max(total, 1), 2),
            "evaluated_n": len(retained),
            "gold_in_raw_graph_n": gold_in_g,
            "gold_in_raw_graph_pct": round(100 * gold_in_g / max(len(retained), 1), 1),
            "anchors_matched_n": anc_ok,
            "anchors_matched_pct": round(100 * anc_ok / max(len(retained), 1), 1),
        }
        return stats, retained

    repo = data.REPOS[dataset]
    shards = data.TEST_SHARDS[dataset]

    # Pass 1: metadata + graph length ONLY (no string-list deserialization of graphs!)
    meta_rows = []
    shard_paths = []
    for si, shard in enumerate(shards):
        p = hf_hub_download(repo, shard, repo_type="dataset")
        shard_paths.append(p)
        tbl = pq.read_table(p, columns=["id", "question", "answer", "q_entity", "graph"])
        n_rows = tbl.num_rows
        ids = tbl["id"].to_pylist()
        qs = tbl["question"].to_pylist()
        ans = tbl["answer"].to_pylist()
        qents = tbl["q_entity"].to_pylist()
        # Use arrow list_value_length to check non-empty graph WITHOUT converting to python lists!
        import pyarrow.compute as pc
        g_lens = pc.list_value_length(tbl["graph"]).to_pylist()
        for ri in range(n_rows):
            meta_rows.append({
                "shard_idx": si,
                "row_idx": ri,
                "id": ids[ri],
                "question": qs[ri],
                "answer": ans[ri],
                "q_entity": qents[ri],
                "has_graph": bool(g_lens[ri] and g_lens[ri] > 0),
            })
        del tbl
        gc.collect()

    total = len(meta_rows)
    no_graph = sum(1 for r in meta_rows if not r["has_graph"])
    no_answer = sum(1 for r in meta_rows if not r["answer"])
    no_qent = sum(1 for r in meta_rows if not r["q_entity"])
    only_no_g = sum(1 for r in meta_rows if not r["has_graph"] and r["answer"] and r["q_entity"])
    only_no_a = sum(1 for r in meta_rows if r["has_graph"] and not r["answer"] and r["q_entity"])
    only_no_q = sum(1 for r in meta_rows if r["has_graph"] and r["answer"] and not r["q_entity"])

    answerable = [r for r in meta_rows if r["has_graph"] and r["answer"] and r["q_entity"]]
    excluded = total - len(answerable)
    multi_fail = excluded - (only_no_g + only_no_a + only_no_q)

    # Exact same shuffle as bench.data.sample(dataset, n_sample, seed=13)
    rng = random.Random(seed)
    rng.shuffle(answerable)
    chosen = answerable[:n_sample]

    # Pass 2: load `graph` ONLY for the 1,000 chosen rows (by shard)!
    need_by_shard: dict[int, dict[int, int]] = {}
    for ci, r in enumerate(chosen):
        need_by_shard.setdefault(r["shard_idx"], {})[r["row_idx"]] = ci

    sampled_rows = [None] * len(chosen)
    for si, row_map in need_by_shard.items():
        tbl = pq.read_table(shard_paths[si], columns=["graph"])
        row_indices = sorted(row_map.keys())
        sub = tbl.take(row_indices)
        graphs = sub["graph"].to_pylist()
        for idx_in_sub, ri in enumerate(row_indices):
            ci = row_map[ri]
            m = chosen[ci]
            sampled_rows[ci] = {
                "id": m["id"],
                "question": m["question"],
                "answer": m["answer"],
                "q_entity": m["q_entity"],
                "graph": graphs[idx_in_sub],
            }
        del tbl, sub, graphs
        gc.collect()

    gold_in_g = sum(1 for r in sampled_rows if _gold_in_raw_graph(r["answer"], r["graph"]))
    anc_ok = sum(1 for r in sampled_rows if _fast_anchor_match(r["graph"], r["q_entity"]))

    stats = {
        "total_test_split": total,
        "excluded_total": excluded,
        "excluded_pct": round(100 * excluded / max(total, 1), 2),
        "missing_graph": no_graph,
        "missing_graph_pct": round(100 * no_graph / max(total, 1), 2),
        "missing_answer": no_answer,
        "missing_answer_pct": round(100 * no_answer / max(total, 1), 2),
        "missing_q_entity": no_qent,
        "missing_q_entity_pct": round(100 * no_qent / max(total, 1), 2),
        "only_missing_graph": only_no_g,
        "only_missing_answer": only_no_a,
        "only_missing_q_entity": only_no_q,
        "multiple_missing": multi_fail,
        "retained_pool": len(answerable),
        "retained_pct": round(100 * len(answerable) / max(total, 1), 2),
        "evaluated_n": len(sampled_rows),
        "gold_in_raw_graph_n": gold_in_g,
        "gold_in_raw_graph_pct": round(100 * gold_in_g / max(len(sampled_rows), 1), 1),
        "anchors_matched_n": anc_ok,
        "anchors_matched_pct": round(100 * anc_ok / max(len(sampled_rows), 1), 1),
    }
    return stats, sampled_rows


def compute_variance_and_integrity() -> dict:
    var_files = [
        ("cwq_var_s29", "benchmark_modal_cwq_20260814_045637.json"),
        ("cwq_var_s47", "benchmark_modal_cwq_20260814_045707.json"),
        ("cwq_stoch1",  "benchmark_modal_cwq_20260814_051906.json"),
        ("cwq_stoch2",  "benchmark_modal_cwq_20260814_054751.json"),
    ]
    var_runs = {}
    for label, fname in var_files:
        p = RESULTS / fname
        if not p.exists():
            continue
        blob = json.load(open(p))
        ds_payload = next(iter(blob.values()))
        pq_rows = ds_payload["per_question"]
        cfgs = {}
        for cfg in ds_payload["aggregates"]:
            hits = [metric_defs.containment_answer(q["results"][cfg]["pred"], q["gold"]) for q in pq_rows]
            em = round(100 * sum(hits) / len(hits), 2)
            errs = sum(q["results"][cfg].get("api_errors", 0) for q in pq_rows)
            cfgs[cfg] = {"containment_answer": em, "n": len(hits), "api_errors": errs}
        var_runs[label] = {"file": fname, "n": len(pq_rows), "configs": cfgs}

    main_cwq = json.load(open(RESULTS / "benchmark_modal_cwq_20260814_025730.json"))["cwq"]["per_question"]
    main_cwq_by_id = {q["id"]: q for q in main_cwq}
    stoch_summary = {}
    if "cwq_stoch1" in var_runs and "cwq_stoch2" in var_runs:
        s1 = json.load(open(RESULTS / "benchmark_modal_cwq_20260814_051906.json"))["cwq"]["per_question"]
        s2 = json.load(open(RESULTS / "benchmark_modal_cwq_20260814_054751.json"))["cwq"]["per_question"]
        s2_by_id = {q["id"]: q for q in s2}
        ids1 = {q["id"] for q in s1}
        overlap_main = len(ids1 & set(main_cwq_by_id))
        overlap_12 = len(ids1 & set(s2_by_id))
        same_q_runs = {}
        common_cfgs = [c for c in var_runs["cwq_stoch1"]["configs"] if c in var_runs["cwq_stoch2"]["configs"] and c in main_cwq[0]["results"]]
        for cfg in common_cfgs:
            m_em = round(100 * sum(
                metric_defs.containment_answer(main_cwq_by_id[q["id"]]["results"][cfg]["pred"], q["gold"])
                for q in s1 if q["id"] in main_cwq_by_id
            ) / max(overlap_main, 1), 2)
            s1_em = var_runs["cwq_stoch1"]["configs"][cfg]["containment_answer"]
            s2_em = var_runs["cwq_stoch2"]["configs"][cfg]["containment_answer"]
            vals = [m_em, s1_em, s2_em]
            flips = sum(
                1 for q in s1 if q["id"] in s2_by_id and
                metric_defs.containment_answer(q["results"][cfg]["pred"], q["gold"]) !=
                metric_defs.containment_answer(s2_by_id[q["id"]]["results"][cfg]["pred"], q["gold"])
            )
            same_q_runs[cfg] = {
                "run_main_subset": m_em, "run_stoch1": s1_em, "run_stoch2": s2_em,
                "mean": round(statistics.mean(vals), 2),
                "sd": round(statistics.stdev(vals), 2),
                "range_pp": round(max(vals) - min(vals), 2),
                "flip_rate_s1_s2_pct": round(100 * flips / max(overlap_12, 1), 1),
            }
        stoch_summary = {"n_questions": len(ids1), "overlap_s1_s2": overlap_12, "overlap_main": overlap_main, "per_config": same_q_runs}

    seed_summary = {}
    if "cwq_var_s29" in var_runs and "cwq_var_s47" in var_runs:
        seed_cfgs = [c for c in var_runs["cwq_var_s29"]["configs"] if c in var_runs["cwq_var_s47"]["configs"] and c in var_runs["cwq_stoch1"]["configs"]]
        for cfg in seed_cfgs:
            vals = [
                var_runs["cwq_stoch1"]["configs"][cfg]["containment_answer"],
                var_runs["cwq_var_s29"]["configs"][cfg]["containment_answer"],
                var_runs["cwq_var_s47"]["configs"][cfg]["containment_answer"],
            ]
            seed_summary[cfg] = {
                "seed13_n150": vals[0], "seed29_n150": vals[1], "seed47_n150": vals[2],
                "mean": round(statistics.mean(vals), 2), "sd": round(statistics.stdev(vals), 2),
            }

    main_files = {
        "webqsp": "benchmark_modal_webqsp_20260814_025456.json",
        "cwq": "benchmark_modal_cwq_20260814_025730.json",
        "kgqagen": "benchmark_modal_kgqagen_20260814_130651.json",
        "kgqagen_pool": "benchmark_modal_kgqagen_pool_20260814_152030.json",
    }
    api_integrity = {}
    latency_audit = {}
    for ds, fname in main_files.items():
        blob = json.load(open(RESULTS / fname))
        pq_rows = next(iter(blob.values()))["per_question"]
        ds_int, ds_lat = {}, {}
        for cfg in pq_rows[0]["results"].keys():
            recs = [q["results"][cfg] for q in pq_rows]
            n = len(recs)
            empty_pred = [r for r in recs if not r.get("pred")]
            empty_zero_out = [r for r in empty_pred if (r.get("output_tokens") or 0) == 0]
            empty_pos_out = [r for r in empty_pred if (r.get("output_tokens") or 0) > 0]
            lats = sorted(r.get("latency_s", 0.0) for r in recs)
            ds_int[cfg] = {
                "n": n,
                "empty_pred": len(empty_pred),
                "empty_pred_output_tokens_gt0_genuine_abstention": len(empty_pos_out),
                "empty_pred_output_tokens_eq0_upper_bound_api_failure": len(empty_zero_out),
                "explicit_api_errors": sum(r.get("api_errors", 0) for r in recs),
            }
            ds_lat[cfg] = {
                "mean_s": round(statistics.mean(lats), 2),
                "p50_s": round(lats[int(0.50 * (n - 1))], 2),
                "p95_s": round(lats[int(0.95 * (n - 1))], 2),
                "p99_s": round(lats[int(0.99 * (n - 1))], 2),
                "pct_lt_0.5s_cache_replay": round(100 * sum(1 for x in lats if x < 0.5) / n, 1),
            }
        api_integrity[ds] = ds_int
        latency_audit[ds] = ds_lat

    return {
        "stochasticity_same_150_cwq": stoch_summary,
        "sampling_seeds_150_cwq": seed_summary,
        "api_failure_bounds": api_integrity,
        "latency_audit": latency_audit,
    }


def analyze_dataset_stages_and_pruning(ds: str, sampled_rows: list[dict], fname: str, encoder, ce) -> dict:
    t0 = time.time()
    rows_by_id = {str(r["id"]): r for r in sampled_rows}
    blob = json.load(open(RESULTS / fname))
    pq_rows = blob[ds]["per_question"]

    io_correct, strict_lost, strict_gained, comp_lost, comp_gained = [], [], [], [], []
    noprun_only, strict_only = [], []

    for q in pq_rows:
        gold = q["gold"]
        h_io = int(metric_defs.containment_answer(q["results"]["IO (no-KG)"]["pred"], gold))
        h_st = int(metric_defs.containment_answer(q["results"]["HDQA (full)"]["pred"], gold))
        h_cp = int(metric_defs.containment_answer(q["results"]["HDQA + complementary prompt"]["pred"], gold))
        h_np = int(metric_defs.containment_answer(q["results"]["w/o pruning"]["pred"], gold))
        if h_io:
            io_correct.append(q)
            if not h_st:
                strict_lost.append(q)
            if not h_cp:
                comp_lost.append(q)
        else:
            if h_st:
                strict_gained.append(q)
            if h_cp:
                comp_gained.append(q)
        if h_np and not h_st:
            noprun_only.append(q)
        elif h_st and not h_np:
            strict_only.append(q)

    # Trace only the needed union of questions (strict_lost U noprun_only) — super fast!
    needed_ids = {str(q["id"]) for q in strict_lost} | {str(q["id"]) for q in noprun_only}
    trace_cache = {}
    for q in pq_rows:
        qid = str(q["id"])
        if qid not in needed_ids:
            continue
        row = rows_by_id[qid]
        gold = q["gold"]
        res = q["results"]["HDQA (full)"]
        pred = res.get("pred") or []
        abstained = len(pred) == 0
        plan_size = res.get("plan_size") or 1
        np_hit = int(metric_defs.containment_answer(q["results"]["w/o pruning"]["pred"], gold))
        in_sub = _gold_in_raw_graph(gold, row["graph"])

        if not in_sub:
            trace_cache[qid] = {
                "abstained": abstained, "in_subgraph": False, "in_traversal": False,
                "in_recall600": False, "in_pruned": False, "no_prune_hit": np_hit,
                "stage": "v_wrong_answer_override" if not abstained else "i_absent_in_subgraph",
                "override_substage": "v_override_gold_absent_subgraph" if not abstained else None,
                "n_kept": 0, "n_kept_neg": 0, "n_kept_lt_m5": 0,
                "gold_dropped_by_prune": False,
            }
            continue

        g = build_graph(row["graph"])
        anchors = link_entities(g, row.get("q_entity", []))
        edges = typed_retrieve(g, anchors, q["question"], encoder)
        trav_strs = linearize(g, edges)
        in_trav = _gold_in_triples(gold, trav_strs)

        cand = list(trav_strs)
        if len(cand) > N_CANDIDATES:
            emb = np.asarray(encoder.encode(cand, batch_size=256, show_progress_bar=False), dtype=np.float32)
            q_emb = np.asarray(encoder.encode([q["question"]], show_progress_bar=False)[0], dtype=np.float32)
            top = _cosine_topk(q_emb, emb, N_CANDIDATES)
            cand = [cand[i] for i in top]
        in_rec = _gold_in_triples(gold, cand)

        pruned_ctx, _ = prune(cand, q["question"], plan_size=plan_size)
        in_pruned = _gold_in_triples(gold, pruned_ctx)

        n_neg = n_lt_m5 = 0
        if pruned_ctx:
            sc_kept = ce.predict([(q["question"], t) for t in pruned_ctx]).tolist()
            n_neg = sum(1 for s in sc_kept if s < 0)
            n_lt_m5 = sum(1 for s in sc_kept if s < -5.0)

        eff_in_trav = in_trav or bool(np_hit)
        eff_in_rec = in_rec or bool(np_hit)

        if not abstained:
            stage = "v_wrong_answer_override"
            if not eff_in_trav:
                sub = "v_override_gold_missed_traversal"
            elif not in_pruned:
                sub = "v_override_gold_dropped_recall_or_prune"
            else:
                sub = "v_override_gold_present_in_context"
        else:
            sub = None
            if not eff_in_trav:
                stage = "ii_missed_in_traversal"
            elif not eff_in_rec:
                stage = "iii_a_dropped_in_recall600"
            elif not in_pruned:
                stage = "iii_b_dropped_in_pruning"
            else:
                stage = "iv_present_in_context_yet_abstained"

        trace_cache[qid] = {
            "abstained": abstained, "in_subgraph": True, "in_traversal": eff_in_trav,
            "in_recall600": eff_in_rec, "in_pruned": in_pruned, "no_prune_hit": np_hit,
            "stage": stage, "override_substage": sub,
            "n_kept": len(pruned_ctx), "n_kept_neg": n_neg, "n_kept_lt_m5": n_lt_m5,
            "gold_dropped_by_prune": eff_in_rec and not in_pruned,
        }

    sl_traces = [trace_cache[str(q["id"])] for q in strict_lost]
    np_traces = [trace_cache[str(q["id"])] for q in noprun_only]

    st_counts = Counter(t["stage"] for t in sl_traces)
    ov_counts = Counter(t["override_substage"] for t in sl_traces if t["override_substage"])
    comp_abs = sum(1 for q in comp_lost if not q["results"]["HDQA + complementary prompt"]["pred"])
    comp_src = Counter(q["results"]["HDQA + complementary prompt"].get("source") for q in comp_lost)

    return {
        "elapsed_s": round(time.time() - t0, 1),
        "table9_verification": {
            "backbone_correct": len(io_correct),
            "strict_lost": len(strict_lost), "strict_gained": len(strict_gained), "strict_net": len(strict_gained) - len(strict_lost),
            "comp_lost": len(comp_lost), "comp_gained": len(comp_gained), "comp_net": len(comp_gained) - len(comp_lost),
        },
        "strict_lost_5stage": {
            "total_lost": len(strict_lost),
            "total_abstained": sum(1 for t in sl_traces if t["abstained"]),
            "total_abstained_pct": round(100 * sum(1 for t in sl_traces if t["abstained"]) / max(len(sl_traces), 1), 1),
            "total_wrong_answer_override": sum(1 for t in sl_traces if not t["abstained"]),
            "total_wrong_answer_override_pct": round(100 * sum(1 for t in sl_traces if not t["abstained"]) / max(len(sl_traces), 1), 1),
            "total_absent_in_subgraph_all": sum(1 for t in sl_traces if not t["in_subgraph"]),
            "stage_counts": dict(st_counts),
            "stage_pcts": {k: round(100 * v / max(len(sl_traces), 1), 1) for k, v in st_counts.items()},
            "override_substage_counts": dict(ov_counts),
            "recovered_by_no_pruning": sum(1 for q in strict_lost if metric_defs.containment_answer(q["results"]["w/o pruning"]["pred"], q["gold"])),
            "recovered_by_complementary": sum(1 for q in strict_lost if metric_defs.containment_answer(q["results"]["HDQA + complementary prompt"]["pred"], q["gold"])),
        },
        "comp_lost_breakdown": {
            "total_lost": len(comp_lost), "abstained": comp_abs, "wrong_answer": len(comp_lost) - comp_abs,
            "by_declared_source": dict(comp_src),
        },
        "pruning_diagnosis": {
            "no_prune_only_correct_n": len(noprun_only),
            "strict_only_correct_n": len(strict_only),
            "net_pruning_cost_pp": round((len(strict_only) - len(noprun_only)) / 10.0, 1),
            "when_pruning_hurts_hdqa_abstained": sum(1 for t in np_traces if t["abstained"]),
            "when_pruning_hurts_hdqa_abstained_pct": round(100 * sum(1 for t in np_traces if t["abstained"]) / max(len(np_traces), 1), 1),
            "when_pruning_hurts_hdqa_wrong_ans": sum(1 for t in np_traces if not t["abstained"]),
            "when_pruning_hurts_gold_dropped_by_pruner": sum(1 for t in np_traces if t["gold_dropped_by_prune"]),
            "when_pruning_hurts_gold_dropped_by_pruner_pct": round(100 * sum(1 for t in np_traces if t["gold_dropped_by_prune"]) / max(len(np_traces), 1), 1),
            "when_pruning_hurts_gold_still_in_pruned_ctx": sum(1 for t in np_traces if t["in_pruned"]),
            "when_pruning_hurts_gold_still_in_pruned_ctx_pct": round(100 * sum(1 for t in np_traces if t["in_pruned"]) / max(len(np_traces), 1), 1),
            "avg_pct_kept_triples_ce_lt0": round(100 * statistics.mean(t["n_kept_neg"] / max(t["n_kept"], 1) for t in np_traces if t["n_kept"] > 0), 1) if np_traces else 0.0,
            "avg_pct_kept_triples_ce_lt_m5": round(100 * statistics.mean(t["n_kept_lt_m5"] / max(t["n_kept"], 1) for t in np_traces if t["n_kept"] > 0), 1) if np_traces else 0.0,
        },
    }


def compute_token_cal(sampled_by_ds: dict[str, list[dict]]) -> dict:
    try:
        import tiktoken
    except ImportError:
        return {"error": "tiktoken not installed"}
    enc_o200k = tiktoken.get_encoding("o200k_base")
    enc_cl100k = tiktoken.get_encoding("cl100k_base")
    out = {}
    for ds, rows in sampled_by_ds.items():
        triples = []
        for r in rows[:100]:
            for h, rel, t in r["graph"][:30]:
                from bench.freebase_graph import readable_relation
                triples.append(f"{h} | {readable_relation(rel)} | {t}")
        triples = triples[:2000]
        ests = [_estimate_tokens(t) for t in triples]
        o200 = [len(enc_o200k.encode(t)) for t in triples]
        cl100 = [len(enc_cl100k.encode(t)) for t in triples]
        diffs = [e - a for e, a in zip(ests, o200)]
        out[ds] = {
            "n_triples": len(triples),
            "mean_estimate_1.3x": round(statistics.mean(ests), 2),
            "mean_o200k_bpe": round(statistics.mean(o200), 2),
            "mean_cl100k_bpe": round(statistics.mean(cl100), 2),
            "mean_ratio_est_over_o200k": round(statistics.mean(e / max(a, 1) for e, a in zip(ests, o200)), 3),
            "mean_bias_tokens": round(statistics.mean(diffs), 2),
            "mae_tokens": round(statistics.mean(abs(d) for d in diffs), 2),
            "pct_underestimated": round(100 * sum(1 for d in diffs if d < 0) / len(diffs), 1),
            "pct_overestimated": round(100 * sum(1 for d in diffs if d > 0) / len(diffs), 1),
        }
    return out


def main():
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    t_all = time.time()
    filtering = {}
    sampled_by_ds = {}
    for ds, n_s in (("webqsp", 1000), ("cwq", 1000), ("kgqagen", 1079)):
        t0 = time.time()
        st, rows = _stream_filter_and_sample(ds, n_s, seed=13)
        filtering[ds] = st
        sampled_by_ds[ds] = rows
        print(f"[Filter {ds}] {time.time()-t0:.1f}s -> {st}", flush=True)

    print("\n=== 2. Variance, API-Failure Bounds & Latency Audit ===", flush=True)
    var_int = compute_variance_and_integrity()
    print(json.dumps(var_int["stochasticity_same_150_cwq"], indent=2), flush=True)
    print(json.dumps(var_int["api_failure_bounds"], indent=2), flush=True)

    print("\n=== 3 & 4. 5-Stage Lost Breakdown & Pruning Diagnosis ===", flush=True)
    encoder = get_encoder()
    ce = _get_cross_encoder()
    stage_prune = {}
    for ds, fn in (("webqsp", "benchmark_modal_webqsp_20260814_025456.json"), ("cwq", "benchmark_modal_cwq_20260814_025730.json")):
        stage_prune[ds] = analyze_dataset_stages_and_pruning(ds, sampled_by_ds[ds], fn, encoder, ce)
        print(f"\n[{ds}] STAGE & PRUNING:\n" + json.dumps(stage_prune[ds], indent=2), flush=True)

    print("\n=== 5. Token Estimation Calibration ===", flush=True)
    tok_cal = compute_token_cal(sampled_by_ds)
    print(json.dumps(tok_cal, indent=2), flush=True)

    full = {
        "dataset_filtering": filtering,
        "variance_and_integrity": var_int,
        "stage_and_pruning": stage_prune,
        "token_calibration": tok_cal,
    }
    out_json = RESULTS / "revision_diagnostics.json"
    out_json.write_text(json.dumps(full, indent=2))
    print(f"\n[Done in {time.time()-t_all:.1f}s] Wrote {out_json}", flush=True)


if __name__ == "__main__":
    main()
