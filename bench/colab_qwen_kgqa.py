"""
Colab GPU (vLLM) experiment suite for IP&M Major Revision using Qwen/Qwen3.8-27B.

Runs five matched-backbone experiments against a local vLLM OpenAI-compatible server:
  1. exp1_cross_backbone      (W3: R2 Maj #1, R4 Maj #3, R5 Maj #8)
  2. exp2_retrieval_bounds    (W6: R2 Maj #3, R5 Maj #5)
  3. exp3_entity_linking      (W5b: R2 Maj #2)
  4. exp4_kgqagen_stress      (W7: R2 Maj #4)
  5. exp5_cot_comparator      (W9b: R5 Maj #4, #11)

All experiments run locally against http://127.0.0.1:8000/v1 (zero OpenAI cost)
and save full per-question JSONs + summary statistics to --outdir.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import os
import random
import re
import statistics
import sys
import threading
import time
from collections import Counter
from pathlib import Path

import numpy as np
from openai import OpenAI
from sentence_transformers import SentenceTransformer, CrossEncoder

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from bench import data, metric_defs, metrics as bench_metrics
from bench.freebase_graph import (
    build_graph, link_entities, typed_retrieve, all_edges, linearize, readable_relation,
)
from bench.llm import (
    DECOMPOSE_SYSTEM, ANSWER_SYSTEM_STRICT, ANSWER_SYSTEM_COMPLEMENTARY, IO_SYSTEM,
    _number_triples, parse_answer, resolve_citations, count_invalid_citations, parse_source,
)

# ---------------------------------------------------------------------------
# CoT prompt (R5 Maj #4: direct CoT decomposition + answering comparator)
# ---------------------------------------------------------------------------
ANSWER_SYSTEM_COT_STRICT = """You answer a question using ONLY the provided knowledge-graph triples.

Each triple is numbered and formatted as:  [n] head | relation | tail

Instructions:
1. First, break the question down step by step into single-hop sub-questions in your reasoning,
   identifying which triple(s) answer each intermediate step.
2. Use ONLY information in the triples. If they are insufficient, answer "unknown".
3. Do NOT invent entities not present in the triples.
4. End your reply with exactly two lines:
   ANSWER: entity1; entity2; ...
   CITED: n1, n2, ...
   ANSWER lists every correct entity separated by semicolons (or "unknown").
   CITED lists the numbers of the triples that support your answer (or "none")."""

# ---------------------------------------------------------------------------
# Thread-safe local vLLM client + encoders
# ---------------------------------------------------------------------------
_vllm_client: OpenAI | None = None
_vllm_model: str = "Qwen/Qwen3.8-27B"
_bi_encoder: SentenceTransformer | None = None
_ce_encoder: CrossEncoder | None = None
_bi_lock = threading.Lock()
_ce_lock = threading.Lock()

BASE_TOKEN_BUDGET = 600
BUDGET_PER_PLAN_NODE = 0.6
MAX_TOKEN_BUDGET = 2400
N_CANDIDATES = 600


def init_models(base_url: str, model: str, device: str = "cuda"):
    global _vllm_client, _vllm_model, _bi_encoder, _ce_encoder
    _vllm_model = model
    _vllm_client = OpenAI(base_url=base_url, api_key="EMPTY", timeout=180.0, max_retries=3)
    # Keep encoders on CPU if GPU is mostly filled by vLLM (27B BF16 on 80GB), or cuda if requested
    _bi_encoder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device=device)
    _ce_encoder = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2", device=device)


def _est_tokens(text: str) -> int:
    return int(len(text.split()) * 1.3)


def _adaptive_budget(plan_size: int) -> int:
    k = max(1, int(plan_size))
    return int(min(MAX_TOKEN_BUDGET, BASE_TOKEN_BUDGET * (1.0 + BUDGET_PER_PLAN_NODE * (k - 1))))


def _cosine_topk(q_emb: np.ndarray, cand_emb: np.ndarray, k: int) -> list[int]:
    if len(cand_emb) == 0:
        return []
    sims = cand_emb @ q_emb / (np.linalg.norm(cand_emb, axis=1) * np.linalg.norm(q_emb) + 1e-9)
    return np.argsort(-sims)[:k].tolist()


def _prune(triples: list[str], query: str, plan_size: int = 1, budget_override: int | None = None) -> tuple[list[str], dict]:
    if not triples:
        return [], {"full_tokens": 0, "pruned_tokens": 0, "budget": 0, "n_kept": 0}
    budget = int(budget_override) if budget_override else _adaptive_budget(plan_size)
    full_tok = sum(_est_tokens(t) for t in triples)
    with _ce_lock:
        scores = _ce_encoder.predict([(query, t) for t in triples]).tolist()
    ranked = sorted(zip(scores, triples), key=lambda x: x[0], reverse=True)
    kept, used = [], 0
    for sc, t in ranked:
        c = _est_tokens(t)
        if used + c <= budget:
            kept.append(t)
            used += c
    return kept, {"full_tokens": full_tok, "pruned_tokens": used, "budget": budget, "n_kept": len(kept)}


def _llm_chat(system: str, user: str, max_tokens: int = 256) -> dict:
    t0 = time.time()
    try:
        resp = _vllm_client.chat.completions.create(
            model=_vllm_model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            temperature=0.0,
            max_tokens=max_tokens,
            extra_body={"chat_template_kwargs": {"enable_thinking": False}},
        )
        elapsed = round(time.time() - t0, 3)
        text = (resp.choices[0].message.content or "").strip()
        # Strip any accidental <think>...</think> blocks if model emits them
        text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
        usage = resp.usage
        return {
            "text": text,
            "input_tokens": getattr(usage, "prompt_tokens", 0) or 0,
            "output_tokens": getattr(usage, "completion_tokens", 0) or 0,
            "latency_s": elapsed,
            "error": 0,
        }
    except Exception as e:
        return {
            "text": "",
            "input_tokens": 0,
            "output_tokens": 0,
            "latency_s": round(time.time() - t0, 3),
            "error": 1,
            "error_msg": str(e),
        }


def _decompose_qwen(question: str) -> tuple[list[str], dict]:
    r = _llm_chat(DECOMPOSE_SYSTEM, f"Question: {question}", max_tokens=192)
    raw = r["text"]
    if not raw:
        return [question], r
    if raw.startswith("```"):
        raw = raw.split("```")[1]
        raw = raw[4:] if raw.startswith("json") else raw
    try:
        m = re.search(r"\{.*\}", raw, flags=re.DOTALL)
        obj = json.loads(m.group(0) if m else raw)
        subs = [s.strip() for s in obj.get("sub_questions", []) if s and s.strip()]
        return (subs or [question]), r
    except Exception:
        return [question], r


def _gold_in_strs(gold: list[str], strs: list[str]) -> bool:
    G = [metric_defs.norm_squad(g) for g in gold if metric_defs.norm_squad(g)]
    if not G or not strs:
        return False
    blob = metric_defs.norm_squad(" ".join(strs))
    return any(g in blob for g in G)


def _predict_anchors_open(graph, question: str, encoder, top_k: int = 3) -> list[str]:
    """
    Open surface-matching + embedding entity linker without benchmark q_entity.
    1) Exact/substring match of node labels (>=3 chars) appearing in normalized question.
    2) If none found, fallback to bi-encoder top-k over unique node labels.
    """
    q_norm = " " + metric_defs.norm_squad(question) + " "
    nodes = list(graph.graph.nodes)
    # 1. Exact/substring match (prefer longer entity mentions first)
    matched = []
    for n in nodes:
        nn = metric_defs.norm_squad(str(n))
        if len(nn) >= 3 and f" {nn} " in q_norm:
            matched.append((len(nn), n))
    if matched:
        matched.sort(key=lambda x: x[0], reverse=True)
        return [n for _, n in matched[:top_k]]
    # 2. Bi-encoder fallback over node labels (capped for speed)
    if not nodes:
        return []
    # AUDIT FIX: previously `nodes[:1500]` silently restricted the linker to the
    # first 1,500 nodes in insertion order, which biases toward the seed region
    # of the supplied subgraph and understates linking failures. Use all nodes
    # (bounded only to keep encoding cost sane on very large subgraphs).
    sample_nodes = nodes[:20000]
    with _bi_lock:
        n_emb = np.asarray(encoder.encode([str(x) for x in sample_nodes], batch_size=256, show_progress_bar=False), dtype=np.float32)
        q_emb = np.asarray(encoder.encode([question], show_progress_bar=False)[0], dtype=np.float32)
    top = _cosine_topk(q_emb, n_emb, min(top_k, len(sample_nodes)))
    return [sample_nodes[i] for i in top]


def _retrieve_and_prune(
    graph,
    anchors: list[str],
    question: str,
    sub_qs: list[str],
    mode: str = "relation_guided",
    hops: int = 2,
    max_rel: int = 12,
    max_triples: int = 800,
    budget_tokens: int | None = None,
) -> tuple[list[str], dict]:
    all_e = all_edges(graph)
    all_s = linearize(graph, all_e)
    if not all_s:
        return [], {"n_retrieved": 0, "n_candidates": 0, "n_context": 0, "context_tokens": 0}

    with _bi_lock:
        q_emb = np.asarray(_bi_encoder.encode([question], show_progress_bar=False)[0], dtype=np.float32)

    if mode == "dense":
        with _bi_lock:
            e_emb = np.asarray(_bi_encoder.encode(all_s, batch_size=256, show_progress_bar=False), dtype=np.float32)
        top = _cosine_topk(q_emb, e_emb, N_CANDIDATES)
        cand = [all_s[i] for i in top]
        n_ret = len(all_s)
        plan_size = 1
    else:
        seen = set()
        edges = []
        for sq in sub_qs:
            with _bi_lock:
                tris = typed_retrieve(
                    graph, anchors, sq, _bi_encoder,
                    hops=hops, max_rel_per_node=max_rel, max_triples=max_triples,
                )
            for t in tris:
                if t not in seen:
                    seen.add(t)
                    edges.append(t)
        cand = linearize(graph, edges)
        n_ret = len(cand)
        plan_size = len(sub_qs)
        if len(cand) > N_CANDIDATES:
            with _bi_lock:
                c_emb = np.asarray(_bi_encoder.encode(cand, batch_size=256, show_progress_bar=False), dtype=np.float32)
            top = _cosine_topk(q_emb, c_emb, N_CANDIDATES)
            cand = [cand[i] for i in top]

    ctx, pstats = _prune(cand, question, plan_size=plan_size, budget_override=budget_tokens)
    return ctx, {
        "n_retrieved": n_ret,
        "n_candidates": len(cand),
        "n_context": len(ctx),
        "context_tokens": pstats["pruned_tokens"],
        "retrieved_gold_list_sample": cand,  # caller can inspect gold recall then pop
    }


def _answer_cfg(
    question: str,
    gold: list[str],
    context: list[str],
    policy: str = "strict",
    decomp_meta: dict | None = None,
    use_cot: bool = False,
    ds_metric: str = "containment_answer",
) -> dict:
    if policy == "io":
        r = _llm_chat(
            IO_SYSTEM + "\nBe concise: output ONLY the final ANSWER line with no extra commentary.",
            f"Question: {question}",
            max_tokens=96,
        )
        pred = parse_answer(r["text"])
        hit = int(getattr(metric_defs, ds_metric)(pred, gold))
        io_format_ok = bool(re.search(r"ANSWER:", r["text"] or "", flags=re.IGNORECASE))
        return {
            "hit": hit,
            "format_ok": io_format_ok,
            "hit_fmt": hit if io_format_ok else 0,
            "pred": pred,
            "answer_text": r["text"],
            "input_tokens": r["input_tokens"],
            "output_tokens": r["output_tokens"],
            "llm_calls": 1,
            "latency_s": r["latency_s"],
            "n_cited": 0,
            "faithfulness": None,
            "groundedness": 0.0,
            "source": "parametric",
            "api_errors": r["error"],
        }

    if use_cot:
        sys_p = ANSWER_SYSTEM_COT_STRICT + "\nKeep step-by-step reasoning concise (2-4 short lines) before ANSWER and CITED."
        # AUDIT FIX: 256 tokens truncated 25-37% of Qwen CoT outputs before the
        # final ANSWER line (results/qwen_exp1_5_*.json), which both handicapped
        # the comparator (lost answers) and inflated it (parse_answer falls back
        # to the whole text, so containment can match gold inside the reasoning).
        max_tok = 1024
    elif policy == "complementary":
        sys_p = ANSWER_SYSTEM_COMPLEMENTARY + "\n5. Be concise: output ONLY the final ANSWER, CITED, and SOURCE lines with no extra commentary."
        max_tok = 96
    else:
        sys_p = ANSWER_SYSTEM_STRICT + "\n5. Be concise: output ONLY the final ANSWER and CITED lines with no extra commentary."
        max_tok = 96

    kg = _number_triples(context) if context else "(no triples retrieved)"
    user_p = f"KNOWLEDGE GRAPH TRIPLES:\n{kg}\n\nQUESTION:\n{question}"
    r = _llm_chat(sys_p, user_p, max_tokens=max_tok)
    out = r["text"]
    format_retry = False
    hit_first_pass = None
    # OPT-IN (env KGQA_FORMAT_RETRY=1; off for every earlier stage so protocols stay comparable): on multi-hop MetaQA the
    # reader often writes step-by-step reasoning and is cut off before "ANSWER:".  Retry once with a format-forcing
    # instruction; both calls are charged to tokens / latency / llm_calls and the record carries format_retry=True.
    if (policy in ("strict", "complementary") and not use_cot and os.environ.get("KGQA_FORMAT_RETRY") == "1" and context
            and not re.search(r"ANSWER:", out or "", flags=re.IGNORECASE)):
        # what the unrepaired first pass would have scored (containment fallback on the raw text), so the no-retry number is recoverable
        hit_first_pass = int(getattr(metric_defs, ds_metric)(parse_answer(out), gold))
        fmt_lines = "ANSWER: <all answers separated by ';'>\nCITED: <triple numbers>" + ("\nSOURCE: graph | parametric | mixed" if policy == "complementary" else "")
        r2 = _llm_chat(
            sys_p + "\n6. Never explain or list steps. Your reply must begin with 'ANSWER:' (all matching answers separated by ';').",
            user_p + "\n\nReply now in exactly this format, with no explanation:\n" + fmt_lines,
            max_tokens=max_tok + 32,
        )
        format_retry = True   # the retry call is always charged, whether or not it repaired the format
        r = {**(r2 if re.search(r"ANSWER:", r2["text"] or "", flags=re.IGNORECASE) else r),
             "input_tokens": r["input_tokens"] + r2["input_tokens"], "output_tokens": r["output_tokens"] + r2["output_tokens"],
             "latency_s": round(r["latency_s"] + r2["latency_s"], 3), "error": r["error"] + r2["error"]}
        out = r["text"]
    pred = parse_answer(out)
    cited = resolve_citations(out, context)
    n_inv = count_invalid_citations(out, context)
    src = parse_source(out)
    hit = int(getattr(metric_defs, ds_metric)(pred, gold))
    # AUDIT FIX: parse_answer() falls back to the full text when there is no
    # "ANSWER:" line, so verbose / truncated outputs can score a containment hit
    # by merely mentioning the gold string. Track format compliance and a
    # format-strict hit so every table can be reported under both conventions.
    format_ok = bool(re.search(r"ANSWER:", out or "", flags=re.IGNORECASE))

    in_tok = r["input_tokens"] + (decomp_meta["input_tokens"] if decomp_meta else 0)
    out_tok = r["output_tokens"] + (decomp_meta["output_tokens"] if decomp_meta else 0)
    calls = 1 + (1 if format_retry else 0) + (1 if decomp_meta else 0)
    lat = round(r["latency_s"] + (decomp_meta["latency_s"] if decomp_meta else 0.0), 3)
    errs = r["error"] + (decomp_meta["error"] if decomp_meta else 0)

    return {
        "hit": hit,
        "format_ok": format_ok,
        "hit_fmt": hit if format_ok else 0,
        "pred": pred,
        "answer_text": out,
        "input_tokens": in_tok,
        "output_tokens": out_tok,
        "llm_calls": calls,
        "latency_s": lat,
        "n_cited": len(cited),
        "faithfulness": bench_metrics.citation_faithfulness(cited, context, n_inv),
        "groundedness": bench_metrics.answer_groundedness(pred, context),
        "source": src,
        "api_errors": errs,
        "format_retry": format_retry,
        "hit_first_pass": hit if hit_first_pass is None else hit_first_pass,
    }


def _derive_cascade(strict: dict, comp: dict) -> dict:
    """Strict-first cascade: keep the graph-grounded answer if strict answered; otherwise fall back to the
    complementary answer and tag it. Derived from the two arms' stored records (greedy decoding => the
    complementary call would be identical), but cost is accounted as if the fallback were lazy:
    complementary generation is charged only when strict abstained."""
    answered = bool(strict.get("pred"))
    src = strict if answered else comp
    out = dict(src)
    out["cascade_source"] = "graph_strict" if answered else "fallback_complementary"
    if not answered:
        out["llm_calls"] = strict.get("llm_calls", 0) + max(comp.get("llm_calls", 1) - 1, 1)
        out["input_tokens"] = strict.get("input_tokens", 0) + comp.get("input_tokens", 0)
        out["latency_s"] = round(strict.get("latency_s", 0) + comp.get("latency_s", 0), 3)
    return out


def _summarize_records(records: list[dict], cfg_names: list[str]) -> dict:
    out = {}
    for cfg in cfg_names:
        recs = [q["results"][cfg] for q in records if cfg in q["results"]]
        n = len(recs)
        if not n:
            continue
        k = sum(r["hit"] for r in recs)
        lo, hi = bench_metrics.wilson_ci(k, n)
        ans = [r for r in recs if r["pred"]]
        cov = round(100 * len(ans) / n, 1)
        sel = round(100 * sum(r["hit"] for r in ans) / max(len(ans), 1), 1)
        faith = [r["faithfulness"] for r in recs if r.get("faithfulness") is not None]
        grnd = [r["groundedness"] for r in recs if r.get("groundedness") is not None]
        srcs = Counter(r.get("source") for r in recs)
        src_acc = {}
        for s_name, cnt in srcs.items():
            sub = [r for r in recs if r.get("source") == s_name]
            src_acc[str(s_name)] = {
                "n": cnt,
                "share_pct": round(100 * cnt / n, 1),
                "acc_pct": round(100 * sum(r["hit"] for r in sub) / max(cnt, 1), 1),
            }
        lats = sorted(r["latency_s"] for r in recs)
        out[cfg] = {
            "n": n,
            "acc": round(100 * k / n, 1),
            "ci95": [round(100 * lo, 1), round(100 * hi, 1)],
            # Format-strict accuracy: non-compliant outputs (no "ANSWER:" line) count as misses.
            "acc_format_strict": round(100 * sum(r.get("hit_fmt", r["hit"]) for r in recs) / n, 1),
            "format_noncompliance_pct": round(100 * sum(1 for r in recs if r.get("format_ok") is False) / n, 1),
            "coverage": cov,
            "selective_acc": sel,
            "faithfulness": round(100 * sum(faith) / len(faith), 1) if faith else None,
            "groundedness": round(100 * sum(grnd) / len(grnd), 1) if grnd else None,
            "citation_rate": round(100 * sum(1 for r in recs if r.get("n_cited", 0) > 0) / n, 1),
            "avg_input_tokens": round(statistics.mean(r["input_tokens"] for r in recs), 1),
            "avg_context_tokens": round(statistics.mean(r.get("context_tokens", 0) for r in recs), 1),
            "avg_retrieved": round(statistics.mean(r.get("n_retrieved", 0) for r in recs), 1),
            "gold_recall_retrieved": round(100 * sum(1 for r in recs if r.get("gold_in_retrieved")) / n, 1)
            if any("gold_in_retrieved" in r for r in recs) else None,
            "gold_recall_context": round(100 * sum(1 for r in recs if r.get("gold_in_context")) / n, 1)
            if any("gold_in_context" in r for r in recs) else None,
            "p50_latency_s": round(lats[int(0.50 * (n - 1))], 2),
            "p95_latency_s": round(lats[int(0.95 * (n - 1))], 2),
            "api_errors": sum(r.get("api_errors", 0) for r in recs),
            "sources": src_acc,
        }
    return out


# ---------------------------------------------------------------------------
# Experiment 1 + 5: Cross-Backbone Replication + CoT Comparator (WebQSP & CWQ)
# ---------------------------------------------------------------------------
def run_exp1_and_5(outdir: Path, n: int = 200, workers: int = 12):
    print(f"\n=== EXP 1 + 5: Cross-Backbone Replication & CoT Comparator (n={n}) ===")
    all_out = {}
    cfgs = [
        "IO (no-KG)",
        "Dense RAG (matched budget)",
        "No decomposition",
        "HDQA-strict",
        "HDQA-complementary",
        "HDQA-cascade (strict, then complementary if abstained)",
        "CoT + Dense RAG",
        "CoT + Relation-Guided",
    ]
    for ds in ("webqsp", "cwq"):
        t0 = time.time()
        rows = data.sample(ds, n, seed=13)

        def eval_one(row):
            q = row["question"]
            gold = row["answer"]
            g = build_graph(row["graph"])
            anchors = link_entities(g, row.get("q_entity", []))
            sub_qs, d_meta = _decompose_qwen(q)

            ctx_dense, st_dense = _retrieve_and_prune(g, anchors, q, [q], mode="dense")
            ctx_nodec, st_nodec = _retrieve_and_prune(g, anchors, q, [q], mode="relation_guided")
            ctx_full, st_full = _retrieve_and_prune(g, anchors, q, sub_qs, mode="relation_guided")

            res = {}
            res["IO (no-KG)"] = _answer_cfg(q, gold, [], policy="io")
            res["Dense RAG (matched budget)"] = {
                **_answer_cfg(q, gold, ctx_dense, policy="strict"),
                "context_tokens": st_dense["context_tokens"],
                "n_retrieved": st_dense["n_retrieved"],
                "gold_in_context": _gold_in_strs(gold, ctx_dense),
            }
            res["No decomposition"] = {
                **_answer_cfg(q, gold, ctx_nodec, policy="strict"),
                "context_tokens": st_nodec["context_tokens"],
                "n_retrieved": st_nodec["n_retrieved"],
                "gold_in_context": _gold_in_strs(gold, ctx_nodec),
            }
            res["HDQA-strict"] = {
                **_answer_cfg(q, gold, ctx_full, policy="strict", decomp_meta=d_meta),
                "context_tokens": st_full["context_tokens"],
                "n_retrieved": st_full["n_retrieved"],
                "plan_size": len(sub_qs),
                "gold_in_retrieved": _gold_in_strs(gold, st_full["retrieved_gold_list_sample"]),
                "gold_in_context": _gold_in_strs(gold, ctx_full),
            }
            res["HDQA-complementary"] = {
                **_answer_cfg(q, gold, ctx_full, policy="complementary", decomp_meta=d_meta),
                "context_tokens": st_full["context_tokens"],
                "n_retrieved": st_full["n_retrieved"],
                "plan_size": len(sub_qs),
                "gold_in_context": _gold_in_strs(gold, ctx_full),
            }
            res["HDQA-cascade (strict, then complementary if abstained)"] = _derive_cascade(res["HDQA-strict"], res["HDQA-complementary"])
            res["CoT + Dense RAG"] = {
                **_answer_cfg(q, gold, ctx_dense, policy="strict", use_cot=True),
                "context_tokens": st_dense["context_tokens"],
                "n_retrieved": st_dense["n_retrieved"],
            }
            res["CoT + Relation-Guided"] = {
                **_answer_cfg(q, gold, ctx_nodec, policy="strict", use_cot=True),
                "context_tokens": st_nodec["context_tokens"],
                "n_retrieved": st_nodec["n_retrieved"],
            }
            return {"id": row["id"], "question": q, "gold": gold, "sub_questions": sub_qs, "results": res}

        records = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
            for i, rec in enumerate(ex.map(eval_one, rows), 1):
                records.append(rec)
                if i % 50 == 0 or i == len(rows):
                    print(f"  [exp1+5 {ds}] {i}/{len(rows)} ({time.time()-t0:.1f}s)")

        # Knowledge Lost/Gained/Net + McNemar
        io_hits = [r["results"]["IO (no-KG)"]["hit"] for r in records]
        st_hits = [r["results"]["HDQA-strict"]["hit"] for r in records]
        cp_hits = [r["results"]["HDQA-complementary"]["hit"] for r in records]
        dn_hits = [r["results"]["Dense RAG (matched budget)"]["hit"] for r in records]
        nd_hits = [r["results"]["No decomposition"]["hit"] for r in records]
        cot_rg_hits = [r["results"]["CoT + Relation-Guided"]["hit"] for r in records]
        cot_dn_hits = [r["results"]["CoT + Dense RAG"]["hit"] for r in records]

        def lg(base_h, arm_h):
            bc = sum(base_h)
            lost = sum(1 for b, a in zip(base_h, arm_h) if b == 1 and a == 0)
            gained = sum(1 for b, a in zip(base_h, arm_h) if b == 0 and a == 1)
            return {"backbone_correct": bc, "lost": lost, "gained": gained, "net": gained - lost}

        summary = _summarize_records(records, cfgs)
        paired = {
            "strict_vs_dense": bench_metrics.mcnemar(st_hits, dn_hits),
            "strict_vs_nodecomp": bench_metrics.mcnemar(st_hits, nd_hits),
            "comp_vs_strict": bench_metrics.mcnemar(cp_hits, st_hits),
            "comp_vs_io": bench_metrics.mcnemar(cp_hits, io_hits),
            "strict_vs_cot_rg": bench_metrics.mcnemar(st_hits, cot_rg_hits),
            "strict_vs_cot_dense": bench_metrics.mcnemar(st_hits, cot_dn_hits),
        }
        knowledge = {
            "strict": lg(io_hits, st_hits),
            "complementary": lg(io_hits, cp_hits),
        }
        all_out[ds] = {
            "model": _vllm_model,
            "n": len(records),
            "elapsed_s": round(time.time() - t0, 1),
            "summary": summary,
            "paired_mcnemar": paired,
            "knowledge_interaction": knowledge,
            "per_question": records,
        }
        print(f"  [{ds}] SUMMARY:")
        for c in cfgs:
            s = summary[c]
            print(f"    {c:28s} acc={s['acc']:5.1f}  cov={s['coverage']:5.1f}%  sel={s['selective_acc']:5.1f}%  tok={s['avg_input_tokens']:.0f}")
        print(f"  [{ds}] knowledge={knowledge}")

    out_path = outdir / "qwen_exp1_5_cross_backbone_cot.json"
    out_path.write_text(json.dumps(all_out, indent=2))
    print(f"[Saved] {out_path}")
    return all_out


# ---------------------------------------------------------------------------
# Experiment 2: Downstream Validation of Retrieval Bounds (hops, max_rel)
# ---------------------------------------------------------------------------
def run_exp2_bounds(outdir: Path, exp1_data: dict, n: int = 150, workers: int = 12):
    print(f"\n=== EXP 2: Downstream Retrieval-Bound Validation (n={n}) ===")
    settings = [
        ("shipped_h2_r12", 2, 12),
        ("rel_h2_r20",     2, 20),
        ("hop_h3_r12",     3, 12),
        ("hop_h4_r12",     4, 12),
    ]
    all_out = {}
    for ds in ("webqsp", "cwq"):
        t0 = time.time()
        rows = data.sample(ds, n, seed=13)
        subq_by_id = {r["id"]: r["sub_questions"] for r in exp1_data[ds]["per_question"]}

        def eval_one(row):
            q = row["question"]
            gold = row["answer"]
            g = build_graph(row["graph"])
            anchors = link_entities(g, row.get("q_entity", []))
            sub_qs = subq_by_id.get(row["id"], [q])
            res = {}
            for label, h, mr in settings:
                ctx, st = _retrieve_and_prune(g, anchors, q, sub_qs, mode="relation_guided", hops=h, max_rel=mr)
                r_st = _answer_cfg(q, gold, ctx, policy="strict")
                r_cp = _answer_cfg(q, gold, ctx, policy="complementary")
                g_ret = _gold_in_strs(gold, st["retrieved_gold_list_sample"])
                g_ctx = _gold_in_strs(gold, ctx)
                res[f"{label}_strict"] = {
                    **r_st,
                    "n_retrieved": st["n_retrieved"],
                    "context_tokens": st["context_tokens"],
                    "gold_in_retrieved": g_ret,
                    "gold_in_context": g_ctx,
                }
                res[f"{label}_comp"] = {
                    **r_cp,
                    "n_retrieved": st["n_retrieved"],
                    "context_tokens": st["context_tokens"],
                    "gold_in_retrieved": g_ret,
                    "gold_in_context": g_ctx,
                }
            return {"id": row["id"], "question": q, "gold": gold, "results": res}

        records = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
            for i, rec in enumerate(ex.map(eval_one, rows), 1):
                records.append(rec)
                if i % 50 == 0 or i == len(rows):
                    print(f"  [exp2 {ds}] {i}/{len(rows)} ({time.time()-t0:.1f}s)")

        cfg_names = [f"{lbl}_{p}" for lbl, _, _ in settings for p in ("strict", "comp")]
        summary = _summarize_records(records, cfg_names)
        all_out[ds] = {"model": _vllm_model, "n": len(records), "summary": summary, "per_question": records}
        print(f"  [{ds}] BOUNDS SUMMARY:")
        for c in cfg_names:
            s = summary[c]
            print(f"    {c:24s} acc={s['acc']:5.1f}  ret_rec={s['gold_recall_retrieved']:5.1f}%  ctx_rec={s['gold_recall_context']:5.1f}%  avg_ret={s['avg_retrieved']:6.1f}  tok={s['avg_input_tokens']:.0f}  p95={s['p95_latency_s']:.2f}s")

    out_path = outdir / "qwen_exp2_retrieval_bounds.json"
    out_path.write_text(json.dumps(all_out, indent=2))
    print(f"[Saved] {out_path}")
    return all_out


# ---------------------------------------------------------------------------
# Experiment 3: Controlled Entity-Linking Noise Stress Test
# ---------------------------------------------------------------------------
def run_exp3_entity_linking(outdir: Path, exp1_data: dict, n: int = 150, workers: int = 12):
    print(f"\n=== EXP 3: Entity-Linking Noise Stress Test (n={n}) ===")
    all_out = {}
    for ds in ("webqsp", "cwq"):
        t0 = time.time()
        rows = data.sample(ds, n, seed=13)
        subq_by_id = {r["id"]: r["sub_questions"] for r in exp1_data[ds]["per_question"]}

        def eval_one(idx_row):
            idx, row = idx_row
            q = row["question"]
            gold = row["answer"]
            g = build_graph(row["graph"])
            gold_anchors = link_entities(g, row.get("q_entity", []))
            sub_qs = subq_by_id.get(row["id"], [q])
            rng = random.Random(5000 + idx)

            # Controlled drop rates: 20% and 40% question-level anchor failure
            # (on single-anchor questions, drops anchor w.p. p; on multi-anchor, drops each w.p. p)
            a_drop20 = [a for a in gold_anchors if rng.random() >= 0.20]
            rng2 = random.Random(6000 + idx)
            a_drop40 = [a for a in gold_anchors if rng2.random() >= 0.40]
            # Open predicted anchors (no benchmark q_entity used)
            a_open = _predict_anchors_open(g, q, _bi_encoder, top_k=3)
            open_anchor_hit = int(bool(set(a_open) & set(gold_anchors)))

            regimes = [
                ("gold_anchors", gold_anchors),
                ("drop20_anchors", a_drop20),
                ("drop40_anchors", a_drop40),
                ("predicted_open_anchors", a_open),
            ]
            res = {}
            for label, anch in regimes:
                ctx, st = _retrieve_and_prune(g, anch, q, sub_qs, mode="relation_guided")
                r_st = _answer_cfg(q, gold, ctx, policy="strict")
                r_cp = _answer_cfg(q, gold, ctx, policy="complementary")
                # AUDIT FIX: retrieval-stage instrumentation was missing here, so the
                # summary reported avg_retrieved=0 and gold_recall_retrieved=None.
                g_ret = _gold_in_strs(gold, st["retrieved_gold_list_sample"])
                res[f"{label}_strict"] = {
                    **r_st,
                    "n_anchors": len(anch),
                    "n_retrieved": st["n_retrieved"],
                    "context_tokens": st["context_tokens"],
                    "gold_in_retrieved": g_ret,
                    "gold_in_context": _gold_in_strs(gold, ctx),
                }
                res[f"{label}_comp"] = {
                    **r_cp,
                    "n_anchors": len(anch),
                    "n_retrieved": st["n_retrieved"],
                    "context_tokens": st["context_tokens"],
                    "gold_in_retrieved": g_ret,
                    "gold_in_context": _gold_in_strs(gold, ctx),
                }
            return {"id": row["id"], "question": q, "gold": gold, "open_anchor_recall": open_anchor_hit, "results": res}

        records = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
            for i, rec in enumerate(ex.map(eval_one, enumerate(rows)), 1):
                records.append(rec)
                if i % 50 == 0 or i == len(rows):
                    print(f"  [exp3 {ds}] {i}/{len(rows)} ({time.time()-t0:.1f}s)")

        cfg_names = [f"{l}_{p}" for l in ("gold_anchors", "drop20_anchors", "drop40_anchors", "predicted_open_anchors") for p in ("strict", "comp")]
        summary = _summarize_records(records, cfg_names)
        open_rec = round(100 * sum(r["open_anchor_recall"] for r in records) / len(records), 1)
        all_out[ds] = {"model": _vllm_model, "n": len(records), "open_linker_anchor_recall_pct": open_rec, "summary": summary, "per_question": records}
        print(f"  [{ds}] ENTITY LINKING SUMMARY (open linker anchor recall={open_rec}%):")
        for c in cfg_names:
            s = summary[c]
            print(f"    {c:30s} acc={s['acc']:5.1f}  cov={s['coverage']:5.1f}%  ctx_rec={s['gold_recall_context']:5.1f}%")

    out_path = outdir / "qwen_exp3_entity_linking.json"
    out_path.write_text(json.dumps(all_out, indent=2))
    print(f"[Saved] {out_path}")
    return all_out


# ---------------------------------------------------------------------------
# Experiment 4: KGQAGen-Retrieval Stress Test (Incomplete Proof + Hard Distractors)
# ---------------------------------------------------------------------------
# AUDIT FIX (anchor leakage control). In the KGQAGen adaptation (bench/data.py),
# `q_entity` = subjects of the GOLD PROOF triples, i.e. anchors are derived from the
# answer evidence (including bridge entities) and only the relation-guided arms use
# them; dense retrieval gets none. "oracle" reproduces the shipped setting;
# "predicted" links anchors from the question text only (same open linker as Exp 3),
# which is the fair end-to-end condition.
def run_exp4_kgqagen_stress(outdir: Path, n: int = 200, workers: int = 12, anchor_mode: str = "oracle"):
    assert anchor_mode in ("oracle", "predicted")
    print(f"\n=== EXP 4: KGQAGen-10k Stress Test (n={n}, anchors={anchor_mode}) ===")
    t0 = time.time()
    # Load raw KGQAGen proofs
    raw_sp = data.load_split("kgqagen")
    rng_s = random.Random(13)
    idxs = list(range(len(raw_sp)))
    rng_s.shuffle(idxs)
    sel_rows = [raw_sp[i] for i in idxs[:n]]

    # Build global triple corpus from all test proofs and pre-embed for hard distractors
    corpus = []
    corpus_strs = []
    corpus_qidx = []
    for qi, r in enumerate(raw_sp):
        for t in r["graph"]:
            corpus.append(list(t))
            corpus_strs.append(f"{t[0]} | {readable_relation(t[1])} | {t[2]}")
            corpus_qidx.append(qi)
    print(f"  Embedding KGQAGen distractor corpus ({len(corpus)} triples)...")
    with _bi_lock:
        corpus_emb = np.asarray(_bi_encoder.encode(corpus_strs, batch_size=256, show_progress_bar=False), dtype=np.float32)
    corpus_norms = np.linalg.norm(corpus_emb, axis=1) + 1e-9

    def eval_one(item):
        idx, row = item
        q = row["question"]
        gold = row["answer"]
        proof = [list(t) for t in row["graph"]]
        proof_set = {tuple(t) for t in proof}
        anchors = row["q_entity"]

        sub_qs, d_meta = _decompose_qwen(q)

        # Deterministic random 4k distractors
        rng = random.Random(7000 + idx)
        rand_pool = rng.sample(corpus, min(4000, len(corpus)))
        rand_dist = [t for t in rand_pool if tuple(t) not in proof_set]

        # Hard distractors: top-2000 question-similar triples (excluding gold proof) + 2000 random
        with _bi_lock:
            q_emb = np.asarray(_bi_encoder.encode([q], show_progress_bar=False)[0], dtype=np.float32)
        sims = (corpus_emb @ q_emb) / (corpus_norms * (np.linalg.norm(q_emb) + 1e-9))
        top_hard_idx = np.argsort(-sims)[:2200]
        hard_dist = []
        seen_h = set(proof_set)
        for ci in top_hard_idx:
            t = tuple(corpus[ci])
            if t not in seen_h:
                seen_h.add(t)
                hard_dist.append(list(t))
                if len(hard_dist) >= 2000:
                    break
        for t in rand_dist:
            tt = tuple(t)
            if tt not in seen_h:
                seen_h.add(tt)
                hard_dist.append(t)
                if len(hard_dist) >= 4000:
                    break

        # Partial proofs: keep ceil(0.75 * len) and ceil(0.50 * len) triples (dropping at least 1 when len >= 2)
        rng_p = random.Random(8000 + idx)
        perm = list(proof)
        rng_p.shuffle(perm)
        k75 = max(1, min(len(perm) - 1, math.ceil(0.75 * len(perm)))) if len(perm) >= 2 else len(perm)
        k50 = max(1, len(perm) // 2)
        proof75 = perm[:k75]
        proof50 = perm[:k50]

        regimes = [
            ("complete_random", proof + rand_dist),
            ("proof75_random",  proof75 + rand_dist),
            ("proof50_random",  proof50 + rand_dist),
            ("complete_hard",   proof + hard_dist),
        ]

        res = {}
        res["IO (no-KG)"] = _answer_cfg(q, gold, [], policy="io", ds_metric="em_set_strict")
        for rname, graph_triples in regimes:
            g = build_graph(graph_triples)
            anc = link_entities(g, anchors) if anchor_mode == "oracle" else _predict_anchors_open(g, q, _bi_encoder, top_k=3)
            ctx_dn, st_dn = _retrieve_and_prune(g, anc, q, [q], mode="dense")
            ctx_rg, st_rg = _retrieve_and_prune(g, anc, q, sub_qs, mode="relation_guided")
            res[f"{rname}__dense"] = {
                **_answer_cfg(q, gold, ctx_dn, policy="strict", ds_metric="em_set_strict"),
                "context_tokens": st_dn["context_tokens"],
                "gold_in_context": _gold_in_strs(gold, ctx_dn),
            }
            res[f"{rname}__strict"] = {
                **_answer_cfg(q, gold, ctx_rg, policy="strict", decomp_meta=d_meta, ds_metric="em_set_strict"),
                "context_tokens": st_rg["context_tokens"],
                "gold_in_context": _gold_in_strs(gold, ctx_rg),
            }
            res[f"{rname}__comp"] = {
                **_answer_cfg(q, gold, ctx_rg, policy="complementary", decomp_meta=d_meta, ds_metric="em_set_strict"),
                "context_tokens": st_rg["context_tokens"],
                "gold_in_context": _gold_in_strs(gold, ctx_rg),
            }
        return {"id": row["id"], "question": q, "gold": gold, "n_proof": len(proof), "results": res}

    records = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        for i, rec in enumerate(ex.map(eval_one, enumerate(sel_rows)), 1):
            records.append(rec)
            if i % 20 == 0 or i == len(sel_rows):
                print(f"  [exp4 kgqagen] {i}/{len(sel_rows)} ({time.time()-t0:.1f}s)", flush=True)

    cfg_names = ["IO (no-KG)"] + [
        f"{r}__{a}" for r in ("complete_random", "proof75_random", "proof50_random", "complete_hard")
        for a in ("dense", "strict", "comp")
    ]
    summary = _summarize_records(records, cfg_names)
    out = {"model": _vllm_model, "n": len(records), "anchor_mode": anchor_mode, "elapsed_s": round(time.time() - t0, 1), "summary": summary, "per_question": records}
    print("  [kgqagen] STRESS TEST SUMMARY (Strict Set EM):")
    for c in cfg_names:
        s = summary[c]
        print(f"    {c:30s} EM={s['acc']:5.1f}  cov={s['coverage']:5.1f}%  sel={s['selective_acc']:5.1f}%  ctx_rec={s.get('gold_recall_context')}")

    out_path = outdir / ("qwen_exp4_kgqagen_stress.json" if anchor_mode == "oracle" else f"qwen_exp4_kgqagen_stress_{anchor_mode}_anchors.json")
    out_path.write_text(json.dumps(out, indent=2))
    print(f"[Saved] {out_path}")
    return out


# ---------------------------------------------------------------------------
# AUDIT ADDITION (Exp 6): MetaQA 2-hop / 3-hop (movie KB; controlled hop depth, non-Freebase, non-Wikidata)
# ---------------------------------------------------------------------------
def run_exp6_metaqa(outdir: Path, n: int = 100, workers: int = 12):
    print(f"\n=== EXP 6: MetaQA 2-hop / 3-hop (n={n} each) ===")
    cfgs = ["IO (no-KG)", "Dense RAG (matched budget)", "No decomposition", "HDQA-strict (hops=2)",
            "HDQA-strict (hops=hop)", "HDQA-complementary (hops=hop)",
            "HDQA-cascade (hops=hop)"]
    all_out = {}
    for hop in (2, 3):
        t0 = time.time()
        rows = data.sample_metaqa(hop, n, seed=13)
        print(f"  [metaqa{hop}] {len(rows)} questions, median graph size "
              f"{sorted(len(r['graph']) for r in rows)[len(rows)//2]} triples", flush=True)

        def eval_one(row):
            q, gold = row["question"], row["answer"]
            g = build_graph(row["graph"])
            anchors = link_entities(g, row.get("q_entity", []))
            sub_qs, d_meta = _decompose_qwen(q)
            ctx_dense, st_dense = _retrieve_and_prune(g, anchors, q, [q], mode="dense")
            ctx_nd, st_nd = _retrieve_and_prune(g, anchors, q, [q], mode="relation_guided", hops=hop)
            ctx_h2, st_h2 = _retrieve_and_prune(g, anchors, q, sub_qs, mode="relation_guided", hops=2)
            ctx_hk, st_hk = _retrieve_and_prune(g, anchors, q, sub_qs, mode="relation_guided", hops=hop)
            res = {"IO (no-KG)": _answer_cfg(q, gold, [], policy="io")}
            for name, ctx, st, pol in (
                ("Dense RAG (matched budget)", ctx_dense, st_dense, "strict"),
                ("No decomposition", ctx_nd, st_nd, "strict"),
                ("HDQA-strict (hops=2)", ctx_h2, st_h2, "strict"),
                ("HDQA-strict (hops=hop)", ctx_hk, st_hk, "strict"),
                ("HDQA-complementary (hops=hop)", ctx_hk, st_hk, "complementary"),
            ):
                res[name] = {**_answer_cfg(q, gold, ctx, policy=pol, decomp_meta=d_meta if "HDQA" in name else None),
                             "context_tokens": st["context_tokens"], "n_retrieved": st["n_retrieved"],
                             "gold_in_context": _gold_in_strs(gold, ctx), "plan_size": len(sub_qs)}
            res["HDQA-cascade (hops=hop)"] = _derive_cascade(res["HDQA-strict (hops=hop)"], res["HDQA-complementary (hops=hop)"])
            return {"id": row["id"], "question": q, "gold": gold, "sub_questions": sub_qs,
                    "graph_size": len(row["graph"]), "results": res}

        records = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
            for i, rec in enumerate(ex.map(eval_one, rows), 1):
                records.append(rec)
                if i % 25 == 0 or i == len(rows):
                    print(f"  [exp6 metaqa{hop}] {i}/{len(rows)} ({time.time()-t0:.1f}s)", flush=True)
        summary = _summarize_records(records, cfgs)
        hk = [r["results"]["HDQA-strict (hops=hop)"]["hit"] for r in records]
        paired = {f"strict_vs_{k}": bench_metrics.mcnemar(hk, [r["results"][k]["hit"] for r in records])
                  for k in ("IO (no-KG)", "Dense RAG (matched budget)", "No decomposition", "HDQA-strict (hops=2)")}
        all_out[f"metaqa{hop}"] = {"model": _vllm_model, "n": len(records), "summary": summary,
                                   "paired_mcnemar": paired, "per_question": records}
        for c in cfgs:
            print(f"    {c:34s} acc={summary[c]['acc']:5.1f} ctx_recall={summary[c].get('gold_recall_context')}", flush=True)
        (outdir / "qwen_exp6_metaqa.json").write_text(json.dumps(all_out, indent=2))
    print(f"[Saved] {outdir/'qwen_exp6_metaqa.json'}")
    return all_out


# ---------------------------------------------------------------------------
# AUDIT ADDITION (Exp 6b, amendment 15): non-oracle hop depth on a FRESH MetaQA sample.
# Exp 6's winning arms used hops = the dataset's hop label (oracle). Fix: hops = 3 if the decomposer's plan has >= 3 sub-questions
# else 2 (the system default). Dense and no-decomposition receive the SAME pruning budget as the HDQA arm (per question), so the
# comparison is budget-matched. Sample: seed 31, excluding the Exp 6 (seed 13) and exp8-DEV (seed 29) items.
# ---------------------------------------------------------------------------
def run_exp6b_metaqa_predhops(outdir: Path, n: int = 100, workers: int = 12, seed: int = 31):
    print(f"\n=== EXP 6b: MetaQA, predicted hop depth, budget-matched baselines (n={n} each, seed {seed}) ===")
    cfgs = ["Dense RAG (budget = HDQA)", "No decomposition (hops=pred, budget = HDQA)", "HDQA-strict (hops=pred)",
            "HDQA-complementary (hops=pred)", "HDQA-cascade (hops=pred)"]
    all_out = {}
    for hop in (2, 3):
        t0 = time.time()
        # ids are positions in each seed's shuffle, so exclude by question text (Exp 6 = seed 13, exp8 DEV = seed 29)
        excl = {r["question"] for r in data.sample_metaqa(hop, 100, seed=13)} | {r["question"] for r in data.sample_metaqa(hop, 100, seed=29)}
        rows = [r for r in data.sample_metaqa(hop, n + 80, seed=seed) if r["question"] not in excl][:n]
        print(f"  [metaqa{hop}] {len(rows)} fresh questions ({len(excl)} excluded questions)", flush=True)

        def eval_one(row):
            q, gold = row["question"], row["answer"]
            g = build_graph(row["graph"])
            anchors = link_entities(g, row.get("q_entity", []))
            sub_qs, d_meta = _decompose_qwen(q)
            hp = 3 if len(sub_qs) >= 3 else 2
            ctx_hk, st_hk = _retrieve_and_prune(g, anchors, q, sub_qs, mode="relation_guided", hops=hp)
            b = _adaptive_budget(len(sub_qs))
            ctx_dense, st_dense = _retrieve_and_prune(g, anchors, q, [q], mode="dense", budget_tokens=b)
            ctx_nd, st_nd = _retrieve_and_prune(g, anchors, q, [q], mode="relation_guided", hops=hp, budget_tokens=b)
            res = {}
            for name, ctx, st, pol in (
                ("Dense RAG (budget = HDQA)", ctx_dense, st_dense, "strict"),
                ("No decomposition (hops=pred, budget = HDQA)", ctx_nd, st_nd, "strict"),
                ("HDQA-strict (hops=pred)", ctx_hk, st_hk, "strict"),
                ("HDQA-complementary (hops=pred)", ctx_hk, st_hk, "complementary"),
            ):
                res[name] = {**_answer_cfg(q, gold, ctx, policy=pol, decomp_meta=d_meta if "HDQA" in name else None),
                             "context_tokens": st["context_tokens"], "n_retrieved": st["n_retrieved"],
                             "gold_in_context": _gold_in_strs(gold, ctx), "plan_size": len(sub_qs), "hops_used": hp, "budget": b}
            res["HDQA-cascade (hops=pred)"] = _derive_cascade(res["HDQA-strict (hops=pred)"], res["HDQA-complementary (hops=pred)"])
            return {"id": row["id"], "question": q, "gold": gold, "sub_questions": sub_qs, "hops_pred": hp,
                    "graph_size": len(row["graph"]), "results": res}

        records = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
            for i, rec in enumerate(ex.map(eval_one, rows), 1):
                records.append(rec)
                if i % 25 == 0 or i == len(rows):
                    print(f"  [exp6b metaqa{hop}] {i}/{len(rows)} ({time.time()-t0:.1f}s)", flush=True)
        summary = _summarize_records(records, cfgs)
        hk = [r["results"]["HDQA-strict (hops=pred)"]["hit"] for r in records]
        paired = {f"strict_vs_{k}": bench_metrics.mcnemar(hk, [r["results"][k]["hit"] for r in records])
                  for k in ("Dense RAG (budget = HDQA)", "No decomposition (hops=pred, budget = HDQA)")}
        all_out[f"metaqa{hop}"] = {"model": _vllm_model, "n": len(records), "seed": seed, "summary": summary,
                                   "hops_pred_correct_pct": round(100 * sum(r["hops_pred"] == hop for r in records) / max(len(records), 1), 1),
                                   "paired_mcnemar": paired, "per_question": records}
        for c in cfgs:
            print(f"    {c:44s} acc={summary[c]['acc']:5.1f} ctx_recall={summary[c].get('gold_recall_context')}", flush=True)
        (outdir / "qwen_exp6b_metaqa_predhops.json").write_text(json.dumps(all_out, indent=2))
    print(f"[Saved] {outdir/'qwen_exp6b_metaqa_predhops.json'}")
    return all_out


# ---------------------------------------------------------------------------
# AUDIT ADDITION (Exp 7): decomposition vs no-decomposition at a MATCHED context budget, on held-out CWQ items.
# Finding behind it: in Exp 1 the pruning budget grows with plan size, so the decomposed arm saw ~50 % more context on CWQ
# (1,672 vs 1,091 tokens) than "No decomposition" and "Dense RAG (matched budget)". Pre-registered primary test:
# plan>=2 items, HDQA-strict(decomp) vs No-decomposition at the SAME budget as the decomposed arm. Items 200..200+n of the
# seed-13 sample are NOT in Exp 1 (which used the first 200).
# ---------------------------------------------------------------------------
def run_exp7_decomp_matched(outdir: Path, n: int = 200, workers: int = 12):
    print(f"\n=== EXP 7: matched-budget decomposition control (CWQ held-out n={n}) ===")
    t0 = time.time()
    rows = data.sample("cwq", 200 + n, seed=13)[200:]
    FIX = (600, 1000)
    arms = ["IO (no-KG)", "decomp @adaptive", "no-decomp @adaptive (matched)", "dense @adaptive (matched)"]
    for b in FIX:
        arms += [f"decomp @{b}", f"no-decomp @{b}", f"dense @{b}"]

    def eval_one(row):
        q, gold = row["question"], row["answer"]
        g = build_graph(row["graph"])
        anchors = link_entities(g, row.get("q_entity", []))
        sub_qs, d_meta = _decompose_qwen(q)
        B = _adaptive_budget(len(sub_qs))
        res = {"IO (no-KG)": _answer_cfg(q, gold, [], policy="io")}

        def arm(name, mode, subs, budget):
            ctx, st = _retrieve_and_prune(g, anchors, q, subs, mode=mode, budget_tokens=budget)
            res[name] = {**_answer_cfg(q, gold, ctx, policy="strict", decomp_meta=d_meta if (mode != "dense" and len(subs) > 1) else None),
                         "context_tokens": st["context_tokens"], "n_retrieved": st["n_retrieved"], "gold_in_context": _gold_in_strs(gold, ctx)}
        arm("decomp @adaptive", "relation_guided", sub_qs, B)
        arm("no-decomp @adaptive (matched)", "relation_guided", [q], B)
        arm("dense @adaptive (matched)", "dense", [q], B)
        for b in FIX:
            arm(f"decomp @{b}", "relation_guided", sub_qs, b)
            arm(f"no-decomp @{b}", "relation_guided", [q], b)
            arm(f"dense @{b}", "dense", [q], b)
        return {"id": row["id"], "question": q, "gold": gold, "sub_questions": sub_qs, "budget_adaptive": B, "results": res}

    records = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        for i, rec in enumerate(ex.map(eval_one, rows), 1):
            records.append(rec)
            if i % 25 == 0 or i == len(rows):
                print(f"  [exp7] {i}/{len(rows)} ({time.time()-t0:.1f}s)", flush=True)
    summary = _summarize_records(records, arms)
    out = {"model": _vllm_model, "n": len(records), "dataset": "cwq (items 200..200+n of seed-13 sample)", "summary": summary, "per_question": records}
    (outdir / "qwen_exp7_decomp_matched.json").write_text(json.dumps(out, indent=2))
    for a in arms:
        print(f"    {a:34s} acc={summary[a]['acc']:5.1f} ctx_recall={summary[a].get('gold_recall_context')} tok={summary[a]['avg_context_tokens']}", flush=True)
    print(f"[Saved] {outdir/'qwen_exp7_decomp_matched.json'}")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--model", default="Qwen/Qwen3.8-27B")
    ap.add_argument("--encoder-device", default="cpu")
    ap.add_argument("--outdir", default="/content/results")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--n-main", type=int, default=150)
    ap.add_argument("--n-sub", type=int, default=100)
    ap.add_argument("--n-kgqagen", type=int, default=120)
    ap.add_argument("--only-exp4", action="store_true")
    ap.add_argument("--only", default="", help="Comma list from exp1,exp2,exp3,exp4 (default: all). exp2/exp3 reuse sub-questions from an existing exp1 JSON in --outdir.")
    ap.add_argument("--kgqagen-anchors", choices=["oracle", "predicted"], default="oracle",
                    help="Exp 4 anchor source: gold-proof subjects (shipped) or question-text linker (leak-free control).")
    args = ap.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    init_models(args.base_url, args.model, device=args.encoder_device)

    if args.only_exp4:
        run_exp4_kgqagen_stress(outdir, n=args.n_kgqagen, workers=args.workers, anchor_mode=args.kgqagen_anchors)
        print("\n[EXP 4 COMPLETE]")
        return

    want = {x.strip() for x in args.only.split(",") if x.strip()} or {"exp1", "exp2", "exp3", "exp4"}
    if "exp7" in want:
        run_exp7_decomp_matched(outdir, n=args.n_sub, workers=args.workers)
        want.discard("exp7")
        if not want:
            print("\n[EXP 7 COMPLETE]")
            return
    if "exp6" in want:
        run_exp6_metaqa(outdir, n=args.n_sub, workers=args.workers)
        want.discard("exp6")
    if "exp6b" in want:
        run_exp6b_metaqa_predhops(outdir, n=args.n_sub, workers=args.workers)
        want.discard("exp6b")
        if not want:
            print("\n[EXP 6 COMPLETE]")
            return
    exp1 = None
    exp1_path = outdir / "qwen_exp1_5_cross_backbone_cot.json"
    if "exp1" in want:
        exp1 = run_exp1_and_5(outdir, n=args.n_main, workers=args.workers)
    elif want & {"exp2", "exp3"}:
        exp1 = json.loads(exp1_path.read_text())  # sub-questions are reused so arms stay paired
    if "exp2" in want:
        run_exp2_bounds(outdir, exp1, n=args.n_sub, workers=args.workers)
    if "exp3" in want:
        run_exp3_entity_linking(outdir, exp1, n=args.n_sub, workers=args.workers)
    if "exp4" in want:
        run_exp4_kgqagen_stress(outdir, n=args.n_kgqagen, workers=args.workers, anchor_mode=args.kgqagen_anchors)
    print("\n[KGQA EXPERIMENTS COMPLETE]", sorted(want))


if __name__ == "__main__":
    main()
