"""
Focused cross-backbone generalization replication using OpenAI `gpt-6-luna`
(3rd backbone alongside gpt-5.4-nano and Qwen/Qwen3.8-27B).

Evaluates WebQSP (n=150, seed=13) and CWQ (n=150, seed=13) across:
  - IO (no-KG)
  - Dense RAG (matched budget)
  - HDQA-strict (relation-guided entity-anchored retrieval + adaptive pruning)
  - HDQA-complementary (graph-first with declared parametric fallback)

Reads OPENAI_API_KEY from environment (never hardcoded).
Saves full per-question records and statistics to results/gpt6_luna_replication.json.
"""

from __future__ import annotations

import concurrent.futures
import json
import os
import re
import statistics
import sys
import threading
import time
from collections import Counter
from pathlib import Path

import numpy as np
from openai import OpenAI

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from bench import metric_defs, metrics as bench_metrics
from bench.freebase_graph import build_graph, link_entities, typed_retrieve, all_edges, linearize
from bench.llm import (
    DECOMPOSE_SYSTEM, ANSWER_SYSTEM_STRICT, ANSWER_SYSTEM_COMPLEMENTARY, IO_SYSTEM,
    _number_triples, parse_answer, resolve_citations, count_invalid_citations, parse_source,
)
from sentence_transformers import SentenceTransformer
from bench.pipeline import _cosine_topk, N_CANDIDATES
from bench.revision_diagnostics import _stream_filter_and_sample
from pipeline.context_pruner import prune

MODEL = os.getenv("LUNA_MODEL", "gpt-6-luna")
RESULTS = ROOT / "results"

_bi_lock = threading.Lock()
_ce_lock = threading.Lock()


def _chat(client: OpenAI, system: str, user: str, max_tokens: int = 1024) -> dict:
    t0 = time.time()
    try:
        kwargs = dict(
            model=MODEL,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            max_completion_tokens=max_tokens,
        )
        # Keep reasoning effort low for speed and cost efficiency
        try:
            resp = client.chat.completions.create(**kwargs, reasoning_effort="low")
        except Exception:
            resp = client.chat.completions.create(**kwargs)
        elapsed = round(time.time() - t0, 3)
        text = (resp.choices[0].message.content or "").strip()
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


def _decompose(client: OpenAI, question: str) -> tuple[list[str], dict]:
    r = _chat(client, DECOMPOSE_SYSTEM, f"Question: {question}", max_tokens=1024)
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


def _retrieve_and_prune(encoder, graph, anchors, question, sub_qs, mode="relation_guided"):
    all_e = all_edges(graph)
    all_s = linearize(graph, all_e)
    if not all_s:
        return [], 0
    with _bi_lock:
        q_emb = np.asarray(encoder.encode([question], show_progress_bar=False)[0], dtype=np.float32)

    if mode == "dense":
        with _bi_lock:
            e_emb = np.asarray(encoder.encode(all_s, batch_size=256, show_progress_bar=False), dtype=np.float32)
        top = _cosine_topk(q_emb, e_emb, N_CANDIDATES)
        cand = [all_s[i] for i in top]
        plan_size = 1
    else:
        seen, edges = set(), []
        for sq in sub_qs:
            with _bi_lock:
                tris = typed_retrieve(graph, anchors, sq, encoder, hops=2, max_rel_per_node=12, max_triples=800)
            for t in tris:
                if t not in seen:
                    seen.add(t)
                    edges.append(t)
        cand = linearize(graph, edges)
        plan_size = len(sub_qs)
        if len(cand) > N_CANDIDATES:
            with _bi_lock:
                c_emb = np.asarray(encoder.encode(cand, batch_size=256, show_progress_bar=False), dtype=np.float32)
            top = _cosine_topk(q_emb, c_emb, N_CANDIDATES)
            cand = [cand[i] for i in top]

    with _ce_lock:
        ctx, stats = prune(cand, question, plan_size=plan_size)
    return ctx, stats["pruned_tokens"]


def _answer(client: OpenAI, question: str, gold: list[str], ctx: list[str], policy: str, decomp_meta: dict | None = None) -> dict:
    if policy == "io":
        r = _chat(client, IO_SYSTEM, f"Question: {question}", max_tokens=1024)
        pred = parse_answer(r["text"])
        return {
            "hit": int(metric_defs.containment_answer(pred, gold)),
            "pred": pred,
            "answer_text": r["text"],
            "input_tokens": r["input_tokens"],
            "output_tokens": r["output_tokens"],
            "latency_s": r["latency_s"],
            "n_cited": 0,
            "faithfulness": None,
            "groundedness": 0.0,
            "source": "parametric",
            "api_errors": r["error"],
        }
    sys_p = ANSWER_SYSTEM_COMPLEMENTARY if policy == "complementary" else ANSWER_SYSTEM_STRICT
    kg = _number_triples(ctx) if ctx else "(no triples retrieved)"
    r = _chat(client, sys_p, f"KNOWLEDGE GRAPH TRIPLES:\n{kg}\n\nQUESTION:\n{question}", max_tokens=1024)
    out = r["text"]
    pred = parse_answer(out)
    cited = resolve_citations(out, ctx)
    n_inv = count_invalid_citations(out, ctx)
    return {
        "hit": int(metric_defs.containment_answer(pred, gold)),
        "pred": pred,
        "answer_text": out,
        "input_tokens": r["input_tokens"] + (decomp_meta["input_tokens"] if decomp_meta else 0),
        "output_tokens": r["output_tokens"] + (decomp_meta["output_tokens"] if decomp_meta else 0),
        "latency_s": round(r["latency_s"] + (decomp_meta["latency_s"] if decomp_meta else 0.0), 3),
        "n_cited": len(cited),
        "faithfulness": bench_metrics.citation_faithfulness(cited, ctx, n_inv),
        "groundedness": bench_metrics.answer_groundedness(pred, ctx),
        "source": parse_source(out),
        "api_errors": r["error"] + (decomp_meta["error"] if decomp_meta else 0),
    }


def _summarize(records: list[dict], cfgs: list[str]) -> dict:
    out = {}
    for cfg in cfgs:
        recs = [q["results"][cfg] for q in records]
        n = len(recs)
        k = sum(r["hit"] for r in recs)
        lo, hi = bench_metrics.wilson_ci(k, n)
        ans = [r for r in recs if r["pred"]]
        cov = round(100 * len(ans) / n, 1)
        sel = round(100 * sum(r["hit"] for r in ans) / max(len(ans), 1), 1)
        faith = [r["faithfulness"] for r in recs if r.get("faithfulness") is not None]
        grnd = [r["groundedness"] for r in recs if r.get("groundedness") is not None]
        srcs = Counter(r.get("source") for r in recs)
        src_acc = {
            str(s): {
                "n": cnt,
                "share_pct": round(100 * cnt / n, 1),
                "acc_pct": round(100 * sum(r["hit"] for r in recs if r.get("source") == s) / max(cnt, 1), 1),
            }
            for s, cnt in srcs.items()
        }
        out[cfg] = {
            "n": n,
            "acc": round(100 * k / n, 1),
            "ci95": [round(100 * lo, 1), round(100 * hi, 1)],
            "coverage": cov,
            "selective_acc": sel,
            "faithfulness": round(100 * sum(faith) / len(faith), 1) if faith else None,
            "groundedness": round(100 * sum(grnd) / len(grnd), 1) if grnd else None,
            "citation_rate": round(100 * sum(1 for r in recs if r.get("n_cited", 0) > 0) / n, 1),
            "avg_input_tokens": round(statistics.mean(r["input_tokens"] for r in recs), 1),
            "avg_output_tokens": round(statistics.mean(r["output_tokens"] for r in recs), 1),
            "total_input_tokens": sum(r["input_tokens"] for r in recs),
            "total_output_tokens": sum(r["output_tokens"] for r in recs),
            "api_errors": sum(r.get("api_errors", 0) for r in recs),
            "sources": src_acc,
        }
    return out


def main():
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    os.environ["EMBEDDING_DEVICE"] = "cpu"
    api_key = os.environ.get("OPENAI_API_KEY")
    assert api_key and api_key.startswith("sk-"), "Set OPENAI_API_KEY in env"
    client = OpenAI(api_key=api_key, timeout=90.0, max_retries=5)
    encoder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="cpu")

    n = int(os.getenv("LUNA_N", "150"))
    cfgs = ["IO (no-KG)", "Dense RAG (matched budget)", "HDQA-strict", "HDQA-complementary"]
    all_out = {}

    for ds in ("webqsp", "cwq"):
        t0 = time.time()
        print(f"\n[gpt-6-luna] Loading {ds} (n={n}, seed=13)...", flush=True)
        _st, rows = _stream_filter_and_sample(ds, n, seed=13)
        ckpt_path = RESULTS / f"ckpt_gpt6_luna_{ds}.jsonl"
        done_by_id = {}
        if ckpt_path.exists():
            for line in ckpt_path.read_text().splitlines():
                if line.strip():
                    rec = json.loads(line)
                    done_by_id[str(rec["id"])] = rec
            print(f"  [gpt-6-luna {ds}] Resumed {len(done_by_id)} cached questions from checkpoint", flush=True)

        todo = [r for r in rows if str(r["id"]) not in done_by_id]
        ckpt_lock = threading.Lock()

        def eval_one(row):
            q = row["question"]
            gold = row["answer"]
            g = build_graph(row["graph"])
            anchors = link_entities(g, row.get("q_entity", []))
            sub_qs, d_meta = _decompose(client, q)
            ctx_dn, _ = _retrieve_and_prune(encoder, g, anchors, q, [q], mode="dense")
            ctx_rg, _ = _retrieve_and_prune(encoder, g, anchors, q, sub_qs, mode="relation_guided")
            res = {
                "IO (no-KG)": _answer(client, q, gold, [], "io"),
                "Dense RAG (matched budget)": _answer(client, q, gold, ctx_dn, "strict"),
                "HDQA-strict": _answer(client, q, gold, ctx_rg, "strict", decomp_meta=d_meta),
                "HDQA-complementary": _answer(client, q, gold, ctx_rg, "complementary", decomp_meta=d_meta),
            }
            rec = {"id": row["id"], "question": q, "gold": gold, "sub_questions": sub_qs, "results": res}
            with ckpt_lock:
                with open(ckpt_path, "a") as cf:
                    cf.write(json.dumps(rec) + "\n")
            return rec

        with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
            for i, rec in enumerate(ex.map(eval_one, todo), 1):
                done_by_id[str(rec["id"])] = rec
                if i % 25 == 0 or i == len(todo):
                    print(f"  [gpt-6-luna {ds}] {len(done_by_id)}/{len(rows)} ({time.time()-t0:.1f}s)", flush=True)

        records = [done_by_id[str(r["id"])] for r in rows]

        io_h = [r["results"]["IO (no-KG)"]["hit"] for r in records]
        dn_h = [r["results"]["Dense RAG (matched budget)"]["hit"] for r in records]
        st_h = [r["results"]["HDQA-strict"]["hit"] for r in records]
        cp_h = [r["results"]["HDQA-complementary"]["hit"] for r in records]

        def lg(b, a):
            bc = sum(b)
            lost = sum(1 for x, y in zip(b, a) if x == 1 and y == 0)
            gained = sum(1 for x, y in zip(b, a) if x == 0 and y == 1)
            return {"backbone_correct": bc, "lost": lost, "gained": gained, "net": gained - lost}

        summary = _summarize(records, cfgs)
        paired = {
            "strict_vs_dense": bench_metrics.mcnemar(st_h, dn_h),
            "comp_vs_strict": bench_metrics.mcnemar(cp_h, st_h),
            "comp_vs_io": bench_metrics.mcnemar(cp_h, io_h),
        }
        knowledge = {"strict": lg(io_h, st_h), "complementary": lg(io_h, cp_h)}
        all_out[ds] = {
            "model": MODEL,
            "n": len(records),
            "elapsed_s": round(time.time() - t0, 1),
            "summary": summary,
            "paired_mcnemar": paired,
            "knowledge_interaction": knowledge,
            "per_question": records,
        }
        print(f"  [gpt-6-luna {ds}] SUMMARY:", flush=True)
        for c in cfgs:
            s = summary[c]
            print(f"    {c:28s} acc={s['acc']:5.1f}  cov={s['coverage']:5.1f}%  sel={s['selective_acc']:5.1f}%  in_tok={s['total_input_tokens']:,}  out_tok={s['total_output_tokens']:,}", flush=True)
        print(f"  [gpt-6-luna {ds}] knowledge={knowledge}", flush=True)

    out_path = RESULTS / "gpt6_luna_replication.json"
    out_path.write_text(json.dumps(all_out, indent=2))
    print(f"\n[Done] Wrote {out_path}", flush=True)


if __name__ == "__main__":
    main()
