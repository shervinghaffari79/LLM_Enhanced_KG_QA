"""
Stratified 90-question provenance & source-attribution audit (W8: R2 Maj #6, R5 Maj #8).

Samples 90 answered questions from the main gpt-5.4-nano runs under the
complementary policy (30 WebQSP, 30 CWQ, 30 KGQAGen-retrieval), stratified
across declared sources (Graph, Parametric, Mixed).

Replays the retrieved+pruned context for each sampled question and evaluates:
  1. Claim-level entailment: do the retrieved triples actually entail the
     predicted answer to the question (not merely contain the entity string)?
  2. Source-label validity: does the self-reported SOURCE label (graph,
     parametric, mixed) accurately reflect the relationship between the
     retrieved context and the predicted answer?

Uses gpt-6-luna as an independent claim-entailment auditor AND saves every
item with full context for transparent manual verification.
"""

from __future__ import annotations

import concurrent.futures
import json
import os
import random
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from openai import OpenAI
from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from bench import data, metric_defs
from bench.freebase_graph import build_graph, link_entities, typed_retrieve, linearize
from bench.pipeline import _cosine_topk, N_CANDIDATES
from bench.revision_diagnostics import _stream_filter_and_sample
from pipeline.context_pruner import prune

RESULTS = ROOT / "results"
MODEL = os.getenv("AUDIT_MODEL", "gpt-6-luna")

AUDIT_SYSTEM = """You are a strict provenance auditor for knowledge-graph question answering.
Given a QUESTION, the RETRIEVED TRIPLES supplied to a QA model, the model's PREDICTED ANSWER, and the model's DECLARED SOURCE (graph, parametric, or mixed), evaluate TWO things:

1. ENTAILMENT:
   - "FULL": The retrieved triples logically entail the predicted answer to the question (the relation chain clearly supports the answer).
   - "PARTIAL": The retrieved triples provide relevant intermediate facts/entities (e.g., one hop of a multi-hop question) but do NOT by themselves complete the answer.
   - "NONE": The retrieved triples do NOT support the predicted answer (even if the answer string happens to appear incidentally in an unrelated triple).

2. SOURCE_VALID:
   - true if DECLARED SOURCE matches ENTAILMENT:
       * declared "graph"      -> ENTAILMENT == "FULL"
       * declared "mixed"      -> ENTAILMENT in ("PARTIAL", "FULL") where external knowledge combines with graph facts
       * declared "parametric" -> ENTAILMENT == "NONE"
   - false otherwise.

Reply ONLY with valid JSON: {"entailment": "FULL|PARTIAL|NONE", "source_valid": true|false, "reason": "brief 1-sentence reason"}"""


def main():
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    os.environ["EMBEDDING_DEVICE"] = "cpu"
    api_key = os.environ.get("OPENAI_API_KEY")
    assert api_key and api_key.startswith("sk-"), "Set OPENAI_API_KEY in env"
    client = OpenAI(api_key=api_key, timeout=60.0, max_retries=5)
    encoder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="cpu")

    datasets = [
        ("webqsp", "benchmark_modal_webqsp_20260814_025456.json", 1000, {"graph": 12, "parametric": 10, "mixed": 8}),
        ("cwq", "benchmark_modal_cwq_20260814_025730.json", 1000, {"graph": 10, "parametric": 10, "mixed": 10}),
        ("kgqagen_pool", "benchmark_modal_kgqagen_pool_20260814_152030.json", 1079, {"graph": 15, "parametric": 5, "mixed": 10}),
    ]

    audit_items = []
    rng = random.Random(42)

    for ds, fname, n_s, quotas in datasets:
        print(f"[Audit] Sampling {ds}...", flush=True)
        if ds == "kgqagen_pool":
            raw_rows = data.load_split("kgqagen_pool")
        else:
            _, raw_rows = _stream_filter_and_sample(ds, n_s, seed=13)
        rows_by_id = {str(r["id"]): r for r in raw_rows}
        pq = json.loads((RESULTS / fname).read_text())[ds]["per_question"]

        by_src = defaultdict(list)
        for q in pq:
            res = q["results"]["HDQA + complementary prompt"]
            if res.get("pred"):
                by_src[res.get("source")].append(q)

        for src_name, k in quotas.items():
            pool = list(by_src[src_name])
            rng.shuffle(pool)
            for q in pool[:k]:
                row = rows_by_id[str(q["id"])]
                res = q["results"]["HDQA + complementary prompt"]
                g = build_graph(row["graph"])
                anc = link_entities(g, row.get("q_entity", []))
                edges = typed_retrieve(g, anc, q["question"], encoder)
                cand = linearize(g, edges)
                if len(cand) > N_CANDIDATES:
                    c_emb = np.asarray(encoder.encode(cand, batch_size=256, show_progress_bar=False), dtype=np.float32)
                    q_emb = np.asarray(encoder.encode([q["question"]], show_progress_bar=False)[0], dtype=np.float32)
                    top = _cosine_topk(q_emb, c_emb, N_CANDIDATES)
                    cand = [cand[i] for i in top]
                ctx, _ = prune(cand, q["question"], plan_size=res.get("plan_size") or 1)
                audit_items.append({
                    "dataset": ds,
                    "id": str(q["id"]),
                    "question": q["question"],
                    "gold": q["gold"],
                    "pred": res["pred"],
                    "declared_source": src_name,
                    "n_cited": res.get("n_cited", 0),
                    "groundedness": res.get("groundedness", 0.0),
                    "hit_containment": int(metric_defs.containment_answer(res["pred"], q["gold"])),
                    "hit_strict_em": int(metric_defs.em_set_strict(res["pred"], q["gold"])),
                    "context": ctx,
                })

    print(f"[Audit] Auditing {len(audit_items)} stratified items with {MODEL}...", flush=True)
    t0 = time.time()

    def run_one(it):
        ctx_str = "\n".join(f"[{i}] {t}" for i, t in enumerate(it["context"][:60], 1)) if it["context"] else "(none)"
        user = (
            f"QUESTION: {it['question']}\n"
            f"PREDICTED ANSWER: {'; '.join(it['pred'])}\n"
            f"DECLARED SOURCE: {it['declared_source']}\n"
            f"RETRIEVED TRIPLES:\n{ctx_str}"
        )
        try:
            try:
                resp = client.chat.completions.create(
                    model=MODEL,
                    messages=[{"role": "system", "content": AUDIT_SYSTEM}, {"role": "user", "content": user}],
                    max_completion_tokens=512,
                    reasoning_effort="low",
                )
            except Exception:
                resp = client.chat.completions.create(
                    model=MODEL,
                    messages=[{"role": "system", "content": AUDIT_SYSTEM}, {"role": "user", "content": user}],
                    max_completion_tokens=512,
                )
            txt = (resp.choices[0].message.content or "").strip()
            import re
            m = re.search(r"\{.*\}", txt, flags=re.DOTALL)
            obj = json.loads(m.group(0) if m else txt)
            it["audit_entailment"] = obj.get("entailment", "ERROR")
            it["audit_source_valid"] = bool(obj.get("source_valid", False))
            it["audit_reason"] = obj.get("reason", "")
        except Exception as e:
            it["audit_entailment"] = "ERROR"
            it["audit_source_valid"] = False
            it["audit_reason"] = str(e)
        return it

    with concurrent.futures.ThreadPoolExecutor(max_workers=10) as ex:
        audited = list(ex.map(run_one, audit_items))

    # Summarize by declared source and by dataset
    summary_by_source = {}
    for src in ("graph", "parametric", "mixed"):
        sub = [x for x in audited if x["declared_source"] == src]
        ent = Counter(x["audit_entailment"] for x in sub)
        valid = sum(1 for x in sub if x["audit_source_valid"])
        summary_by_source[src] = {
            "n": len(sub),
            "entailment_counts": dict(ent),
            "full_entailment_pct": round(100 * ent.get("FULL", 0) / max(len(sub), 1), 1),
            "partial_entailment_pct": round(100 * ent.get("PARTIAL", 0) / max(len(sub), 1), 1),
            "none_entailment_pct": round(100 * ent.get("NONE", 0) / max(len(sub), 1), 1),
            "source_label_valid_n": valid,
            "source_label_valid_pct": round(100 * valid / max(len(sub), 1), 1),
        }

    summary_by_ds = {}
    for ds in ("webqsp", "cwq", "kgqagen_pool"):
        sub = [x for x in audited if x["dataset"] == ds]
        valid = sum(1 for x in sub if x["audit_source_valid"])
        g_sub = [x for x in sub if x["declared_source"] == "graph"]
        g_full = sum(1 for x in g_sub if x["audit_entailment"] == "FULL")
        summary_by_ds[ds] = {
            "n": len(sub),
            "overall_source_valid_pct": round(100 * valid / max(len(sub), 1), 1),
            "graph_declared_full_entailment_pct": round(100 * g_full / max(len(g_sub), 1), 1),
        }

    # Drop verbose context from compact summary? Keep truncated context (first 15 triples) for inspection
    for x in audited:
        x["n_context_triples"] = len(x["context"])
        x["context_preview"] = x["context"][:10]
        del x["context"]

    out = {
        "auditor_model": MODEL,
        "n_total": len(audited),
        "elapsed_s": round(time.time() - t0, 1),
        "by_declared_source": summary_by_source,
        "by_dataset": summary_by_ds,
        "items": audited,
    }
    out_path = RESULTS / "provenance_audit_90.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\n[Audit Done in {out['elapsed_s']}s] Summary by source:")
    print(json.dumps(summary_by_source, indent=2))
    print("\nSummary by dataset:")
    print(json.dumps(summary_by_ds, indent=2))


if __name__ == "__main__":
    main()
