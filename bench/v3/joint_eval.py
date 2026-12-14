"""
Joint HDQA + DCM evaluation on a longitudinal scholarly-recommendation benchmark (120 luna-authored conversations over a REAL
OpenAlex KG of 1,172 papers in 12 research areas).  Ground truth comes from the KG's own area labels and publication years.

Systems (same HDQA retrieval/pruning/generation everywhere; only the persistent memory differs):
  HDQA only                          no memory: the request alone reaches the retriever
  HDQA + flat memory                 every user turn stored, top-6 retrieval, no consolidation
  HDQA + DCM without supersession    dedup(+numeric guard) only
  HDQA + full DCM                    dedup(+guard) + learned supersession + history-aware read
  HDQA + full transcript (reference) the whole conversation is pasted in the prompt (no memory system)
  [optional] HDQA(PPAP) + full DCM   structure-preserving pruning instead of cross-encoder top-k

Per conversation: memory read -> query rewrite (current interests + recency preference) -> area linking -> graph retrieval ->
pruning -> five recommendations with citations -> history question answered from memory.
Metrics: recommendation relevance (current area AND year >= preferred), current-area precision, stale-preference violation,
history recovery, citation support (recommended paper really is a KG node AND is in the retrieved context), tokens.

    python bench/v3/joint_eval.py --outdir /content/results_v3 --workers 4 --encoder-device cuda
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import re
import statistics
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "bench"))
import colab_qwen_dcm as D                       # noqa: E402
from bench import colab_qwen_kgqa as K           # noqa: E402
from bench.freebase_graph import build_graph, linearize, typed_retrieve, all_edges   # noqa: E402
from bench.v3.ppap import PPAPParams, ce_topk, ppap_select, prepare                  # noqa: E402

KG_PATH = ROOT / "results" / "v3" / "joint_kg.json"
DIALOG_PATH = ROOT / "results" / "v3" / "joint_dialogs.json"

REWRITE_SYSTEM = """You turn a user's memory notes and request into ONE search query for a paper database.
State the research area(s) the user CURRENTLY wants (use the user's own phrase) and any publication-year preference.
Use the most recent information; ignore entries tagged [HISTORICAL/SUPERSEDED] and anything the user described as temporary.
Output only the query (one line)."""
REC_SYSTEM = """You recommend papers using ONLY the knowledge-graph triples below (format: paper (year) | has research area | area).
Rules:
1. Recommend exactly five distinct papers that appear in the triples, copying the paper label EXACTLY (with its year).
2. Respect the user's current research interests and publication-year preference given in the memory notes / conversation;
   do not recommend areas the user said they no longer care about, and do not use temporary requests for the user's main direction.
3. Output five lines: "<n>. <paper label> [triple numbers]". Nothing else."""
SYSTEMS = ["HDQA only", "HDQA + flat memory", "HDQA + DCM without supersession", "HDQA + full DCM", "HDQA + full transcript (reference)"]
PPAP_SYSTEM = "HDQA(PPAP) + full DCM"


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9 ]", "", s.lower())


class Bench:
    def __init__(self, ppap: PPAPParams | None):
        kg = json.loads(KG_PATH.read_text())
        self.kg = kg
        self.papers = kg["papers"]
        self.by_norm = [(_norm(p["title"]), p) for p in self.papers]
        self.g = build_graph(kg["triples"])
        self.area_names = kg["areas"]
        with K._bi_lock:
            e = np.asarray(K._bi_encoder.encode(self.area_names, show_progress_bar=False), dtype=np.float32)
        self.area_emb = e / (np.linalg.norm(e, axis=1, keepdims=True) + 1e-9)
        self.all_s = linearize(self.g, all_edges(self.g))
        self.ppap = ppap
        self.scorer = D._get_learned_pair_scorer()

    # -- memory ---------------------------------------------------------------------------------------------
    def make_memory(self, system: str, dialog: dict):
        items = [{"text": t, "timestamp": f"turn {i + 1}", "speaker": dialog["id"], "gt_type": None, "attribute": None} for i, t in enumerate(dialog["turns"])]
        if system == "HDQA + flat memory":
            st = D.FastDCMStore(enable_dedup=False, enable_supersession=False)
        elif system == "HDQA + DCM without supersession":
            st = D.FastDCMStore(enable_dedup=True, enable_supersession=False, dedup_guard=True)
        else:   # full DCM (also used by the PPAP variant)
            st = D.FastDCMStore(enable_dedup=True, enable_supersession=True, dedup_guard=True, pair_scorer=self.scorer)
        st.batch_ingest(items)
        return st

    def read_memory(self, system: str, st, query: str, k: int = 6) -> str:
        ret = st.retrieve_history_aware(query, top_k=k) if system in ("HDQA + full DCM", PPAP_SYSTEM) else st.retrieve(query, top_k=k)
        return D._format_mem_context(ret)

    # -- graph side ---------------------------------------------------------------------------------------------
    def link_areas(self, query: str) -> list[str]:
        with K._bi_lock:
            q = np.asarray(K._bi_encoder.encode([query], show_progress_bar=False)[0], dtype=np.float32)
        q /= (np.linalg.norm(q) + 1e-9)
        sims = self.area_emb @ q
        best = float(sims.max())
        return [self.area_names[i] for i in np.argsort(-sims)[:2] if sims[i] >= max(0.40, best - 0.08)]

    def retrieve(self, query: str, anchors: list[str], use_ppap: bool, budget: int = 1000):
        if anchors:
            with K._bi_lock:
                tris = typed_retrieve(self.g, anchors, query, K._bi_encoder, hops=1, max_rel_per_node=150, max_triples=400)
            cands = linearize(self.g, tris)
        else:   # no usable anchor: dense retrieval over the whole KG
            with K._bi_lock:
                qe = np.asarray(K._bi_encoder.encode([query], show_progress_bar=False)[0], dtype=np.float32)
                ce = np.asarray(K._bi_encoder.encode(self.all_s, batch_size=256, show_progress_bar=False), dtype=np.float32)
            cands = [self.all_s[i] for i in K._cosine_topk(qe, ce, 400)]
        if not cands:
            return []
        with K._ce_lock:
            s_q = np.asarray(K._ce_encoder.predict([(query, t) for t in cands]).tolist())
        if use_ppap and self.ppap is not None:
            return ppap_select(cands, s_q, None, anchors, budget, K._est_tokens, self.ppap)
        return ce_topk(cands, s_q, budget, K._est_tokens)

    # -- scoring ---------------------------------------------------------------------------------------------
    def parse_recs(self, text: str, ctx: list[str]) -> list[dict]:
        recs = []
        blob = _norm(" ".join(ctx))
        for line in text.splitlines():
            ln = _norm(line)
            if not ln.strip():
                continue
            hit = next((p for n, p in self.by_norm if n and n in ln), None)
            if hit and all(r["paper"]["label"] != hit["label"] for r in recs):
                recs.append({"paper": hit, "in_context": _norm(hit["title"]) in blob})
            if len(recs) == 5:
                break
        return recs

    @staticmethod
    def hist_ok(ans: str, golds: list[str]) -> bool:
        a = ans.lower()
        for g in golds:
            toks = [w for w in re.findall(r"[a-z]+", g.lower()) if len(w) > 3]
            if not toks or sum(1 for w in toks if w in a) / len(toks) < 0.6:
                return False
        return True

    def run_one(self, dialog: dict, system: str) -> dict:
        calls_in = calls_out = 0
        mem_ctx, st = "", None
        if system in ("HDQA + flat memory", "HDQA + DCM without supersession", "HDQA + full DCM", PPAP_SYSTEM):
            st = self.make_memory(system, dialog)
            mem_ctx = self.read_memory(system, st, dialog["request"])
        elif system == "HDQA + full transcript (reference)":
            mem_ctx = "\n".join(f"[turn {i + 1}] {t}" for i, t in enumerate(dialog["turns"]))
        if system == "HDQA only":
            query = dialog["request"]
        else:
            r = D._llm_chat(REWRITE_SYSTEM, f"MEMORY NOTES:\n{mem_ctx}\n\nREQUEST: {dialog['request']}", max_tokens=80)
            query = r["text"].splitlines()[0] if r["text"] else dialog["request"]
            calls_in += r["input_tokens"]; calls_out += r["output_tokens"]
        anchors = self.link_areas(query)
        ctx = self.retrieve(query, anchors, use_ppap=(system == PPAP_SYSTEM))
        numbered = "\n".join(f"[{i + 1}] {t}" for i, t in enumerate(ctx)) or "(none)"
        r = D._llm_chat(REC_SYSTEM, f"MEMORY NOTES / CONVERSATION:\n{mem_ctx or '(none)'}\n\nTRIPLES:\n{numbered}\n\nREQUEST: {dialog['request']}", max_tokens=380)
        calls_in += r["input_tokens"]; calls_out += r["output_tokens"]
        recs = self.parse_recs(r["text"], ctx)
        Y = dialog["Y"]
        cur, stale = set(dialog["current_areas"]), set(dialog["stale_areas"])
        n_rel = sum(1 for x in recs if x["paper"]["area"] in cur and x["paper"]["year"] >= Y)
        n_area = sum(1 for x in recs if x["paper"]["area"] in cur)
        n_stale = sum(1 for x in recs if x["paper"]["area"] in stale and x["paper"]["area"] not in cur)
        n_year_viol = sum(1 for x in recs if x["paper"]["year"] < Y)
        n_support = sum(1 for x in recs if x["in_context"])
        # history question
        if system == "HDQA only":
            hans, h_in, h_out = "I don't know", 0, 0
        else:
            hctx = (self.read_memory(system, st, dialog["hist_question"], k=6) if st is not None else mem_ctx)
            hr = D._llm_chat(D.MEMORY_READER_SYSTEM, f"RETRIEVED MEMORY:\n{hctx}\n\nQUESTION:\n{dialog['hist_question']}", max_tokens=96)
            hans, h_in, h_out = hr["text"], hr["input_tokens"], hr["output_tokens"]
        inactive = sum(1 for cyl in (st.mem.preference, st.mem.dispreference) for e in cyl.read_all(include_inactive=True) if not e.active) if st else 0
        return {"id": dialog["id"], "type": dialog["type"], "system": system, "query": query, "anchors": anchors, "n_recs": len(recs),
                "n_relevant": n_rel, "n_current_area": n_area, "n_stale": n_stale, "n_year_violation": n_year_viol, "n_supported": n_support,
                "stale_free": int(n_stale == 0), "hist_correct": int(self.hist_ok(hans, dialog["gold_hist"])), "hist_answer": hans,
                "recs": [x["paper"]["label"] for x in recs], "tokens_in": calls_in + h_in, "tokens_out": calls_out + h_out, "memory_inactive": inactive}


def main():
    global KG_PATH, DIALOG_PATH
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--model", default="Qwen/Qwen3.8-27B")
    ap.add_argument("--encoder-device", default="cpu")
    ap.add_argument("--outdir", default="/content/results_v3")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--n", type=int, default=0, help="limit #conversations (smoke)")
    ap.add_argument("--ppap-json", default="", help="path to v3_exp8_dev_grid.json: adds the PPAP + full DCM system with the frozen weights")
    ap.add_argument("--kg", default=str(KG_PATH))
    ap.add_argument("--dialogs", default=str(DIALOG_PATH))
    a = ap.parse_args()
    KG_PATH, DIALOG_PATH = Path(a.kg), Path(a.dialogs)
    outdir = Path(a.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    D.init_models(a.base_url, a.model, encoder_device=a.encoder_device)
    K.init_models(a.base_url, a.model, device=a.encoder_device)
    ppap = None
    if a.ppap_json and Path(a.ppap_json).exists():
        ppap = PPAPParams(**json.loads(Path(a.ppap_json).read_text())["chosen"])
    B = Bench(ppap)
    dialogs = json.loads(DIALOG_PATH.read_text())["dialogs"]
    if a.n:
        dialogs = dialogs[:: max(1, len(dialogs) // a.n)][: a.n]
    systems = SYSTEMS + ([PPAP_SYSTEM] if ppap else [])
    t0 = time.time()
    jobs = [(d, s) for d in dialogs for s in systems]
    out = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=a.workers) as ex:
        for i, r in enumerate(ex.map(lambda j: B.run_one(*j), jobs), 1):
            out.append(r)
            if i % 40 == 0 or i == len(jobs):
                print(f"  [joint] {i}/{len(jobs)} ({time.time()-t0:.0f}s)", flush=True)
    summ = {}
    for s in systems:
        rs = [r for r in out if r["system"] == s]
        n = len(rs)
        summ[s] = {"n": n, "rec_relevance": round(100 * sum(r["n_relevant"] for r in rs) / (5 * n), 1),
                   "current_area_precision": round(100 * sum(r["n_current_area"] for r in rs) / (5 * n), 1),
                   "stale_violation_conv_pct": round(100 * (1 - statistics.mean(r["stale_free"] for r in rs)), 1),
                   "stale_rec_rate": round(100 * sum(r["n_stale"] for r in rs) / (5 * n), 1),
                   "year_violation_rate": round(100 * sum(r["n_year_violation"] for r in rs) / (5 * n), 1),
                   "history_recovery": round(100 * statistics.mean(r["hist_correct"] for r in rs), 1),
                   "citation_support": round(100 * sum(r["n_supported"] for r in rs) / max(sum(r["n_recs"] for r in rs), 1), 1),
                   "avg_recs_returned": round(statistics.mean(r["n_recs"] for r in rs), 2),
                   "avg_tokens_in": round(statistics.mean(r["tokens_in"] for r in rs), 1)}
        for typ in ("S", "C", "T"):
            sub = [r for r in rs if r["type"] == typ]
            if sub:
                summ[s][f"type_{typ}"] = {"n": len(sub), "rec_relevance": round(100 * sum(r["n_relevant"] for r in sub) / (5 * len(sub)), 1),
                                          "stale_violation_conv_pct": round(100 * (1 - statistics.mean(r["stale_free"] for r in sub)), 1),
                                          "history_recovery": round(100 * statistics.mean(r["hist_correct"] for r in sub), 1)}
        print(f"  {s:40s} {summ[s]['rec_relevance']:5.1f} rel | stale {summ[s]['stale_violation_conv_pct']:5.1f}% | hist {summ[s]['history_recovery']:5.1f} | support {summ[s]['citation_support']} | tok {summ[s]['avg_tokens_in']}", flush=True)
    (outdir / "v3_joint_eval.json").write_text(json.dumps({"n_conversations": len(dialogs), "systems": systems, "summary": summ, "per_item": out}, indent=1))
    print("\n[V3 JOINT COMPLETE]")


if __name__ == "__main__":
    main()
