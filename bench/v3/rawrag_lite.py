"""
RAW-RAG-lite: the verbatim-first baseline that the 2026 memory literature reports as hard to beat
("raw history + dense retrieval + cross-encoder rerank"), run on EXACTLY the items of the stored DCM-vs-flat comparison.

Same encoder, same flat store (no dedup, no supersession), same reader prompt, same top_k = 20 and the same self-judge as the
stored `flat` and `DCM` arms of results/v2/qwen_dcm_locomo.json (n = 407 incl. 100 adversarial) and qwen_dcm_longmemeval.json
(n = 144).  The ONLY difference to the flat arm: 60 dense candidates are re-ranked by a cross-encoder before the top 20 are kept.
Item selection is read from the stored files (no re-derivation), so every record is paired with the stored flat / DCM records.

    python bench/v3/rawrag_lite.py --stored /content/stored --outdir /content/results_v3 --workers 4 --encoder-device cuda

Writes v3_rawrag_lite.json.  Statistics (paired McNemar vs flat and vs DCM, conversation-level cluster bootstrap) are produced by
bench/analyze_v3_results.py.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import random
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "bench"))

from bench import colab_qwen_dcm as D                     # noqa: E402

N_CAND = 60
TOP_K = 20
_ce = None
_ce_lock = None
# --store dcm_overlay (v3 H12): the SHIPPED DCM write path (dedup + regex-router supersession) plus the dedup guard, read through the
# lossless overlay (superseded entries retrievable but tagged, at most TOP_K // 4 of them) with the same cross-encoder re-ranking.
STORE_MODE = "flat"


def _ce_score(q: str, texts: list[str]):
    with _ce_lock:
        return _ce.predict([(q, t) for t in texts])


def _make_store(items: list[dict]):
    if STORE_MODE == "dcm_overlay":
        st = D.FastDCMStore(enable_dedup=True, enable_supersession=True, dedup_guard=True)
    else:
        st = D.FastDCMStore(enable_dedup=False, enable_supersession=False)
    st.batch_ingest(items)
    return st


def _read(store, q: str) -> list[dict]:
    if STORE_MODE == "dcm_overlay":
        return store.retrieve_overlay(q, top_k=TOP_K, n_cand=N_CAND, max_inactive=D.overlay_cap(TOP_K), scorer=_ce_score)
    return rerank(q, store.retrieve(q, top_k=N_CAND), TOP_K)


def rerank(q: str, entries: list[dict], k: int = TOP_K) -> list[dict]:
    if not entries:
        return []
    pairs = [(q, (e.get("metadata", {}).get("last_raw") or e["content"])) for e in entries]
    with _ce_lock:
        s = np.asarray(_ce.predict(pairs), dtype=np.float64)
    return [entries[int(i)] for i in np.argsort(-s)[:k]]


def _chunks(content: str, role: str, ts: str) -> list[dict]:
    """The stored LongMemEval harness' chunking (sentence-level pieces of about 350 characters for long turns)."""
    if len(content) <= 400:
        return [{"text": content, "speaker": role, "timestamp": ts}]
    out, buf = [], ""
    for s in re.split(r"(?<=[.!?])\s+", content):
        if len(buf) + len(s) > 350 and buf:
            out.append({"text": buf.strip(), "speaker": role, "timestamp": ts})
            buf = s
        else:
            buf = (buf + " " + s).strip()
    if buf:
        out.append({"text": buf.strip(), "speaker": role, "timestamp": ts})
    return out


def run_locomo(stored: Path, workers: int, limit: int | None, convs_path: Path) -> dict:
    t0 = time.time()
    rows = json.loads((stored / "qwen_dcm_locomo.json").read_text())["per_question"]
    if limit:
        rows = rows[:limit]
    convos = json.loads(convs_path.read_text())
    flat_by_conv = {}
    need = {r["conv_id"] for r in rows}
    for ci, conv in enumerate(convos):
        cid = conv.get("sample_id", f"conv_{ci}")
        if cid not in need:
            continue
        cdict = conv["conversation"]
        nums = sorted(int(m.group(1)) for k in cdict if (m := re.fullmatch(r"session_(\d+)", k)))
        items = []
        for sn in nums:
            ts = cdict.get(f"session_{sn}_date_time", f"session_{sn}")
            for turn in cdict.get(f"session_{sn}", []):
                txt = (turn.get("text") or "").strip()
                if txt:
                    items.append({"text": txt, "speaker": turn.get("speaker", ""), "timestamp": ts})
        flat_by_conv[cid] = _make_store(items)
    print(f"  [rawrag/LoCoMo] built {len(flat_by_conv)} {STORE_MODE} stores ({time.time()-t0:.0f}s)", flush=True)

    def one(r: dict) -> dict:
        q, gold = r["question"], r["gold"]
        ret = _read(flat_by_conv[r["conv_id"]], q)
        rr = D._llm_chat(D.MEMORY_READER_SYSTEM, f"RETRIEVED MEMORY:\n{D._format_mem_context(ret)}\n\nQUESTION:\n{q}", max_tokens=128)
        pred = rr["text"]
        ab = D._is_abstention(pred)
        if r["is_adversarial"]:
            f1 = em = 1.0 if ab else 0.0
            j = 1 if ab else 0
        else:
            f1, em, j = D.dcm_token_f1(pred, gold), D.dcm_em(pred, gold), D._qwen_judge(q, gold, pred)
        return {"conv_id": r["conv_id"], "category": r["category"], "question": q, "gold": gold, "is_adversarial": r["is_adversarial"],
                "rag_pred": pred, "rag_abstained": ab, "rag_token_f1": round(100 * f1, 2), "rag_em": round(100 * em, 2),
                "rag_judge_self_qwen": j, "rag_input_tokens": rr["input_tokens"], "rag_latency_s": rr["latency_s"],
                "n_superseded_in_ctx": sum(1 for e in ret if not e.get("active", True))}

    recs = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        for i, rec in enumerate(ex.map(one, rows), 1):
            recs.append(rec)
            if i % 50 == 0 or i == len(rows):
                print(f"  [rawrag/LoCoMo] {i}/{len(rows)} ({time.time()-t0:.0f}s)", flush=True)
    return {"n": len(recs), "per_question": recs}


def run_lme(stored: Path, workers: int, limit: int | None) -> dict:
    from huggingface_hub import hf_hub_download
    t0 = time.time()
    rows = json.loads((stored / "qwen_dcm_longmemeval.json").read_text())["per_question"]
    if limit:
        rows = rows[:limit]
    path = hf_hub_download("xiaowu0162/longmemeval-cleaned", "longmemeval_s_cleaned.json", repo_type="dataset")
    by_id = {r["question_id"]: r for r in json.loads(Path(path).read_text())}

    def one(sr: dict) -> dict:
        row = by_id[sr["question_id"]]
        q, gold = row["question"], str(row["answer"])
        dates, sessions = row.get("haystack_dates") or [], row.get("haystack_sessions") or []
        items = []
        for si, sess in enumerate(sessions):
            ts = dates[si] if si < len(dates) else f"session_{si+1}"
            for turn in sess:
                content = (turn.get("content") or "").strip()
                if content:
                    items += _chunks(content, turn.get("role", "user"), ts)
        ret = _read(_make_store(items), q)
        qd = row.get("question_date", "")
        um = (f"CURRENT DATE: {qd}\n\n" if qd else "") + f"RETRIEVED MEMORY:\n{D._format_mem_context(ret)}\n\nQUESTION:\n{q}"
        rr = D._llm_chat(D.MEMORY_READER_SYSTEM, um, max_tokens=160)
        pred = rr["text"]
        return {"question_id": sr["question_id"], "question_type": sr["question_type"], "question": q, "gold": gold, "rag_pred": pred,
                "rag_token_f1": round(100 * D.dcm_token_f1(pred, gold), 2), "rag_judge_self_qwen": D._qwen_judge(q, gold, pred),
                "rag_input_tokens": rr["input_tokens"], "rag_latency_s": rr["latency_s"], "n_chunks": len(items),
                "n_superseded_in_ctx": sum(1 for e in ret if not e.get("active", True))}

    recs = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        for i, rec in enumerate(ex.map(one, rows), 1):
            recs.append(rec)
            if i % 10 == 0 or i == len(rows):
                print(f"  [rawrag/LongMemEval] {i}/{len(rows)} ({time.time()-t0:.0f}s)", flush=True)
    return {"n": len(recs), "per_question": recs}


def main():
    global _ce, _ce_lock, STORE_MODE
    import threading
    from sentence_transformers import CrossEncoder
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--model", default="Qwen/Qwen3.8-27B")
    ap.add_argument("--encoder-device", default="cpu")
    ap.add_argument("--stored", default="/content/stored", help="directory holding the stored qwen_dcm_locomo.json / qwen_dcm_longmemeval.json")
    ap.add_argument("--locomo-json", default="", help="locomo10.json (downloaded from the public LoCoMo repository when empty)")
    ap.add_argument("--outdir", default="/content/results_v3")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0, help="smoke test: first N stored items of each benchmark")
    ap.add_argument("--only", choices=["locomo", "longmemeval"], default=None)
    ap.add_argument("--store", choices=["flat", "dcm_overlay"], default="flat")
    ap.add_argument("--out-name", default="v3_rawrag_lite.json")
    a = ap.parse_args()
    outdir, stored = Path(a.outdir), Path(a.stored)
    STORE_MODE = a.store
    outdir.mkdir(parents=True, exist_ok=True)
    D.init_models(a.base_url, a.model, encoder_device=a.encoder_device)
    _ce = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2", device=a.encoder_device)
    _ce_lock = threading.Lock()
    out = {"model": D._vllm_model, "n_cand": N_CAND, "top_k": TOP_K, "reranker": "cross-encoder/ms-marco-MiniLM-L-6-v2", "store": STORE_MODE}
    if a.only in (None, "locomo"):
        lp = Path(a.locomo_json) if a.locomo_json else outdir / "locomo10.json"
        if not lp.exists():
            import requests
            resp = requests.get("https://raw.githubusercontent.com/snap-research/locomo/main/data/locomo10.json", timeout=60)
            resp.raise_for_status()
            lp.write_bytes(resp.content)
        out["locomo"] = run_locomo(stored, a.workers, a.limit or None, lp)
        (outdir / a.out_name).write_text(json.dumps(out, indent=1))      # persist LoCoMo before the larger LongMemEval part starts
    if a.only in (None, "longmemeval"):
        try:
            out["longmemeval"] = run_lme(stored, a.workers, a.limit or None)
        except Exception as e:                                                      # noqa: BLE001  (a missing dataset must not discard the LoCoMo result)
            import traceback
            traceback.print_exc()
            out["longmemeval_error"] = f"{type(e).__name__}: {str(e)[:300]}"
    (outdir / a.out_name).write_text(json.dumps(out, indent=1))
    print("\n[RAWRAG-LITE COMPLETE]")


if __name__ == "__main__":
    main()
