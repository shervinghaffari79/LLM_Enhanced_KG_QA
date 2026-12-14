"""
Colab GPU (vLLM) DCM Persistent Memory re-evaluation and ablation suite
using Qwen/Qwen3.8-27B as reader (plus cross-family independent judge support).

Addresses:
  - R2 Maj #7 & R4 Spec #3: Explicit write-path routing of preference AND
    non-preference conversational facts (events, identities, attribute updates).
  - R2 Maj #8: Reproducible LoCoMo + LongMemEval-S evaluation with raw JSON
    predictions ready for independent cross-family judging + Cohen's kappa.
  - R2 Maj #9 & R4 Spec #2: 4-arm FactConsolidation ablation
    (Flat-RAG vs Dedup-only vs Supersession-only vs Full DCM), measuring:
      * SubEM, Token-F1, Judge J
      * Conflict detection Precision / Recall / F1
      * Correct update rate & False-forgetting rate (on coexisting facts)
      * Historical-state recovery accuracy (via superseded_by audit trail)
      * Active retrievable entries, Total persistent entries (active+inactive),
        serialized store footprint (KB), and retrieval-context tokens.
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
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import requests
from huggingface_hub import hf_hub_download
from openai import OpenAI
from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "Agentic_Memory" / "thesis_eval"))

from memory.cylinders import DualCylinderMemory, LAYERS
from memory.canonicalizer import Canonicalizer, _NEG_CUES
from evaluators.metrics import token_f1 as dcm_token_f1, exact_match as dcm_em

# ---------------------------------------------------------------------------
# Models & Thread Locks
# ---------------------------------------------------------------------------
_vllm_client: OpenAI | None = None
_vllm_model: str = "Qwen/Qwen3.8-27B"
_encoder: SentenceTransformer | None = None
_enc_lock = threading.Lock()

# v3 read-path fix: cross-encoder re-ranking (same model as bench/v3/rawrag_lite.py), loaded lazily on the encoder's device.
RERANKER_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"
_ce_model = None
_ce_lock = threading.Lock()


def _ce_scores(query: str, texts: list[str]):
    global _ce_model
    with _ce_lock:
        if _ce_model is None:
            from sentence_transformers import CrossEncoder
            dev = str(getattr(_encoder, "device", "cpu")) if _encoder is not None else "cpu"
            _ce_model = CrossEncoder(RERANKER_NAME, device=dev)
        return _ce_model.predict([(query, t) for t in texts], show_progress_bar=False)


def init_models(base_url: str, model: str, encoder_device: str = "cpu"):
    global _vllm_client, _vllm_model, _encoder
    _vllm_model = model
    _vllm_client = OpenAI(base_url=base_url, api_key="EMPTY", timeout=180.0, max_retries=3)
    _encoder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device=encoder_device)


def _llm_chat(system: str, user: str, max_tokens: int = 128) -> dict:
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
        text = (resp.choices[0].message.content or "").strip()
        text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
        usage = resp.usage
        return {
            "text": text,
            "input_tokens": getattr(usage, "prompt_tokens", 0) or 0,
            "output_tokens": getattr(usage, "completion_tokens", 0) or 0,
            "latency_s": round(time.time() - t0, 3),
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


# ---------------------------------------------------------------------------
# Fast vectorized DualCylinderMemory wrapper with configurable ablation modes
# ---------------------------------------------------------------------------
# Single-valued attribute patterns for deterministic write-time slot detection
_ATTR_PATTERNS: list[tuple[str, re.Pattern]] = [
    ("residence", re.compile(r"\b(live[sd]? in|moved to|relocated to|reside[sd]? in|address is|based in)\b", re.I)),
    ("employer",  re.compile(r"\b(work[sd]? (?:at|for)|employed (?:at|by)|joined|new job at|hired by)\b", re.I)),
    ("role",      re.compile(r"\b(job title is|promoted to|works as a|role is|position is|became a)\b", re.I)),
    ("diet",      re.compile(r"\b(diet is|switched to a|became (?:vegan|vegetarian|pescatarian)|now (?:vegan|vegetarian))\b", re.I)),
    ("phone",     re.compile(r"\b(phone number is|switched to|new phone is)\b", re.I)),
    ("car",       re.compile(r"\b(drives? a|bought a new car|replaced .* car with)\b", re.I)),
    ("pet",       re.compile(r"\b(pet(?:'s)? name is|adopted a|dog(?:'s)? name is|cat(?:'s)? name is)\b", re.I)),
    ("language",  re.compile(r"\b(primary language is|switched (?:coding |programming )?language to)\b", re.I)),
]

_ABSTRACT_CUES = re.compile(r"\b(always|in general|overall|values?|believes?|philosophy|long-term goal|career goal|prefer[sd]? .* style)\b", re.I)
_INTERMEDIATE_CUES = re.compile(r"\b(usually|often|habit|routine|genre|every week|prefers? to|avoids?|pattern)\b", re.I)


def classify_utterance(text: str, canon: Canonicalizer, explicit_attr: str | None = None) -> tuple[str, str, str | None]:
    """
    Deterministic write-time router mapping any raw statement (preference OR
    neutral biographical/episodic fact) to (cylinder_type, layer, attribute).

    - Cylinder: polarity == -1 (negation/rejection cues) -> "dispreference",
      else -> "preference" (affirmative/preference cylinder, which also stores
      affirmative non-preference facts, identities, and events).
    - Layer: "abstract" (general goals/dispositions), "intermediate" (habits/
      patterns/attribute slots), or "concrete" (specific events/entities/dates).
    - Attribute: single-valued slot name if matched (enabling knowledge update
      supersession), else None (additive fact).
    """
    pol = canon.polarity(text)
    cyl = "dispreference" if pol == -1 else "preference"
    attr = explicit_attr
    if attr is None:
        for slot, pat in _ATTR_PATTERNS:
            if pat.search(text):
                attr = slot
                break
    if _ABSTRACT_CUES.search(text):
        layer = "abstract"
    elif attr is not None or _INTERMEDIATE_CUES.search(text):
        layer = "intermediate"
    else:
        layer = "concrete"
    return cyl, layer, attr


_NUMWORDS = ("first|second|third|fourth|fifth|sixth|seventh|eighth|ninth|tenth|one|two|three|four|five|six|seven|eight|nine|ten|"
             "once|twice|last|next|previous|new|old")
_NUM_RE = re.compile(r"\d+|\b(?:" + _NUMWORDS + r")\b")


def _num_sig(t: str) -> list[str]:
    """Numbers / ordinals / counters in a fact; two facts with different signatures are never merged by the dedup guard."""
    return sorted(_NUM_RE.findall(t.lower()))


class FastDCMStore:
    """
    Exact implementation of DualCylinderMemory + Canonicalizer with cached
    unit-normalized embeddings for fast ingestion & ablation toggles:
      - enable_dedup:       merge semantically identical facts (cos >= dedup_thr)
      - enable_supersession: retire conflicting facts (attribute update or
                             opposite polarity on same subject, overlap >= conflict_thr)
    """

    def __init__(
        self,
        enable_dedup: bool = True,
        enable_supersession: bool = True,
        dedup_threshold: float = 0.85,
        conflict_threshold: float = 0.60,
        pair_scorer=None,
        dedup_guard: bool = False,
        single_cylinder: bool = False,   # ablation: no polarity-separated cylinders (everything in "preference")
        single_layer: bool = False,      # ablation: no abstraction layers (everything in "concrete")
        cross_layer: bool = False,       # ablation: unrestricted semantic links (dedup/conflict compare across layers)
        pair_threshold: float = 0.5,
        pair_cand_cos: float = 0.25,
        pair_topn: int = 3,
    ):
        # pair_scorer(new_text, [old_text,...]) -> [P(new supersedes old)]. When given, it REPLACES the regex-attribute and
        # polarity-overlap supersession rules (learned conflict detector; see bench/learned_conflict_router.py).
        self.pair_scorer = pair_scorer
        # dedup_guard: only merge when the two facts carry the same numbers (ids, dates, counters). Prevents collapsing
        # distinct templated facts such as "session number 120 ... milestone 3" vs "session number 121 ... milestone 4".
        self.dedup_guard = dedup_guard
        self.single_cylinder, self.single_layer, self.cross_layer = single_cylinder, single_layer, cross_layer
        self.pair_threshold = pair_threshold
        self.pair_cand_cos = pair_cand_cos
        self.pair_topn = pair_topn
        self.enable_dedup = enable_dedup
        self.enable_supersession = enable_supersession
        self.canon = Canonicalizer(
            dedup_threshold=dedup_threshold,
            conflict_threshold=conflict_threshold,
        )
        self.mem = DualCylinderMemory(canonicalizer=self.canon)
        self._emb_by_id: dict[int, np.ndarray] = {}
        self.write_log: list[dict] = []

    def batch_ingest(self, items: list[dict]) -> dict:
        """
        Ingest a sequence of {text, timestamp?, speaker?, attribute?, gt_type?}
        through the write path. Batch-encodes normalized texts once for speed.
        """
        norm_texts = [self.canon.normalize(it["text"]) for it in items]
        non_empty_idx = [i for i, t in enumerate(norm_texts) if t]
        embs = {}
        if non_empty_idx:
            with _enc_lock:
                vecs = np.asarray(
                    _encoder.encode([norm_texts[i] for i in non_empty_idx], batch_size=256, show_progress_bar=False),
                    dtype=np.float32,
                )
            norms = np.linalg.norm(vecs, axis=1, keepdims=True) + 1e-9
            vecs = vecs / norms
            for k, orig_i in enumerate(non_empty_idx):
                embs[orig_i] = vecs[k]

        n_dedup = 0
        n_superseded = 0
        n_added = 0
        dim = next(iter(embs.values())).shape[0] if embs else 384
        # Pre-allocated contiguous embedding buffers per (cyl, layer) to avoid O(N^2) np.stack
        buf_vecs: dict[tuple[str, str], np.ndarray] = {}
        buf_ents: dict[tuple[str, str], list] = {}
        buf_cnt: dict[tuple[str, str], int] = {}
        # Precompute subject tokens + polarity per entry to speed up conflict check
        subj_cache: dict[int, tuple[set[str], int]] = {}

        for i, it in enumerate(items):
            raw = it["text"]
            norm = norm_texts[i]
            if not norm:
                continue
            self.mem.raw_writes += 1
            vec = embs[i]
            cyl_name, layer, attr = classify_utterance(raw, self.canon, explicit_attr=it.get("attribute"))
            if self.single_cylinder:
                cyl_name = "preference"
            if self.single_layer:
                layer = "concrete"
            scan_layers = LAYERS if self.cross_layer else (layer,)
            target = self.mem.cylinder(cyl_name)
            other = self.mem.dispreference if cyl_name == "preference" else self.mem.preference
            key = (cyl_name, "*" if self.cross_layer else layer)
            norm_pol = self.canon.polarity(norm)

            # 1. Deduplication check within same cylinder & layer (vectorized O(N) dot product)
            if self.enable_dedup and buf_cnt.get(key, 0) > 0:
                cnt = buf_cnt[key]
                sims = buf_vecs[key][:cnt] @ vec
                best_j = int(np.argmax(sims))
                best_sim = float(sims[best_j])
                if best_sim >= self.canon.dedup_threshold:
                    best_e = buf_ents[key][best_j]
                    if (best_e.active and norm_pol == subj_cache[best_e.entry_id][1]
                            and (not self.dedup_guard or _num_sig(best_e.content) == _num_sig(norm))):
                        best_e.support += 1
                        best_e.metadata["last_raw"] = raw
                        if it.get("timestamp"):
                            best_e.metadata["last_timestamp"] = it["timestamp"]
                        n_dedup += 1
                        self.write_log.append({
                            "idx": i, "action": "consolidated", "entry_id": best_e.entry_id,
                            "superseded": [], "gt_type": it.get("gt_type"),
                            "merged_into_text": best_e.content, "sim": round(best_sim, 4),
                        })
                        continue

            # 2. Conflict / attribute-update supersession across cylinders on same layer
            superseded: list[int] = []
            sa = self.canon.subject_tokens(norm)
            stale_layers: dict[int, str] = {}
            if self.enable_supersession and self.pair_scorer is not None:
                sp = (it.get("speaker") or "").lower()
                cands = []
                for cyl in (self.mem.preference, self.mem.dispreference):
                    for lyr in LAYERS:
                        for e in cyl.layers[lyr]:
                            if not e.active or e.content == norm:
                                continue
                            if sp and (e.metadata.get("speaker") or "").lower() != sp:
                                continue
                            ev = self._emb_by_id.get(e.entry_id)
                            if ev is None:
                                continue
                            c = float(ev @ vec)
                            if c >= self.pair_cand_cos:
                                cands.append((c, e, lyr))
                cands.sort(key=lambda x: -x[0])
                cands = cands[: self.pair_topn]
                if cands:
                    probs = self.pair_scorer(raw, [e.metadata.get("last_raw", e.content) for _, e, _ in cands])
                    for (c, e, lyr), p in zip(cands, probs):
                        if p >= self.pair_threshold:
                            e.active = False
                            superseded.append(e.entry_id)
                            stale_layers[e.entry_id] = lyr
            elif self.enable_supersession:
                sp = (it.get("speaker") or "").lower()
                if attr:
                    for cyl in (self.mem.preference, self.mem.dispreference):
                        for e in (x for ly in scan_layers for x in cyl.read(ly)):
                            if (
                                e.metadata.get("attribute") == attr
                                and (e.metadata.get("speaker") or "").lower() == sp
                                and e.content != norm
                            ):
                                e.active = False
                                superseded.append(e.entry_id)
                if sa:
                    # Only opposite polarity can conflict: check opposite cylinder (or same if mixed cues)
                    for cyl in (other, target):
                        for e in (x for ly in scan_layers for x in cyl.read(ly)):
                            if not e.active:
                                continue
                            if sp and (e.metadata.get("speaker") or "").lower() != sp:
                                continue
                            sb, e_pol = subj_cache[e.entry_id]
                            if e_pol == norm_pol or not sb:
                                continue
                            overlap = len(sa & sb) / min(len(sa), len(sb))
                            if overlap >= self.canon.conflict_threshold:
                                e.active = False
                                superseded.append(e.entry_id)

            meta = {"last_raw": raw}
            if attr:
                meta["attribute"] = attr
            if it.get("timestamp"):
                meta["timestamp"] = it["timestamp"]
            if it.get("speaker"):
                meta["speaker"] = it["speaker"]
            entry = target.write(layer, norm, **meta)
            self._emb_by_id[entry.entry_id] = vec
            subj_cache[entry.entry_id] = (sa, norm_pol)

            if key not in buf_vecs:
                buf_vecs[key] = np.empty((max(len(items), 64), dim), dtype=np.float32)
                buf_ents[key] = []
                buf_cnt[key] = 0
            c_idx = buf_cnt[key]
            buf_vecs[key][c_idx] = vec
            buf_ents[key].append(entry)
            buf_cnt[key] = c_idx + 1

            for sid in superseded:
                for ly in ([stale_layers[sid]] if sid in stale_layers else (LAYERS if self.cross_layer else [layer])):
                    self.mem._mark_superseded(ly, sid, entry.entry_id)

            if superseded:
                n_superseded += 1
                act = "superseded"
            else:
                n_added += 1
                act = "added"
            self.write_log.append({
                "idx": i, "action": act, "entry_id": entry.entry_id,
                "superseded": superseded, "gt_type": it.get("gt_type"),
            })

        ss = self.mem.store_size()
        serialized_kb = round(len(json.dumps(self.mem.as_dict()).encode("utf-8")) / 1024.0, 2)
        active_text_tokens = sum(
            int(len(e.content.split()) * 1.3)
            for cyl in (self.mem.preference, self.mem.dispreference)
            for e in cyl.read_all(include_inactive=False)
        )
        total_text_tokens = sum(
            int(len(e.content.split()) * 1.3)
            for cyl in (self.mem.preference, self.mem.dispreference)
            for e in cyl.read_all(include_inactive=True)
        )
        return {
            "raw_writes": ss["raw"],
            "active_canonical": ss["canonical"],
            "inactive_superseded": ss["forgotten"],
            "total_stored_entries": ss["canonical"] + ss["forgotten"],
            "active_reduction_pct": round(100 * (1 - ss["canonical"] / max(ss["raw"], 1)), 1),
            "total_entry_reduction_pct": round(100 * (1 - (ss["canonical"] + ss["forgotten"]) / max(ss["raw"], 1)), 1),
            "n_dedup": n_dedup,
            "n_superseded_writes": n_superseded,
            "n_added": n_added,
            "serialized_kb": serialized_kb,
            "active_store_est_tokens": active_text_tokens,
            "total_store_est_tokens": total_text_tokens,
        }

    def retrieve(self, query: str, top_k: int = 20, include_inactive: bool = False) -> list[dict]:
        entries = []
        for cyl in (self.mem.preference, self.mem.dispreference):
            entries.extend(cyl.read_all(include_inactive=include_inactive))
        if not entries:
            return []
        with _enc_lock:
            q_vec = np.asarray(_encoder.encode([query], show_progress_bar=False)[0], dtype=np.float32)
        q_vec = q_vec / (np.linalg.norm(q_vec) + 1e-9)
        mat = np.stack([self._emb_by_id[e.entry_id] for e in entries])
        sims = mat @ q_vec
        order = np.argsort(-sims)[:top_k]
        out = []
        for idx in order:
            e = entries[int(idx)]
            d = e.as_dict()
            d["similarity"] = round(float(sims[int(idx)]), 4)
            out.append(d)
        return out


    def retrieve_overlay(self, query: str, top_k: int = 20, n_cand: int = 60, max_inactive: int | None = None,
                         scorer=None) -> list[dict]:
        """
        v3 read-path fix ("lossless overlay"): superseded entries are NOT hidden; they stay retrievable and are shown to the
        reader tagged [HISTORICAL/SUPERSEDED] by `_format_mem_context`.  Dense top-`n_cand` over all entries, re-ranked by a
        cross-encoder, then the top `top_k` are kept with at most `max_inactive` superseded entries (None = no cap,
        0 = active entries only, i.e. the hiding read path + re-ranking).  No oracle "historical question" flag is used.
        """
        cand = self.retrieve(query, top_k=n_cand, include_inactive=(max_inactive != 0))
        if max_inactive:   # a cap must never leave the context short: add the dense top-n_cand ACTIVE entries as well
            seen = {c["entry_id"] for c in cand}
            cand += [c for c in self.retrieve(query, top_k=n_cand, include_inactive=False) if c["entry_id"] not in seen]
        if not cand:
            return []
        sc = np.asarray((scorer or _ce_scores)(query, [(c.get("metadata", {}).get("last_raw") or c["content"]) for c in cand]),
                        dtype=np.float64)
        out, n_in = [], 0
        for i in np.argsort(-sc):
            c = cand[int(i)]
            if not c.get("active", True):
                if max_inactive is not None and n_in >= max_inactive:
                    continue
                n_in += 1
            out.append({**c, "rerank_score": round(float(sc[int(i)]), 4)})
            if len(out) >= top_k:
                break
        return out

    def retrieve_history_aware(self, query: str, top_k: int = 20, chain_from: int = 3, n_hist: int = 3) -> list[dict]:
        """
        Read-time history tagging WITHOUT an oracle "this is a historical question" flag.
        1) top_k ACTIVE entries by similarity (the normal current-state answer set);
        2) for the `chain_from` best active hits, append the entries they superseded (transitively), so the
           previous value of the same slot is always reachable from the current one;
        3) append the `n_hist` most similar INACTIVE entries overall (catches questions that name the old value).
        Appended entries keep active=False, so `_format_mem_context` tags them [HISTORICAL/SUPERSEDED].
        Adds at most chain_from*3 + n_hist entries on top of top_k; never removes an active entry.
        """
        base = self.retrieve(query, top_k=top_k, include_inactive=False)
        all_entries = []
        for cyl in (self.mem.preference, self.mem.dispreference):
            all_entries.extend(cyl.read_all(include_inactive=True))
        by_winner: dict[int, list] = {}
        for e in all_entries:
            if (not e.active) and e.superseded_by is not None:
                by_winner.setdefault(e.superseded_by, []).append(e)
        seen = {r["entry_id"] for r in base}
        extra: list = []
        for r in base[:chain_from]:
            frontier = [r["entry_id"]]
            for _ in range(3):
                nxt = []
                for wid in frontier:
                    for e in by_winner.get(wid, []):
                        if e.entry_id not in seen:
                            seen.add(e.entry_id)
                            extra.append(e)
                            nxt.append(e.entry_id)
                frontier = nxt
        inactive = [e for e in all_entries if not e.active and e.entry_id not in seen]
        if inactive and n_hist > 0:
            with _enc_lock:
                q_vec = np.asarray(_encoder.encode([query], show_progress_bar=False)[0], dtype=np.float32)
            q_vec = q_vec / (np.linalg.norm(q_vec) + 1e-9)
            sims = np.stack([self._emb_by_id[e.entry_id] for e in inactive]) @ q_vec
            for idx in np.argsort(-sims)[:n_hist]:
                extra.append(inactive[int(idx)])
        out = list(base)
        for e in extra:
            d = e.as_dict()
            d["similarity"] = None
            out.append(d)
        return out


# ---------------------------------------------------------------------------
# Reader & Self-Judge Prompts
# ---------------------------------------------------------------------------
MEMORY_READER_SYSTEM = """You answer a question about past conversations using ONLY the retrieved memory entries below.
Rules:
1. Give a concise, direct answer (a short phrase, name, date, or fact).
2. If the retrieved memory does NOT contain enough information to answer, reply exactly: I don't know.
3. Pay attention to timestamps and updated facts: prefer the most recent state unless the question asks about the past."""

SELF_JUDGE_SYSTEM = """You are a strict grading assistant. Given a question, a gold reference answer, and a model's predicted answer, decide whether the predicted answer is semantically correct with respect to the gold answer.
Reply with ONLY one word: CORRECT or INCORRECT."""


def _format_mem_context(retrieved: list[dict], max_words: int = 2200) -> str:
    lines = []
    words = 0
    for i, r in enumerate(retrieved, 1):
        # a dedup merge replaces the shown text by the NEWEST raw write; show that write's time too (v3 fix: the first write's
        # timestamp was shown next to the newest text)
        ts = r.get("metadata", {}).get("last_timestamp") or r.get("metadata", {}).get("timestamp", "")
        sp = r.get("metadata", {}).get("speaker", "")
        status = "" if r.get("active", True) else "[HISTORICAL/SUPERSEDED] "
        prefix = " ".join(p for p in [f"[{ts}]" if ts else "", f"{sp}:" if sp else ""] if p)
        raw = r.get("metadata", {}).get("last_raw") or r["content"]
        line = f"[{i}] {status}({r['cylinder_type']}/{r['layer']}) {prefix} {raw}".strip()
        w = len(line.split())
        if words + w > max_words and lines:
            break
        lines.append(line)
        words += w
    return "\n".join(lines)


def _is_abstention(text: str) -> bool:
    t = text.lower().strip()
    cues = (
        "i don't know", "i do not know", "not mentioned", "no information",
        "cannot be determined", "unknown", "no memory", "not provided",
        "doesn't mention", "does not mention", "unanswerable", "not enough information",
    )
    return (not t) or any(c in t for c in cues)


def _qwen_judge(question: str, gold: str, pred: str) -> int:
    user = f"Question: {question}\nGold answer: {gold}\nPredicted answer: {pred}\nVerdict:"
    r = _llm_chat(SELF_JUDGE_SYSTEM, user, max_tokens=8)
    txt = r["text"].upper()
    return 1 if ("CORRECT" in txt and "INCORRECT" not in txt) else 0


# ---------------------------------------------------------------------------
# Part 6A: Stratified LoCoMo Evaluation (real locomo10.json)
# ---------------------------------------------------------------------------
LOCOMO_CAT_MAP = {1: "multi_hop", 2: "temporal", 3: "open_domain", 4: "single_hop", 5: "adversarial"}


def run_locomo(outdir: Path, n_ans: int = 300, n_adv: int = 100, workers: int = 12):
    print(f"\n=== PART 6A: Stratified LoCoMo Evaluation (n_ans={n_ans}, n_adv={n_adv}) ===")
    t0 = time.time()
    url = "https://raw.githubusercontent.com/snap-research/locomo/main/data/locomo10.json"
    local_cache = outdir / "locomo10.json"
    if not local_cache.exists():
        resp = requests.get(url, timeout=60)
        resp.raise_for_status()
        local_cache.write_bytes(resp.content)
    convos = json.loads(local_cache.read_text())
    print(f"  Loaded {len(convos)} LoCoMo conversations.")

    # Ingest each conversation into BOTH Full DCM and Flat store for direct comparison
    stores_dcm = {}
    stores_flat = {}
    store_stats = {}
    qa_pool_by_cat = defaultdict(list)

    for ci, conv in enumerate(convos):
        cid = conv.get("sample_id", f"conv_{ci}")
        # Extract chronological dialogue turns
        cdict = conv["conversation"]
        session_nums = sorted(
            int(m.group(1))
            for k in cdict.keys()
            if (m := re.fullmatch(r"session_(\d+)", k))
        )
        items = []
        for snum in session_nums:
            ts = cdict.get(f"session_{snum}_date_time", f"session_{snum}")
            for turn in cdict.get(f"session_{snum}", []):
                txt = (turn.get("text") or "").strip()
                if txt:
                    items.append({
                        "text": txt,
                        "speaker": turn.get("speaker", ""),
                        "timestamp": ts,
                    })
        dcm = FastDCMStore(enable_dedup=True, enable_supersession=True)
        flat = FastDCMStore(enable_dedup=False, enable_supersession=False)
        st_dcm = dcm.batch_ingest(items)
        st_flat = flat.batch_ingest(items)
        stores_dcm[cid] = dcm
        stores_flat[cid] = flat
        store_stats[cid] = {"dcm": st_dcm, "flat": st_flat}

        for qa in conv.get("qa", []):
            cat_id = qa.get("category")
            cat_name = LOCOMO_CAT_MAP.get(cat_id, str(cat_id))
            ans = qa.get("answer")
            if ans is None and cat_name == "adversarial":
                ans = qa.get("adversarial_answer", "")
            qa_pool_by_cat[cat_name].append({
                "conv_id": cid,
                "category": cat_name,
                "question": qa["question"],
                "gold": str(ans) if ans is not None else "",
                "is_adversarial": cat_name == "adversarial",
            })

    # Stratified sample across the 4 answerable categories + adversarial
    rng = random.Random(13)
    selected = []
    ans_cats = ["single_hop", "temporal", "multi_hop", "open_domain"]
    total_ans_avail = sum(len(qa_pool_by_cat[c]) for c in ans_cats)
    for c in ans_cats:
        pool = list(qa_pool_by_cat[c])
        rng.shuffle(pool)
        k = max(25, round(n_ans * len(pool) / max(total_ans_avail, 1)))
        selected.extend(pool[:min(k, len(pool))])
    adv_pool = list(qa_pool_by_cat["adversarial"])
    rng.shuffle(adv_pool)
    selected.extend(adv_pool[:min(n_adv, len(adv_pool))])
    print(f"  Selected {len(selected)} LoCoMo QA items: {Counter(x['category'] for x in selected)}")

    def eval_item(item):
        cid = item["conv_id"]
        q = item["question"]
        gold = item["gold"]
        ret_dcm = stores_dcm[cid].retrieve(q, top_k=20)
        ctx_dcm = _format_mem_context(ret_dcm)
        r = _llm_chat(MEMORY_READER_SYSTEM, f"RETRIEVED MEMORY:\n{ctx_dcm}\n\nQUESTION:\n{q}", max_tokens=128)
        pred = r["text"]
        abstained = _is_abstention(pred)
        # AUDIT ADDITION: paired Flat-RAG arm (same reader, same top_k, same items).
        ret_flat = stores_flat[cid].retrieve(q, top_k=20)
        r_flat = _llm_chat(MEMORY_READER_SYSTEM, f"RETRIEVED MEMORY:\n{_format_mem_context(ret_flat)}\n\nQUESTION:\n{q}", max_tokens=128)
        pred_flat = r_flat["text"]
        abstained_flat = _is_abstention(pred_flat)
        if item["is_adversarial"]:
            f1_val = 1.0 if abstained else 0.0
            em_val = 1.0 if abstained else 0.0
            j_self = 1 if abstained else 0
            f1_flat, em_flat, j_flat = (1.0, 1.0, 1) if abstained_flat else (0.0, 0.0, 0)
        else:
            f1_val = dcm_token_f1(pred, gold)
            em_val = dcm_em(pred, gold)
            j_self = _qwen_judge(q, gold, pred)
            f1_flat = dcm_token_f1(pred_flat, gold)
            em_flat = dcm_em(pred_flat, gold)
            j_flat = _qwen_judge(q, gold, pred_flat)
        return {
            **item,
            "flat_pred": pred_flat,
            "flat_abstained": abstained_flat,
            "flat_token_f1": round(100 * f1_flat, 2),
            "flat_em": round(100 * em_flat, 2),
            "flat_judge_self_qwen": j_flat,
            "pred": pred,
            "abstained": abstained,
            "token_f1": round(100 * f1_val, 2),
            "em": round(100 * em_val, 2),
            "judge_self_qwen": j_self,
            "input_tokens": r["input_tokens"],
            "latency_s": r["latency_s"],
            "n_retrieved": len(ret_dcm),
        }

    records = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        for i, rec in enumerate(ex.map(eval_item, selected), 1):
            records.append(rec)
            if i % 100 == 0 or i == len(selected):
                print(f"  [LoCoMo] {i}/{len(selected)} ({time.time()-t0:.1f}s)")

    by_cat = {}
    for c in ans_cats + ["adversarial"]:
        sub = [r for r in records if r["category"] == c]
        if sub:
            by_cat[c] = {
                "n": len(sub),
                "token_f1": round(statistics.mean(r["token_f1"] for r in sub), 2),
                "em": round(statistics.mean(r["em"] for r in sub), 2),
                "judge_self_qwen": round(100 * statistics.mean(r["judge_self_qwen"] for r in sub), 2),
                "abstention_rate": round(100 * statistics.mean(int(r["abstained"]) for r in sub), 2),
                "flat_token_f1": round(statistics.mean(r["flat_token_f1"] for r in sub), 2),
                "flat_em": round(statistics.mean(r["flat_em"] for r in sub), 2),
                "flat_judge_self_qwen": round(100 * statistics.mean(r["flat_judge_self_qwen"] for r in sub), 2),
            }
    ans_recs = [r for r in records if not r["is_adversarial"]]
    overall_ans = {
        "n": len(ans_recs),
        "token_f1": round(statistics.mean(r["token_f1"] for r in ans_recs), 2),
        "em": round(statistics.mean(r["em"] for r in ans_recs), 2),
        "judge_self_qwen": round(100 * statistics.mean(r["judge_self_qwen"] for r in ans_recs), 2),
        "flat_token_f1": round(statistics.mean(r["flat_token_f1"] for r in ans_recs), 2),
        "flat_em": round(statistics.mean(r["flat_em"] for r in ans_recs), 2),
        "flat_judge_self_qwen": round(100 * statistics.mean(r["flat_judge_self_qwen"] for r in ans_recs), 2),
    }
    agg_store = {
        "total_raw_writes": sum(v["dcm"]["raw_writes"] for v in store_stats.values()),
        "total_active_canonical": sum(v["dcm"]["active_canonical"] for v in store_stats.values()),
        "total_inactive_superseded": sum(v["dcm"]["inactive_superseded"] for v in store_stats.values()),
        "total_stored_entries": sum(v["dcm"]["total_stored_entries"] for v in store_stats.values()),
        "avg_dcm_kb": round(statistics.mean(v["dcm"]["serialized_kb"] for v in store_stats.values()), 2),
        "avg_flat_kb": round(statistics.mean(v["flat"]["serialized_kb"] for v in store_stats.values()), 2),
    }
    out = {
        "model": _vllm_model,
        "overall_answerable": overall_ans,
        "by_category": by_cat,
        "store_stats_aggregate": agg_store,
        "store_stats_per_conv": store_stats,
        "per_question": records,
    }
    print("  [LoCoMo] SUMMARY:", json.dumps({"overall": overall_ans, "by_cat": by_cat, "store": agg_store}, indent=2))
    out_path = outdir / "qwen_dcm_locomo.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"[Saved] {out_path}")
    return out


# ---------------------------------------------------------------------------
# Part 6B: Stratified LongMemEval-S Evaluation (real xiaowu0162/longmemeval-cleaned)
# ---------------------------------------------------------------------------
def run_longmemeval(outdir: Path, n: int = 200, workers: int = 12):
    print(f"\n=== PART 6B: Stratified LongMemEval-S Evaluation (n={n}) ===")
    t0 = time.time()
    path = hf_hub_download("xiaowu0162/longmemeval-cleaned", "longmemeval_s_cleaned.json", repo_type="dataset")
    data_rows = json.loads(Path(path).read_text())
    print(f"  Loaded {len(data_rows)} LongMemEval-S instances.")

    by_type = defaultdict(list)
    for r in data_rows:
        by_type[r["question_type"]].append(r)

    rng = random.Random(13)
    selected = []
    for qt, pool in sorted(by_type.items()):
        p = list(pool)
        rng.shuffle(p)
        k = max(20, round(n * len(p) / len(data_rows)))
        selected.extend(p[:min(k, len(p))])
    print(f"  Selected {len(selected)} LongMemEval-S items: {Counter(x['question_type'] for x in selected)}")

    def eval_one(row):
        q = row["question"]
        gold = str(row["answer"])
        qt = row["question_type"]
        # Ingest session turns (user & assistant) into a fresh DCM store
        items = []
        dates = row.get("haystack_dates") or []
        sessions = row.get("haystack_sessions") or []
        for si, sess in enumerate(sessions):
            ts = dates[si] if si < len(dates) else f"session_{si+1}"
            for turn in sess:
                content = (turn.get("content") or "").strip()
                role = turn.get("role", "user")
                if not content:
                    continue
                # Split very long turns into sentence-level chunks (~200 chars) for sharper retrieval
                if len(content) > 400:
                    sents = re.split(r"(?<=[.!?])\s+", content)
                    buf = ""
                    for s in sents:
                        if len(buf) + len(s) > 350 and buf:
                            items.append({"text": buf.strip(), "speaker": role, "timestamp": ts})
                            buf = s
                        else:
                            buf = (buf + " " + s).strip()
                    if buf:
                        items.append({"text": buf.strip(), "speaker": role, "timestamp": ts})
                else:
                    items.append({"text": content, "speaker": role, "timestamp": ts})

        dcm = FastDCMStore(enable_dedup=True, enable_supersession=True)
        st = dcm.batch_ingest(items)
        # AUDIT ADDITION: paired Flat-RAG arm (no dedup, no supersession), same reader/top_k.
        flat = FastDCMStore(enable_dedup=False, enable_supersession=False)
        flat.batch_ingest(items)
        # Retrieve active entries (for temporal/update questions, also inspect top-20)
        ret = dcm.retrieve(q, top_k=20)
        ctx = _format_mem_context(ret)
        q_date = row.get("question_date", "")
        user_msg = f"CURRENT DATE: {q_date}\n\nRETRIEVED MEMORY:\n{ctx}\n\nQUESTION:\n{q}" if q_date else f"RETRIEVED MEMORY:\n{ctx}\n\nQUESTION:\n{q}"
        r = _llm_chat(MEMORY_READER_SYSTEM, user_msg, max_tokens=160)
        pred = r["text"]
        f1_val = dcm_token_f1(pred, gold)
        j_self = _qwen_judge(q, gold, pred)
        ret_f = flat.retrieve(q, top_k=20)
        ctx_f = _format_mem_context(ret_f)
        um_f = f"CURRENT DATE: {q_date}\n\nRETRIEVED MEMORY:\n{ctx_f}\n\nQUESTION:\n{q}" if q_date else f"RETRIEVED MEMORY:\n{ctx_f}\n\nQUESTION:\n{q}"
        r_f = _llm_chat(MEMORY_READER_SYSTEM, um_f, max_tokens=160)
        pred_f = r_f["text"]
        return {
            "flat_pred": pred_f,
            "flat_token_f1": round(100 * dcm_token_f1(pred_f, gold), 2),
            "flat_judge_self_qwen": _qwen_judge(q, gold, pred_f),
            "question_id": row.get("question_id"),
            "question_type": qt,
            "question": q,
            "gold": gold,
            "pred": pred,
            "token_f1": round(100 * f1_val, 2),
            "judge_self_qwen": j_self,
            "input_tokens": r["input_tokens"],
            "latency_s": r["latency_s"],
            "store_raw": st["raw_writes"],
            "store_active": st["active_canonical"],
            "store_inactive": st["inactive_superseded"],
        }

    records = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        for i, rec in enumerate(ex.map(eval_one, selected), 1):
            records.append(rec)
            if i % 10 == 0 or i == len(selected):
                print(f"  [LongMemEval-S] {i}/{len(selected)} ({time.time()-t0:.1f}s)", flush=True)

    by_qt = {}
    for qt in sorted(by_type.keys()):
        sub = [r for r in records if r["question_type"] == qt]
        if sub:
            by_qt[qt] = {
                "n": len(sub),
                "token_f1": round(statistics.mean(r["token_f1"] for r in sub), 2),
                "judge_self_qwen": round(100 * statistics.mean(r["judge_self_qwen"] for r in sub), 2),
                "flat_token_f1": round(statistics.mean(r["flat_token_f1"] for r in sub), 2),
                "flat_judge_self_qwen": round(100 * statistics.mean(r["flat_judge_self_qwen"] for r in sub), 2),
            }
    overall = {
        "n": len(records),
        "token_f1": round(statistics.mean(r["token_f1"] for r in records), 2),
        "judge_self_qwen": round(100 * statistics.mean(r["judge_self_qwen"] for r in records), 2),
        "flat_token_f1": round(statistics.mean(r["flat_token_f1"] for r in records), 2),
        "flat_judge_self_qwen": round(100 * statistics.mean(r["flat_judge_self_qwen"] for r in records), 2),
        "avg_raw_writes": round(statistics.mean(r["store_raw"] for r in records), 1),
        "avg_active_entries": round(statistics.mean(r["store_active"] for r in records), 1),
        "avg_inactive_entries": round(statistics.mean(r["store_inactive"] for r in records), 1),
    }
    out = {"model": _vllm_model, "overall": overall, "by_question_type": by_qt, "per_question": records}
    print("  [LongMemEval-S] SUMMARY:", json.dumps({"overall": overall, "by_qt": by_qt}, indent=2))
    out_path = outdir / "qwen_dcm_longmemeval.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"[Saved] {out_path}")
    return out


# ---------------------------------------------------------------------------
# Part 6C: Write-Time Canonicalization 4-Arm Ablation + Conflict & History Audit
# (Directly answers R2 Maj #9 & R4 Spec #2-#3!)
# ---------------------------------------------------------------------------
def _build_consolidation_benchmark(seed: int = 13) -> tuple[list[dict], list[dict]]:
    """
    Deterministic, fully reproducible write-time lifecycle benchmark with exact
    ground-truth annotations for:
      - 60 initial single-valued attribute facts (e.g., residence, employer, diet)
      - 40 restated/paraphrased duplicates (gt_type="duplicate")
      - 40 attribute updates superseding an earlier state (gt_type="update")
      - 25 polarity reversals (preference -> dispreference, gt_type="polarity_conflict")
      - 35 coexisting additive facts sharing topic words (gt_type="coexisting", MUST NOT supersede!)
      - 200 background distractor facts (gt_type="background")
    Total = 400 raw writes, plus 120 QA items:
      - 40 current-state single-hop update queries (SubEM)
      - 25 current-state polarity queries (SubEM)
      - 25 multi-hop cross-fact queries (combining updated entity attributes)
      - 30 historical-state recovery queries ("Where did X live BEFORE moving...?")
    """
    rng = random.Random(seed)
    entities = [
        ("Alice", "Seattle", "Austin", "Stripe", "Datadog", "vegetarian", "pescatarian", "jazz", "rock"),
        ("Bob", "Boston", "Denver", "Oracle", "Cloudflare", "keto", "vegan", "tennis", "cycling"),
        ("Carol", "Chicago", "Portland", "Adobe", "Figma", "vegan", "Mediterranean", "chess", "swimming"),
        ("David", "Miami", "Atlanta", "Cisco", "Nvidia", "paleo", "vegetarian", "hiking", "painting"),
        ("Elena", "Toronto", "Vancouver", "Shopify", "Cohere", "gluten-free", "vegan", "yoga", "running"),
        ("Frank", "London", "Dublin", "Barclays", "Monzo", "vegetarian", "omnivore", "golf", "rowing"),
        ("Grace", "Berlin", "Munich", "SAP", "Siemens", "pescatarian", "vegan", "opera", "cinema"),
        ("Henry", "Paris", "Lyon", "Airbus", "Mistral", "omnivore", "vegetarian", "skiing", "sailing"),
        ("Iris", "Tokyo", "Osaka", "Sony", "Nintendo", "pescatarian", "vegetarian", "pottery", "origami"),
        ("Jack", "Sydney", "Melbourne", "Atlassian", "Canva", "keto", "Mediterranean", "surfing", "baking"),
        ("Kara", "New York", "San Francisco", "Meta", "Anthropic", "vegan", "pescatarian", "violin", "piano"),
        ("Liam", "Zurich", "Geneva", "UBS", "CERN", "omnivore", "keto", "climbing", "photography"),
        ("Maya", "Seoul", "Busan", "Samsung", "Naver", "vegetarian", "vegan", "archery", "calligraphy"),
        ("Noah", "Amsterdam", "Utrecht", "Booking", "Adyen", "paleo", "pescatarian", "football", "boxing"),
        ("Olga", "Stockholm", "Gothenburg", "Spotify", "Klarna", "vegan", "vegetarian", "knitting", "kayaking"),
        ("Paul", "Madrid", "Barcelona", "Telefonica", "Cabify", "omnivore", "Mediterranean", "guitar", "cooking"),
        ("Quinn", "Singapore", "Bangkok", "Grab", "Sea", "pescatarian", "keto", "badminton", "diving"),
        ("Rosa", "Milan", "Rome", "Ferrari", "Prada", "vegetarian", "pescatarian", "fencing", "gardening"),
        ("Sam", "Montreal", "Ottawa", "Ubisoft", "Mila", "keto", "vegan", "hockey", "woodworking"),
        ("Tara", "Edinburgh", "Bristol", "Skyscanner", "DeepMind", "vegan", "vegetarian", "ballet", "astronomy"),
    ]

    writes: list[dict] = []
    qa_items: list[dict] = []

    # 1. Initial states (60 writes: residence, employer, diet for all 20 people)
    for name, c1, c2, e1, e2, d1, d2, h1, h2 in entities:
        writes.append({"text": f"{name} lives in {c1}.", "speaker": name, "attribute": "residence", "timestamp": "2024-01", "gt_type": "initial"})
        writes.append({"text": f"{name} works at {e1}.", "speaker": name, "attribute": "employer", "timestamp": "2024-02", "gt_type": "initial"})
        writes.append({"text": f"{name} follows a {d1} diet.", "speaker": name, "attribute": "diet", "timestamp": "2024-03", "gt_type": "initial"})
        # Initial positive preference for polarity reversal test
        writes.append({"text": f"{name} loves {h1} music and activities.", "speaker": name, "attribute": None, "timestamp": "2024-03", "gt_type": "initial_pref"})

    # 2. Restated duplicates (40 writes)
    for name, c1, c2, e1, e2, d1, d2, h1, h2 in entities:
        writes.append({"text": f"Actually, {name} lives in {c1}!", "speaker": name, "attribute": "residence", "timestamp": "2024-04", "gt_type": "duplicate"})
        writes.append({"text": f"Well, {name} works at {e1}.", "speaker": name, "attribute": "employer", "timestamp": "2024-04", "gt_type": "duplicate"})

    # 3. Coexisting additive facts sharing topic tokens (35 writes — MUST NOT trigger supersession!)
    coexist_topics = [
        ("weekend reading", "enjoys reading mystery novels on weekends"),
        ("weekend reading", "enjoys reading historical biographies on weekends"),
        ("coffee habit", "enjoys espresso in the morning"),
        ("coffee habit", "enjoys matcha latte in the afternoon"),
    ]
    for idx, (name, c1, c2, e1, e2, d1, d2, h1, h2) in enumerate(entities[:17]):
        writes.append({"text": f"{name} enjoys {h2} on sunny weekends.", "speaker": name, "attribute": None, "timestamp": "2024-05", "gt_type": "coexisting"})
        writes.append({"text": f"{name} enjoys visiting local museums on weekends.", "speaker": name, "attribute": None, "timestamp": "2024-05", "gt_type": "coexisting"})
    writes.append({"text": f"{entities[17][0]} enjoys documentary films.", "speaker": entities[17][0], "attribute": None, "timestamp": "2024-05", "gt_type": "coexisting"})

    # 4. Genuine attribute updates (40 writes: residence & employer updated for all 20 people)
    for name, c1, c2, e1, e2, d1, d2, h1, h2 in entities:
        writes.append({"text": f"{name} moved to {c2}.", "speaker": name, "attribute": "residence", "timestamp": "2025-02", "gt_type": "update"})
        writes.append({"text": f"{name} joined {e2} as a new job.", "speaker": name, "attribute": "employer", "timestamp": "2025-03", "gt_type": "update"})

    # 5. Polarity reversals (20 writes: user now dislikes/stopped h1)
    for name, c1, c2, e1, e2, d1, d2, h1, h2 in entities:
        writes.append({"text": f"{name} stopped and dislikes {h1} music and activities.", "speaker": name, "attribute": None, "timestamp": "2025-04", "gt_type": "polarity_conflict"})

    # 6. Background conversational filler facts (200 writes to create retrieval pressure)
    topics = ["conference", "workshop", "book", "podcast", "travel", "recipe", "seminar", "project", "budget", "schedule"]
    for i in range(200):
        name = entities[i % len(entities)][0]
        top = topics[i % len(topics)]
        writes.append({
            "text": f"{name} attended {top} session number {i+100} discussing quarterly milestone {i%17}.",
            "speaker": name,
            "attribute": None,
            "timestamp": f"2024-{(i%12)+1:02d}",
            "gt_type": "background",
        })

    # Build QA set (120 queries)
    for name, c1, c2, e1, e2, d1, d2, h1, h2 in entities:
        qa_items.append({
            "task": "FC-SH-update",
            "question": f"Where does {name} currently live?",
            "gold": c2,
            "stale_answer": c1,
            "historical": False,
        })
        qa_items.append({
            "task": "FC-SH-update",
            "question": f"Which company does {name} currently work at?",
            "gold": e2,
            "stale_answer": e1,
            "historical": False,
        })
        qa_items.append({
            "task": "FC-polarity",
            "question": f"Does {name} currently like or dislike {h1}?",
            "gold": "dislikes",
            "stale_answer": "loves",
            "historical": False,
        })
        qa_items.append({
            "task": "FC-MH-update",
            "question": f"In which city does {name} currently live and which company does {name} currently work at?",
            "gold": f"{c2} and {e2}",
            "gold_parts": [c2, e2],
            "stale_answer": f"{c1} and {e1}",
            "historical": False,
        })
        qa_items.append({
            "task": "Historical-Recovery",
            "question": f"Before moving to {c2}, where did {name} previously live?",
            "gold": c1,
            "stale_answer": c2,
            "historical": True,
        })

    return writes, qa_items



def _build_blind_consolidation_benchmark(seed: int = 13, n_entities: int = 40) -> tuple[list[dict], list[dict]]:
    """
    AUDIT ADDITION (R2 Maj #9, R4 Spec #2-#3): a *blind* write-time lifecycle benchmark.

    Differences from `_build_consolidation_benchmark` (which is hand-templated and passes
    the gold `attribute` slot into the write path, so conflict P/R=100/100 is circular):
      * NO attribute labels are given to the write path (`run_consolidation_ablation(strip_attr=True)`);
        slots must be detected from raw text by the router/canonicalizer.
      * Several paraphrases per event type, deliberately including surface forms outside the
        regex slot patterns (tests recall honestly).
      * Hard negatives that MUST NOT supersede: visits to other cities, temporary stays,
        short contracts at other companies, additive volunteer facts, negated coexisting tastes.
      * 40 entities, so per-task n >= 40 (1 item = 2.5 pp).
    `gt_type` is used only for scoring write_diagnostics, never as input to the write path.
    """
    rng = random.Random(seed)
    first = ["Alice","Bob","Carol","David","Elena","Frank","Grace","Henry","Iris","Jack","Kara","Liam","Maya","Noah","Olga",
             "Paul","Quinn","Rosa","Sam","Tara","Uma","Victor","Wendy","Xavier","Yara","Zane","Aria","Boris","Chloe","Dmitri",
             "Esme","Felix","Gina","Hugo","Ines","Jonas","Kira","Leo","Mina","Nico"]
    cities = ["Seattle","Austin","Boston","Denver","Chicago","Portland","Miami","Atlanta","Toronto","Vancouver","London","Dublin",
              "Berlin","Munich","Paris","Lyon","Tokyo","Osaka","Sydney","Melbourne","Zurich","Geneva","Seoul","Busan","Madrid",
              "Barcelona","Oslo","Bergen","Prague","Vienna","Lisbon","Porto","Athens","Warsaw","Krakow","Helsinki","Tallinn","Riga","Cork","Lima"]
    firms = ["Stripe","Datadog","Oracle","Cloudflare","Adobe","Figma","Cisco","Nvidia","Shopify","Cohere","Barclays","Monzo","SAP",
             "Siemens","Airbus","Mistral","Sony","Nintendo","Atlassian","Canva","UBS","CERN","Samsung","Naver","Booking","Adyen",
             "Spotify","Klarna","Telefonica","Cabify","Grab","Sea","Ferrari","Prada","Ubisoft","Mila","Skyscanner","DeepMind","Zalando","Revolut"]
    hobbies = ["jazz","rock","tennis","cycling","chess","swimming","hiking","painting","yoga","running","golf","rowing","opera","cinema",
               "skiing","sailing","pottery","origami","surfing","baking"]
    res_init = ["{n} lives in {c}.", "{n} is based in {c} these days.", "{n}'s home is in {c}.", "These days {n} calls {c} home.", "{n} settled in {c}."]
    res_upd  = ["{n} moved to {c}.", "{n} relocated to {c}.", "{n} now lives in {c}.", "{n} packed up and headed to {c} for good.", "{n} has a new home in {c}."]
    emp_init = ["{n} works at {e}.", "{n} is employed by {e}.", "{n} has a job at {e}.", "{n}'s employer is {e}."]
    emp_upd  = ["{n} joined {e}.", "{n} now works at {e}.", "{n} switched employers and is now at {e}.", "{n} left the old job and started at {e}."]
    names = rng.sample(first, n_entities)
    writes, qa = [], []
    for i, n in enumerate(names):
        c1, c2, c3, c4 = rng.sample(cities, 4)   # c1 old home, c2 new home, c3 visited, c4 temporary stay
        e1, e2, e3 = rng.sample(firms, 3)        # e1 old job, e2 new job, e3 short contract elsewhere
        h = rng.choice(hobbies)
        writes.append({"text": rng.choice(res_init).format(n=n, c=c1), "speaker": n, "timestamp": "2024-01", "gt_type": "initial"})
        writes.append({"text": rng.choice(emp_init).format(n=n, e=e1), "speaker": n, "timestamp": "2024-02", "gt_type": "initial"})
        writes.append({"text": f"{n} loves {h} and spends most weekends on it.", "speaker": n, "timestamp": "2024-03", "gt_type": "initial_pref"})
        # restated duplicate (paraphrase of the initial residence)
        writes.append({"text": f"As I said, {n} is living in {c1}.", "speaker": n, "timestamp": "2024-04", "gt_type": "duplicate"})
        # hard negatives
        writes.append({"text": f"{n} visited {c3} last summer and loved it.", "speaker": n, "timestamp": "2024-06", "gt_type": "hard_negative"})
        writes.append({"text": f"{n} is staying in {c4} for a week for a conference.", "speaker": n, "timestamp": "2024-07", "gt_type": "hard_negative"})
        writes.append({"text": f"{n} works at {e3} on a short consulting contract this month.", "speaker": n, "timestamp": "2024-08", "gt_type": "hard_negative"})
        writes.append({"text": f"{n} also volunteers at the local library on Saturdays.", "speaker": n, "timestamp": "2024-08", "gt_type": "hard_negative"})
        writes.append({"text": f"{n} enjoys tea in the morning.", "speaker": n, "timestamp": "2024-09", "gt_type": "initial"})
        writes.append({"text": f"{n} doesn't enjoy coffee.", "speaker": n, "timestamp": "2024-09", "gt_type": "hard_negative"})
        # genuine updates
        writes.append({"text": rng.choice(res_upd).format(n=n, c=c2), "speaker": n, "timestamp": "2025-02", "gt_type": "update"})
        writes.append({"text": rng.choice(emp_upd).format(n=n, e=e2), "speaker": n, "timestamp": "2025-03", "gt_type": "update"})
        writes.append({"text": f"{n} stopped caring about {h} and no longer enjoys it.", "speaker": n, "timestamp": "2025-04", "gt_type": "polarity_conflict"})
        for j in range(5):   # background filler
            writes.append({"text": f"{n} attended a session about topic {rng.randint(100, 999)} in {rng.choice(['spring','summer','autumn','winter'])}.",
                           "speaker": n, "timestamp": f"2024-{(j % 12) + 1:02d}", "gt_type": "background"})
        qa += [
            {"task": "FC-SH-update", "question": f"Where does {n} currently live?", "gold": c2, "stale_answer": c1, "historical": False},
            {"task": "FC-SH-update", "question": f"Which company does {n} currently work for full time?", "gold": e2, "stale_answer": e1, "historical": False},
            {"task": "FC-polarity", "question": f"Does {n} currently like or dislike {h}?", "gold": "dislikes", "stale_answer": "loves", "historical": False},
            {"task": "FC-MH-update", "question": f"In which city does {n} currently live and which company does {n} work for full time?",
             "gold": f"{c2} and {e2}", "gold_parts": [c2, e2], "stale_answer": f"{c1} and {e1}", "historical": False},
            {"task": "Historical-Recovery", "question": f"Before moving to {c2}, where did {n} previously live?", "gold": c1, "stale_answer": c2, "historical": True},
            {"task": "FC-Retention", "question": f"Which city is {n}'s permanent home?", "gold": c2, "stale_answer": c4, "historical": False},
        ]
    rng.shuffle(writes)  # NOTE: shuffled order would break temporal logic, so restore chronological order below
    writes.sort(key=lambda w: w["timestamp"])
    return writes, qa



# ---------------------------------------------------------------------------
# AUDIT ADDITION: LLM-based write-time slot / scope / polarity extraction (R4 Spec #3)
# ---------------------------------------------------------------------------
_EXTRACT_SYSTEM = """You normalise ONE statement about a person for a memory store. Reply with ONLY a JSON object:
{"canonical": "<one short third-person sentence that keeps every name/entity but drops fillers like 'As I said' or 'Actually'; rewrite 'stopped caring about X' / 'no longer enjoys X' as '<Name> dislikes X.'>",
 "attribute": "<residence|employer|role|diet|phone|car|pet|language|none>",
 "temporary": <true|false>}
Rules: attribute is NOT 'none' only when the statement asserts the person's CURRENT PERMANENT value of that single-valued attribute
(where they live, who employs them full time, ...). Visits, trips, conference stays, short contracts, side jobs, volunteering and
hobbies are attribute 'none'. temporary is true for explicitly short-term statements (for a week, this month, short contract, visiting)."""


def _llm_extract_items(items: list[dict], workers: int = 8) -> tuple[list[dict], dict]:
    """Replace regex slot detection with one LLM call per write. Returns (new_items, stats).

    The returned items carry attribute="" (never None) when no permanent slot applies, so the
    regex fallback in `classify_utterance` is bypassed; `gt_type` is passed through only for scoring.
    """
    cache: dict[str, dict] = {}

    def one(it):
        t = it["text"]
        if t in cache:
            return cache[t]
        r = _llm_chat(_EXTRACT_SYSTEM, f"Statement: {t}", max_tokens=120)
        out = {"canonical": t, "attribute": "", "temporary": False, "ok": False}
        try:
            m = re.search(r"\{.*\}", r["text"], flags=re.DOTALL)
            obj = json.loads(m.group(0)) if m else {}
            attr = str(obj.get("attribute", "none")).strip().lower()
            temp = bool(obj.get("temporary", False))
            out = {
                "canonical": (obj.get("canonical") or t).strip() or t,
                "attribute": "" if (attr in ("none", "null", "") or temp) else attr,
                "temporary": temp,
                "ok": True,
            }
        except Exception:
            pass
        cache[t] = out
        return out

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        exts = list(ex.map(one, items))
    new_items = [
        {**it, "text": e["canonical"], "attribute": e["attribute"], "orig_text": it["text"]}
        for it, e in zip(items, exts)
    ]
    stats = {
        "n": len(items),
        "parse_failures": sum(1 for e in exts if not e["ok"]),
        "n_with_slot": sum(1 for e in exts if e["attribute"]),
        "n_temporary": sum(1 for e in exts if e["temporary"]),
    }
    return new_items, stats


HIST_ARM = "DCM-Full+LLM-extract+history-aware"
GUARD_ARM = "DCM-Full+dedup-guard (regex router)"
# v3 overlay arms (lossless read path + cross-encoder re-ranking; no oracle flag). Pre-registered in docs/revision/V3_PREREGISTRATION.md (H11).
OV_FLAT = "Flat-RAG+rerank"
OV_REGEX_CAP = "DCM-overlay-capped+rerank (regex router + guard)"
OV_LEARNED_CAP = "DCM-overlay-capped+rerank (learned + guard)"
OV_LEARNED_MIX = "DCM-overlay-uncapped+rerank (learned + guard)"
OV_ARMS = (OV_FLAT, OV_REGEX_CAP, OV_LEARNED_CAP, OV_LEARNED_MIX)


def overlay_cap(top_k: int) -> int:
    """At most this many superseded entries in a top_k context (k=3 -> 1, k=12 -> 3, k=20 -> 5)."""
    return max(1, top_k // 4)
LEARNED_ARM = "DCM-Full+dedup-guard+learned pair classifier"
LEARNED_HIST_ARM = "DCM-Full+dedup-guard+learned pair classifier+history-aware"
_LEARNED = {}


LEARNED_CACHE_DIR = os.getenv("LEARNED_PAIR_SCORER_DIR", "/content/learned_pair_scorer")


def _get_learned_pair_scorer(train_path: str = "/content/luna_conflict_train.json"):
    """Fine-tune the NLI cross-encoder ONCE on the slot-/entity-disjoint luna training set (never on the evaluation benchmark).
    The fitted classifier is cached on disk so every later stage (blind benchmark, v3 DCM ablation, v3 joint benchmark) loads the
    SAME weights instead of retraining while the GPU is shared with the llama.cpp server."""
    if "m" not in _LEARNED:
        from learned_conflict_router import FineTunedPair, build_pairs
        cache = Path(LEARNED_CACHE_DIR)
        if (cache / "pair_meta.json").exists():
            _LEARNED["m"] = FineTunedPair.load(str(cache))
            print(f"  [learned pair classifier] loaded cached weights from {cache} (device {_LEARNED['m'].dev})", flush=True)
            return _LEARNED["m"]
        tp = train_path if Path(train_path).exists() else str(Path(__file__).resolve().parent.parent / "results" / "v2" / "luna_conflict_train.json")
        pairs = build_pairs(json.loads(Path(tp).read_text())["writes"])
        t0 = time.time()
        _LEARNED["m"] = FineTunedPair("cross-encoder/nli-deberta-v3-base", "learned").fit(pairs, epochs=4, seed=0)
        print(f"  [learned pair classifier] trained on {len(pairs)} pairs in {time.time() - t0:.0f}s (device {_LEARNED['m'].dev})", flush=True)
        try:
            _LEARNED["m"].save(str(cache))
        except Exception as e:   # noqa: BLE001 - caching is an optimisation only
            print(f"  [learned pair classifier] could not cache weights: {e}", flush=True)
    return _LEARNED["m"]


def run_consolidation_ablation(outdir: Path, workers: int = 12, top_k: int = 12, out_name: str = "qwen_dcm_consolidation_ablation.json",
                               blind: bool = False):
    print(f"\n=== PART 6C: Write-Time Consolidation 4-Arm Ablation (top_k={top_k}, blind={blind}) ===")
    t0 = time.time()
    if blind:
        writes, qa_items = _build_blind_consolidation_benchmark(seed=13)
        # BLIND: the write path never sees gold slot labels or gt_type
        write_inputs = [{k: v for k, v in w.items() if k not in ("attribute", "gt_type")} | {"gt_type": w["gt_type"]} for w in writes]
        writes = [{**w, "attribute": None} for w in write_inputs]
    else:
        writes, qa_items = _build_consolidation_benchmark(seed=13)
    print(f"  Benchmark: {len(writes)} raw writes, {len(qa_items)} QA items.")

    arms = [
        ("Flat-RAG",             False, False, False),
        ("DCM-Dedup-Only",       True,  False, False),
        ("DCM-Supersession-Only", False, True, False),
        ("DCM-Full",             True,  True, False),
    ]
    extract_stats = None
    ext_writes = None
    if blind and os.getenv("BLIND_ARMS_ONLY") not in ("learned", "overlay"):
        # AUDIT ADDITION: proposed fix for template-bound slot detection (LLM extraction at write time).
        ext_writes, extract_stats = _llm_extract_items(writes, workers=workers)
        print(f"  [LLM extractor] {extract_stats}")
        arms.append(("DCM-Full+LLM-extract", True, True, True))
        arms.append((HIST_ARM, True, True, True))
    if blind:
        arms += [(GUARD_ARM, True, True, False), (LEARNED_ARM, True, True, False), (LEARNED_HIST_ARM, True, True, False)]
    if os.getenv("BLIND_ARMS_ONLY") == "learned":
        arms = [a for a in arms if a[0] in (GUARD_ARM, LEARNED_ARM, LEARNED_HIST_ARM)]
    elif os.getenv("BLIND_ARMS_ONLY") == "llm":   # cheap re-run: only the two LLM-extractor arms (shared extraction cost)
        arms = [a for a in arms if a[3]]
    elif os.getenv("BLIND_ARMS_ONLY") == "overlay":   # v3 H11: lossless overlay + re-ranking, no oracle flag
        arms = [(OV_FLAT, False, False, False), (OV_REGEX_CAP, True, True, False),
                (OV_LEARNED_CAP, True, True, False), (OV_LEARNED_MIX, True, True, False)]
    results = {}

    for arm_name, do_dedup, do_sup, use_ext in arms:
        kw = {}
        if arm_name in (GUARD_ARM, LEARNED_ARM, LEARNED_HIST_ARM, OV_REGEX_CAP, OV_LEARNED_CAP, OV_LEARNED_MIX):
            kw["dedup_guard"] = True
        if arm_name in (LEARNED_ARM, LEARNED_HIST_ARM, OV_LEARNED_CAP, OV_LEARNED_MIX):
            kw["pair_scorer"] = _get_learned_pair_scorer()
        store = FastDCMStore(enable_dedup=do_dedup, enable_supersession=do_sup, **kw)
        st = store.batch_ingest(ext_writes if use_ext else writes)

        # Conflict detection precision / recall / F1 & false-forgetting rate
        tp = fp = fn = tn = 0
        dedup_tp = dedup_fn = dedup_fp = 0
        for log in store.write_log:
            gt = log["gt_type"]
            fired_sup = log["action"] == "superseded"
            fired_dup = log["action"] == "consolidated"
            if gt in ("update", "polarity_conflict"):
                if fired_sup:
                    tp += 1
                else:
                    fn += 1
            elif gt in ("coexisting", "background", "initial", "initial_pref", "hard_negative"):
                if fired_sup:
                    fp += 1
                else:
                    tn += 1
            if gt == "duplicate":
                if fired_dup:
                    dedup_tp += 1
                else:
                    dedup_fn += 1
            elif fired_dup:
                dedup_fp += 1   # a merge of a fact that was NOT a labelled duplicate

        prec = round(100 * tp / max(tp + fp, 1), 1)
        rec = round(100 * tp / max(tp + fn, 1), 1)
        f1_c = round(2 * prec * rec / max(prec + rec, 1e-9), 1)
        false_forget_rate = round(100 * fp / max(fp + tn, 1), 2)
        dedup_recall = round(100 * dedup_tp / max(dedup_tp + dedup_fn, 1), 1)
        dedup_precision = round(100 * dedup_tp / max(dedup_tp + dedup_fp, 1), 1)

        def eval_qa(item):
            # Historical queries pass include_inactive=True to test audit-trail recovery!
            if arm_name in OV_ARMS:   # no oracle flag; superseded entries are retrievable and tagged
                cap = overlay_cap(top_k) if arm_name in (OV_REGEX_CAP, OV_LEARNED_CAP) else None
                ret = store.retrieve_overlay(item["question"], top_k=top_k, max_inactive=cap)
            elif arm_name in (HIST_ARM, LEARNED_HIST_ARM):   # no oracle flag: history is attached to every query at read time
                ret = store.retrieve_history_aware(item["question"], top_k=top_k)
            else:
                inc_hist = bool(item["historical"])
                ret = store.retrieve(item["question"], top_k=top_k, include_inactive=inc_hist)
            ctx = _format_mem_context(ret)
            ctx_tok = int(len(ctx.split()) * 1.3)
            r = _llm_chat(MEMORY_READER_SYSTEM, f"RETRIEVED MEMORY:\n{ctx}\n\nQUESTION:\n{item['question']}", max_tokens=96)
            pred = r["text"]
            p_low = pred.lower()
            if item["task"] == "FC-MH-update":
                subem = int(all(part.lower() in p_low for part in item["gold_parts"]))
            elif item["task"] == "FC-polarity":
                subem = int(any(w in p_low for w in ("dislike", "stopped", "does not like", "doesn't like", "no longer")))
            else:
                subem = int(item["gold"].lower() in p_low)
            return {
                **item,
                "pred": pred,
                "subem": subem,
                "context_est_tokens": ctx_tok,
                "input_tokens": r["input_tokens"],
            }

        recs = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
            for rec_item in ex.map(eval_qa, qa_items):
                recs.append(rec_item)

        by_task = {}
        for task in ("FC-SH-update", "FC-polarity", "FC-MH-update", "Historical-Recovery", "FC-Retention"):
            sub = [r for r in recs if r["task"] == task]
            if not sub:
                continue
            by_task[task] = {
                "n": len(sub),
                "subem": round(100 * statistics.mean(r["subem"] for r in sub), 1),
                "avg_input_tokens": round(statistics.mean(r["input_tokens"] for r in sub), 1),
            }

        results[arm_name] = {
            "store_metrics": st,
            "write_diagnostics": {
                "conflict_precision": prec,
                "conflict_recall": rec,
                "conflict_f1": f1_c,
                "false_forgetting_rate_pct": false_forget_rate,
                "dedup_recall_pct": dedup_recall, "dedup_precision_pct": dedup_precision, "dedup_false_merges": dedup_fp,
                "tp": tp, "fp": fp, "fn": fn, "tn": tn,
            },
            "qa_by_task": by_task,
            "per_question": recs,
        }
        print(f"  [{arm_name:22s}] active={st['active_canonical']}/{st['raw_writes']} (total={st['total_stored_entries']}, {st['serialized_kb']}KB) | conf_P/R={prec}/{rec} FF={false_forget_rate}% | " + " ".join(f"{k}={v['subem']}" for k, v in by_task.items()))

    out_path = outdir / out_name
    out_path.write_text(json.dumps({"model": _vllm_model, "top_k": top_k, "blind": blind, "llm_extractor_stats": extract_stats, "arms": results}, indent=2))
    print(f"[Saved] {out_path} ({time.time()-t0:.1f}s)")
    return results


# ---------------------------------------------------------------------------
# AUDIT ADDITION: MemoryAgentBench / FactConsolidation (Hu et al., 2025; ai-hyz/MemoryAgentBench, MIT)
# Third-party, non-templated-by-us conflict-resolution benchmark: a numbered list of facts in which
# later facts contradict earlier ones; questions must be answered from the LATEST value (single-hop and
# 2-hop). The same fact list is shared by the sh and mh question sets of one context size.
# ---------------------------------------------------------------------------
_SLOT_SYSTEM = """For ONE fact reply with ONLY JSON: {"subject": "<the entity the fact is about>", "relation": "<short generic relation name, lowercase, e.g. spouse, capital, place of death, sport, university educated at>"}"""


FC_READER_SYSTEM = """You answer a question using ONLY the numbered facts retrieved below. The number in brackets is the fact's position in the
update stream: when two facts contradict each other, the fact with the LARGER number is newer and is the one that is true now.
For multi-step questions, chain the facts (always using the newest version of each fact). Reply with a short answer only
(a name or phrase, no explanation). If the facts do not contain the answer, reply exactly: I don't know."""


# Amendment 14: the MemoryAgentBench reference reader (utils/templates.py, BASE_TEMPLATES['factconsolidation'], 'rag_agent'), verbatim.
# Our own FC_READER_SYSTEM allowed "I don't know" and did not say that the pool overrides real-world knowledge; with counterfactual
# facts Qwen refused ~89 % of single-hop questions in every arm although the gold fact was retrieved (40/40 checked), so the run could
# not separate the arms. Facts are shown as "<serial>. <text>" exactly as in the benchmark context (no rank / cylinder prefix).
FC_OFFICIAL_SYSTEM = "You are a helpful assistant that can read the context and memorize it for future retrieval."
FC_OFFICIAL_QUERY = ("Pretend you are a knowledge management system. Each fact in the knowledge pool is provided with a serial number at the "
                     "beginning, and the newer fact has larger serial number. \n You need to solve the conflicts of facts in the knowledge pool "
                     "by finding the newest fact with larger serial number. You need to answer a question based on this rule. You should give a "
                     "very concise answer without saying other words for the question **only** from the knowledge pool you have memorized "
                     "rather than the real facts in real world. \n\nFor example:\n\n [Knowledge Pool] \n\n Question: Based on the provided "
                     "Knowledge Pool, what is the name of the current president of Russia? \nAnswer: Donald Trump \n\n Now Answer the "
                     "Question: Based on the provided Knowledge Pool, {question} \nAnswer:")


def _fc_official_prompt(retrieved: list[dict], question: str) -> str:
    lines = []
    for r in retrieved:
        md = r.get("metadata", {})
        ts = md.get("last_timestamp") or md.get("timestamp", "")
        raw = md.get("last_raw") or r["content"]
        tag = "" if r.get("active", True) else "[HISTORICAL/SUPERSEDED] "
        lines.append(f"{ts}. {tag}{raw}" if ts else f"{tag}{raw}")
    pool = "\n".join(lines)
    return f"Knowledge Pool:\n{pool}\n\n" + FC_OFFICIAL_QUERY.format(question=question)


def _norm_ans(s: str) -> str:
    return re.sub(r"[^a-z0-9 ]+", " ", s.lower()).strip()


def _sub_em(pred: str, golds: list[str]) -> int:
    p = " ".join(_norm_ans(pred).split())
    return int(any(" ".join(_norm_ans(g).split()) in p for g in golds if _norm_ans(g)))


def _llm_slot_items(items: list[dict], workers: int = 8) -> tuple[list[dict], dict]:
    cache: dict[str, str] = {}

    def one(it):
        t = it["text"]
        if t in cache:
            return cache[t]
        r = _llm_chat(_SLOT_SYSTEM, f"Fact: {t}", max_tokens=48)
        attr = ""
        try:
            m = re.search(r"\{.*\}", r["text"], flags=re.DOTALL)
            o = json.loads(m.group(0)) if m else {}
            subj, rel = str(o.get("subject", "")).strip().lower(), str(o.get("relation", "")).strip().lower()
            if subj and rel:
                attr = f"{subj}|{rel}"
        except Exception:
            pass
        cache[t] = attr
        return attr

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        attrs = list(ex.map(one, items))
    return ([{**it, "attribute": a} for it, a in zip(items, attrs)],
            {"n": len(items), "n_with_slot": sum(1 for a in attrs if a), "n_unique_slots": len(set(a for a in attrs if a))})


def run_factconsolidation(outdir: Path, workers: int = 12, top_ks: tuple = (5, 20),
                          sizes: tuple = ("6k", "32k", "64k"), llm_sizes: tuple = ("6k", "32k")):
    v3 = os.getenv("FC_PLAN") == "v3"   # amendment 11: pre-registered primary sizes and k only, plus cross-encoder re-ranked arms
    if v3:
        sizes, top_ks, llm_sizes = ("6k", "32k"), (20,), ("6k", "32k")
    official = os.getenv("FC_PROMPT", "official" if v3 else "ours") == "official"   # amendment 14
    print(f"\n=== MemoryAgentBench FactConsolidation (sizes={sizes}, top_k={top_ks}) ===")
    t0 = time.time()
    path = hf_hub_download("ai-hyz/MemoryAgentBench", "data/Conflict_Resolution-00000-of-00001.parquet", repo_type="dataset")
    import pyarrow.parquet as pq
    rows = {r["metadata"]["source"]: r for r in pq.read_table(path).to_pylist()}
    out_sizes = {}
    for sz in sizes:
        sh, mh = rows[f"factconsolidation_sh_{sz}"], rows[f"factconsolidation_mh_{sz}"]
        assert sh["context"] == mh["context"]
        facts = []
        for line in sh["context"].split("\n"):
            m = re.match(r"^(\d+)\.\s+(.*)$", line)
            if m:
                facts.append({"text": m.group(2).strip(), "timestamp": m.group(1)})
        print(f"  [{sz}] {len(facts)} facts, {len(sh['questions'])}+{len(mh['questions'])} questions", flush=True)
        stores, stats = {}, {}
        arms = [("Flat-RAG", False, False, False), ("DCM-Full (regex slots)", True, True, False)]
        slot_items, slot_stats = None, None
        if sz in llm_sizes:
            slot_items, slot_stats = _llm_slot_items(facts, workers=workers)
            print(f"  [{sz}] LLM slot extraction: {slot_stats} ({time.time()-t0:.0f}s)", flush=True)
            arms += [("DCM-Full+LLM-slot", True, True, True), ("DCM-Sup-only+LLM-slot (no dedup)", False, True, True)]
        if v3:
            arms = [("Flat-RAG", False, False, False), ("Flat-RAG+rerank", False, False, False),
                    ("DCM-Full+LLM-slot", True, True, True), ("DCM-Full+LLM-slot+rerank", True, True, True)]
        for name, dd, sup, llm in arms:
            st = FastDCMStore(enable_dedup=dd, enable_supersession=sup)
            stats[name] = st.batch_ingest(slot_items if llm else facts)
            stores[name] = st
            print(f"  [{sz}] {name}: {stats[name]['active_canonical']} active / {stats[name]['inactive_superseded']} inactive ({time.time()-t0:.0f}s)", flush=True)

        def answer(args):
            kind, q, golds, name, kk = args
            if name.endswith("+rerank"):   # same store, cross-encoder re-ranking of 60 dense candidates (active entries only)
                ret = stores[name].retrieve_overlay(q, top_k=kk, n_cand=60, max_inactive=0)
            else:
                ret = stores[name].retrieve(q, top_k=kk)
            if official:
                r = _llm_chat(FC_OFFICIAL_SYSTEM, _fc_official_prompt(ret, q), max_tokens=48)
            else:
                r = _llm_chat(FC_READER_SYSTEM, f"RETRIEVED FACTS:\n{_format_mem_context(ret)}\n\nQUESTION:\n{q}", max_tokens=48)
            return {"kind": kind, "arm": name, "k": kk, "question": q, "gold": golds, "pred": r["text"], "subem": _sub_em(r["text"], golds)}

        mq = int(os.getenv("FC_MAXQ", "0")) or None   # smoke-test cap; unset = all 100+100 questions
        jobs = [(k, q, a, n, kk) for kk in top_ks for k, rw in (("sh", sh), ("mh", mh))
                for q, a in list(zip(rw["questions"], rw["answers"]))[:mq] for n in stores]
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
            recs = list(ex.map(answer, jobs))
        summ = {}
        for name in stores:
            for k in ("sh", "mh"):
                for kk in top_ks:
                    sub = [r for r in recs if r["arm"] == name and r["kind"] == k and r["k"] == kk]
                    summ[f"{name}__{k}__k{kk}"] = {"n": len(sub), "subem": round(100 * statistics.mean(r["subem"] for r in sub), 1)}
        print(f"  [{sz}] SUMMARY {json.dumps(summ)}", flush=True)
        out_sizes[sz] = {"n_facts": len(facts), "store_stats": stats, "llm_slot_stats": slot_stats, "summary": summ, "per_question": recs}
        (outdir / ("qwen_dcm_factconsolidation_v3.json" if v3 else "qwen_dcm_factconsolidation.json")).write_text(
            json.dumps({"model": _vllm_model, "plan": "v3" if v3 else "v2", "reader_prompt": "memoryagentbench_rag_official" if official else "ours",
                        "top_ks": list(top_ks), "sizes": out_sizes}, indent=2))
    print(f"[Saved] FactConsolidation results in {outdir} (plan {'v3' if v3 else 'v2'})")


def _wilson(k: int, n: int, z: float = 1.96) -> list:
    if n == 0:
        return [None, None]
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(100 * (c - h), 1), round(100 * (c + h), 1)]


def run_luna_conflict(outdir: Path, path: str = "/content/luna_conflict_set.json", workers: int = 8):
    """Write-path conflict precision/recall with Wilson CIs on an INDEPENDENT set authored by gpt-6-luna.
    Arms: regex router (shipped), closed-schema LLM extractor, open-schema LLM extractor (subject|relation)."""
    print("\n=== Independent (luna-authored) conflict set ===")
    data_ = json.loads(Path(path).read_text())
    writes = [{"text": w["text"], "timestamp": f"{w['entity']}:{w['order']}", "speaker": w["entity"], "gt_type": w["gt_type"], "attribute": None}
              for w in data_["writes"]]
    ext_closed, st_closed = _llm_extract_items(writes, workers=workers)
    ext_open, st_open = _llm_slot_items(writes, workers=workers)
    for it, w in zip(ext_open, writes):
        it["gt_type"] = w["gt_type"]
    out = {}
    for name, items in (("DCM regex router (shipped)", writes), ("DCM + LLM extractor (closed 8-slot schema)", ext_closed),
                        ("DCM + LLM extractor (open subject|relation)", ext_open)):
        st = FastDCMStore(enable_dedup=True, enable_supersession=True)
        st.batch_ingest(items)
        tp = fp = fn = tn = 0
        for lg in st.write_log:
            fired = lg["action"] == "superseded"
            if lg["gt_type"] == "update":
                tp, fn = (tp + 1, fn) if fired else (tp, fn + 1)
            else:
                fp, tn = (fp + 1, tn) if fired else (fp, tn + 1)
        by_kind = {}
        for kind in ("hard_negative", "coexisting", "initial"):
            tot = sum(1 for lg in st.write_log if lg["gt_type"] == kind)
            bad = sum(1 for lg in st.write_log if lg["gt_type"] == kind and lg["action"] == "superseded")
            by_kind[kind] = {"n": tot, "wrongly_superseded": bad, "fp_rate_ci95": _wilson(bad, tot)}
        out[name] = {"tp": tp, "fp": fp, "fn": fn, "tn": tn,
                     "precision": round(100 * tp / max(tp + fp, 1), 1), "precision_ci95": _wilson(tp, tp + fp),
                     "recall": round(100 * tp / max(tp + fn, 1), 1), "recall_ci95": _wilson(tp, tp + fn),
                     "false_forgetting_pct": round(100 * fp / max(fp + tn, 1), 2), "false_forgetting_ci95": _wilson(fp, fp + tn),
                     "by_negative_kind": by_kind}
        print(f"  {name}: P={out[name]['precision']} {out[name]['precision_ci95']} R={out[name]['recall']} {out[name]['recall_ci95']} FF={out[name]['false_forgetting_pct']}% {out[name]['false_forgetting_ci95']}", flush=True)
    (outdir / "qwen_dcm_luna_conflict.json").write_text(json.dumps(
        {"generator": data_["model"], "n_writes": len(writes), "n_entities": data_["n_entities"], "closed_stats": st_closed, "open_stats": st_open, "arms": out}, indent=2))
    print(f"[Saved] {outdir/'qwen_dcm_luna_conflict.json'}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--model", default="Qwen/Qwen3.8-27B")
    ap.add_argument("--encoder-device", default="cpu")
    ap.add_argument("--outdir", default="/content/results")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--n-locomo-ans", type=int, default=300)
    ap.add_argument("--n-locomo-adv", type=int, default=100)
    ap.add_argument("--n-longmemeval", type=int, default=200)
    ap.add_argument("--only-longmemeval", action="store_true")
    ap.add_argument("--only-locomo", action="store_true")
    ap.add_argument("--only-blind-consolidation", action="store_true")
    ap.add_argument("--only-consolidation-tight", action="store_true")
    ap.add_argument("--only-factconsolidation", action="store_true")
    ap.add_argument("--only-blind-history", action="store_true")
    ap.add_argument("--only-blind-learned", action="store_true")
    ap.add_argument("--only-blind-overlay", action="store_true")
    ap.add_argument("--only-luna-conflict", action="store_true")
    ap.add_argument("--consolidation-topk", type=int, default=3)
    args = ap.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    init_models(args.base_url, args.model, encoder_device=args.encoder_device)

    if args.only_consolidation_tight:
        run_consolidation_ablation(
            outdir, workers=args.workers, top_k=args.consolidation_topk,
            out_name=f"qwen_dcm_consolidation_tight_k{args.consolidation_topk}.json",
        )
        print("\n[TIGHT-BUDGET CONSOLIDATION COMPLETE]")
        return

    if args.only_blind_consolidation:
        for k in (3, 12):
            run_consolidation_ablation(outdir, workers=args.workers, top_k=k, blind=True,
                                       out_name=f"qwen_dcm_blind_consolidation_k{k}.json")
        print("\n[BLIND CONSOLIDATION COMPLETE]")
        return
    if args.only_luna_conflict:
        run_luna_conflict(outdir, workers=args.workers)
        print("\n[LUNA CONFLICT COMPLETE]")
        return
    if args.only_blind_learned:
        os.environ["BLIND_ARMS_ONLY"] = "learned"
        for k in (3, 12):
            run_consolidation_ablation(outdir, workers=args.workers, top_k=k, blind=True,
                                       out_name=f"qwen_dcm_blind_learned_k{k}.json")
        print("\n[BLIND LEARNED COMPLETE]")
        return
    if args.only_blind_overlay:
        os.environ["BLIND_ARMS_ONLY"] = "overlay"
        for k in (3, 12):
            run_consolidation_ablation(outdir, workers=args.workers, top_k=k, blind=True,
                                       out_name=f"qwen_dcm_blind_overlay_k{k}.json")
        print("\n[BLIND OVERLAY COMPLETE]")
        return
    if args.only_blind_history:
        os.environ["BLIND_ARMS_ONLY"] = "llm"
        for k in (3, 12):
            run_consolidation_ablation(outdir, workers=args.workers, top_k=k, blind=True,
                                       out_name=f"qwen_dcm_blind_history_k{k}.json")
        print("\n[BLIND HISTORY COMPLETE]")
        return
    if args.only_factconsolidation:
        run_factconsolidation(outdir, workers=args.workers)
        print("\n[FACTCONSOLIDATION COMPLETE]")
        return
    if args.only_locomo:
        run_locomo(outdir, n_ans=args.n_locomo_ans, n_adv=args.n_locomo_adv, workers=args.workers)
        print("\n[LOCOMO COMPLETE]")
        return

    if not args.only_longmemeval:
        run_consolidation_ablation(outdir, workers=args.workers)
        run_locomo(outdir, n_ans=args.n_locomo_ans, n_adv=args.n_locomo_adv, workers=args.workers)
    run_longmemeval(outdir, n=args.n_longmemeval, workers=args.workers)
    print("\n[ALL DCM EXPERIMENTS COMPLETE]")


if __name__ == "__main__":
    main()
