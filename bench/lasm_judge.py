"""
LASM — LLM-Assisted Semantic Match, KGQAGen-10k's headline convention.

KGQAGen (arXiv:2505.23495) reports two columns: strict set-equality EM, and LASM,
which re-scores the EM failures with an LLM judge that decides whether the
prediction means the same thing as the gold set. The gap is 5-10 points for every
system in their table, so a strict-EM number of ours placed next to their LASM
column is not a comparison — it is an error in our favour or theirs depending on
which way it is read. This module produces the missing column.

Run over both KGQAGen modes; verdicts are in `results/lasm_verdicts.json` and
feed `table_lasm` in `bench/tables.py`. The judge is ours, not the original
authors', so the column is a reimplementation of their protocol and must be
labelled as one wherever it is reported.

Cost control
------------
Only questions that FAIL strict EM are judged; passes are LASM passes by
definition. Verdicts go through the same sqlite cache as the benchmark, keyed on
the judge model, so re-running is free and a partial run resumes.

`--dry-run` reports the exact number of uncached judge calls and spends nothing.
Run it first.

Usage:
    python3.11 -m bench.lasm_judge results/benchmark_modal_*.json --dry-run
    python3.11 -m bench.lasm_judge results/benchmark_modal_*.json \
        --out results/lasm_verdicts.json
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed

from openai import OpenAI

from bench import cache
from bench.metric_defs import em_set_strict, norm_squad

JUDGE_MODEL = os.getenv("LASM_JUDGE_MODEL", "gpt-5.4-nano")

# The judge decides semantic equivalence of ANSWER SETS, not plausibility. It
# never sees which system produced the prediction and never sees a score, so it
# cannot favour one arm; the same verdict is reused for every configuration that
# emitted the same (question, prediction, gold) triple.
JUDGE_SYSTEM = """You decide whether a predicted answer set means the same thing \
as the gold answer set for a question.

Answer YES only if the prediction and the gold refer to the same real-world \
entities — allowing for surface differences such as aliases, alternate \
transliterations, added or omitted titles, and different orderings.

Answer NO if the prediction:
- names different entities,
- is missing entities the gold set contains,
- adds entities the gold set does not contain,
- or is empty / a refusal.

Output exactly one word: YES or NO."""

class QuotaExhausted(RuntimeError):
    """The account is out of credit. Not retryable; stops the sweep."""


_client_singleton: OpenAI | None = None


def _client() -> OpenAI:
    """Constructed on first real call, so `--dry-run` needs no credentials."""
    global _client_singleton
    if _client_singleton is None:
        _client_singleton = OpenAI(api_key=os.getenv("OPENAI_API_KEY"),
                                   timeout=120.0,
                                   max_retries=int(os.getenv("LLM_MAX_RETRIES", "8")))
    return _client_singleton


def _prompt(question: str, pred: list[str], gold: list[str]) -> str:
    return (f"Question: {question}\n"
            f"Gold answer set: {json.dumps(sorted(gold))}\n"
            f"Predicted answer set: {json.dumps(sorted(pred))}")


def verdict_key(question: str, pred: list[str], gold: list[str]) -> str:
    """Stable identity of a judging decision, independent of configuration."""
    return "|".join([norm_squad(question),
                     "::".join(sorted(norm_squad(p) for p in pred)),
                     "::".join(sorted(norm_squad(g) for g in gold))])


def _judge(question: str, pred: list[str], gold: list[str],
           dry_run: bool) -> tuple[bool | None, bool]:
    """
    Returns (verdict, was_cached). verdict is None when a call was needed but
    not made (dry run) or the call failed — never silently False, because a
    failed judge call that scores as NO would deflate LASM exactly where the
    convention is supposed to add points.
    """
    user = _prompt(question, pred, gold)
    key = cache.make_key(JUDGE_MODEL, JUDGE_SYSTEM, user, "low", "low")
    hit = cache.get(key)
    if hit is not None:
        return hit["text"].strip().upper().startswith("YES"), True
    if dry_run:
        return None, False

    t0 = time.time()
    try:
        resp = _client().responses.create(
            model=JUDGE_MODEL,
            input=[{"role": "system", "content": JUDGE_SYSTEM},
                   {"role": "user", "content": user}],
            text={"format": {"type": "text"}, "verbosity": "low"},
            reasoning={"effort": "low", "summary": "auto"},
            tools=[], store=True, include=["reasoning.encrypted_content"],
        )
        text = resp.output_text.strip()
        usage = getattr(resp, "usage", None)
        cache.put(key, JUDGE_MODEL, text,
                  getattr(usage, "input_tokens", 0) if usage else 0,
                  getattr(usage, "output_tokens", 0) if usage else 0,
                  time.time() - t0)
        return text.upper().startswith("YES"), False
    except Exception as e:
        # An exhausted credit balance arrives as a 429, which the SDK treats as
        # a rate limit and retries eight times with backoff — ~40 seconds per
        # call to learn something that will not change until someone tops up the
        # account. Distinguish it and stop the sweep.
        if "insufficient_quota" in str(e) or "credit_balance_exhausted" in str(e):
            raise QuotaExhausted(str(e)) from e
        print(f"[LASM] judge error: {e}")
        return None, False


def _prejudge(per_question: list[dict], verdicts: dict[str, bool],
              workers: int) -> None:
    """
    Judge every distinct EM failure in parallel, filling `verdicts` in place.

    Judging is one independent call per unique (question, prediction, gold), so
    the only reason to do it serially is simplicity — and at ~1 call/second the
    full KGQAGen sweep takes forty minutes. Deduplication happens before
    dispatch, so a prediction shared by several configurations is judged once.
    """
    pending: dict[str, tuple[str, list[str], list[str]]] = {}
    for q in per_question:
        gold = q.get("gold", [])
        for r in q.get("results", {}).values():
            pred = r.get("pred", []) or []
            if em_set_strict(pred, gold):
                continue
            vk = verdict_key(q.get("question", ""), pred, gold)
            if vk not in verdicts and vk not in pending:
                pending[vk] = (q.get("question", ""), pred, gold)
    if not pending:
        return

    print(f"[LASM] judging {len(pending)} distinct EM failures "
          f"on {workers} workers...")
    done = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(_judge, *args, False): vk
                   for vk, args in pending.items()}
        for fut in as_completed(futures):
            vk = futures[fut]
            try:
                v, _ = fut.result()
            except QuotaExhausted as e:
                print(f"[LASM] ABORTING — {e}")
                pool.shutdown(wait=False, cancel_futures=True)
                raise
            except Exception as e:
                print(f"[LASM] worker error: {e}")
                v = None
            if v is not None:
                verdicts[vk] = v
            done += 1
            if done % 200 == 0:
                print(f"[LASM]   {done}/{len(pending)}")


def score_file(per_question: list[dict], dry_run: bool,
               verdicts: dict[str, bool] | None = None) -> dict:
    """
    LASM per configuration for one dataset.

    Returns per-config counts plus `unresolved`: EM failures whose verdict is
    unknown. A LASM figure is only publishable when unresolved == 0; otherwise
    the number is a lower bound and must be labelled as one.
    """
    verdicts = verdicts if verdicts is not None else {}
    stats: dict[str, dict] = defaultdict(
        lambda: {"n": 0, "em": 0, "lasm": 0, "unresolved": 0})
    needed = 0
    cached = 0

    for q in per_question:
        gold = q.get("gold", [])
        question = q.get("question", "")
        for cfg, r in q.get("results", {}).items():
            pred = r.get("pred", []) or []
            s = stats[cfg]
            s["n"] += 1
            if em_set_strict(pred, gold):
                s["em"] += 1
                s["lasm"] += 1
                continue
            vk = verdict_key(question, pred, gold)
            if vk in verdicts:
                v = verdicts[vk]
            else:
                v, was_cached = _judge(question, pred, gold, dry_run)
                if was_cached:
                    cached += 1
                else:
                    # Uncached: a call was made (real run) or would be (dry run).
                    needed += 1
                if v is not None:
                    verdicts[vk] = v
            if v is None:
                s["unresolved"] += 1
            elif v:
                s["lasm"] += 1

    return {"configs": dict(stats), "calls_made": needed,
            "cache_hits": cached, "verdicts": verdicts}


def main() -> None:
    try:
        from dotenv import load_dotenv
        load_dotenv()
    except ImportError:
        pass

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--datasets", default="kgqagen,kgqagen_pool",
                    help="comma-separated; LASM is only defined for KGQAGen")
    ap.add_argument("--dry-run", action="store_true",
                    help="count uncached judge calls, spend nothing")
    ap.add_argument("--out", default="results/lasm_verdicts.json")
    ap.add_argument("--workers", type=int,
                    default=int(os.getenv("LASM_WORKERS", "16")))
    args = ap.parse_args()

    paths: list[str] = []
    for p in args.paths:
        paths.extend(sorted(glob.glob(p)) or [p])

    wanted = {d.strip() for d in args.datasets.split(",") if d.strip()}
    by_ds: dict[str, list[dict]] = {}
    for p in paths:
        with open(p) as f:
            blob = json.load(f)
        for ds, payload in blob.items():
            if ds in wanted and isinstance(payload, dict) and "per_question" in payload:
                pq = payload["per_question"]
                if ds not in by_ds or len(pq) > len(by_ds[ds]):
                    by_ds[ds] = pq
    if not by_ds:
        raise SystemExit(f"no {sorted(wanted)} results in the given files")

    verdicts: dict[str, bool] = {}
    if os.path.exists(args.out):
        with open(args.out) as f:
            verdicts = json.load(f).get("verdicts", {})
        print(f"[LASM] resuming from {len(verdicts)} stored verdicts")

    out: dict[str, dict] = {}
    for ds, pq in by_ds.items():
        if not args.dry_run:
            _prejudge(pq, verdicts, args.workers)
        res = score_file(pq, args.dry_run, verdicts)
        verdicts = res.pop("verdicts")
        out[ds] = res
        print(f"\n=== {ds} ({len(pq)} questions) ===")
        if args.dry_run:
            print(f"uncached judge calls required: {res['calls_made']}  "
                  f"(cache hits: {res['cache_hits']})")
        for cfg, s in sorted(res["configs"].items()):
            em = 100 * s["em"] / max(s["n"], 1)
            la = 100 * s["lasm"] / max(s["n"], 1)
            flag = f"  [{s['unresolved']} unresolved — LOWER BOUND]" if s["unresolved"] else ""
            print(f"  {cfg:<45} EM {em:5.1f}   LASM {la:5.1f}{flag}")

    if not args.dry_run:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        with open(args.out, "w") as f:
            json.dump({"judge_model": JUDGE_MODEL, "verdicts": verdicts,
                       "summary": out}, f, indent=2)
        print(f"\n[LASM] wrote {args.out} ({len(verdicts)} verdicts)")


if __name__ == "__main__":
    main()
