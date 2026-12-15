"""
Cross-family independent LLM-as-Judge scorer for DCM LoCoMo & LongMemEval-S.

Reads Qwen/Qwen3.8-27B reader predictions from:
  - results/qwen_dcm_locomo.json
  - results/qwen_dcm_longmemeval.json

Scores every non-adversarial prediction using OpenAI `gpt-6-luna` (a different
model family from Qwen/Qwen3.8-27B) and computes:
  - Independent-judge accuracy J_indep (overall + per category/question type)
  - Self-judge accuracy J_self (Qwen judging Qwen)
  - Self-judge inflation delta (J_self - J_indep)
  - Inter-judge % agreement and Cohen's kappa

Reads OPENAI_API_KEY from environment (never hardcoded).
Saves updated summary + per-question verdicts to results/dcm_independent_judge_summary.json.
"""

from __future__ import annotations

import concurrent.futures
import json
import os
import statistics
import time
from collections import defaultdict
from pathlib import Path

from openai import OpenAI

RESULTS = Path(__file__).resolve().parent.parent / "results"
MODEL = os.getenv("JUDGE_MODEL", "gpt-6-luna")

JUDGE_SYSTEM = """You are a strict grading assistant. Given a question, a gold reference answer, and a model's predicted answer, decide whether the predicted answer is semantically correct with respect to the gold answer.
Reply with ONLY one word: CORRECT or INCORRECT."""


def cohens_kappa(y1: list[int], y2: list[int]) -> float:
    n = len(y1)
    if n == 0:
        return 0.0
    agree = sum(a == b for a, b in zip(y1, y2)) / n
    p1_1 = sum(y1) / n
    p2_1 = sum(y2) / n
    pe = p1_1 * p2_1 + (1 - p1_1) * (1 - p2_1)
    if abs(1 - pe) < 1e-12:
        return 1.0 if agree == 1.0 else 0.0
    return round((agree - pe) / (1 - pe), 3)


def judge_one(client: OpenAI, item: dict) -> int:
    q = item["question"]
    gold = str(item["gold"])
    pred = str(item["pred"])
    user = f"Question: {q}\nGold answer: {gold}\nPredicted answer: {pred}\nVerdict:"
    try:
        try:
            resp = client.chat.completions.create(
                model=MODEL,
                messages=[
                    {"role": "system", "content": JUDGE_SYSTEM},
                    {"role": "user", "content": user},
                ],
                max_completion_tokens=256,
                reasoning_effort="low",
            )
        except Exception:
            resp = client.chat.completions.create(
                model=MODEL,
                messages=[
                    {"role": "system", "content": JUDGE_SYSTEM},
                    {"role": "user", "content": user},
                ],
                max_completion_tokens=256,
            )
        txt = (resp.choices[0].message.content or "").strip().upper()
        return 1 if ("CORRECT" in txt and "INCORRECT" not in txt) else 0
    except Exception as e:
        # AUDIT FIX: a failed API call used to be returned as 0 (= INCORRECT), silently
        # biasing J_indep, agreement and kappa. Return None and exclude from statistics.
        print(f"[Judge] API failure, item excluded: {type(e).__name__}: {str(e)[:120]}", flush=True)
        return None


def score_file(client: OpenAI, path: Path, group_key: str, skip_adversarial: bool = False) -> dict:
    blob = json.loads(path.read_text())
    rows = blob["per_question"]
    to_judge = [r for r in rows if not (skip_adversarial and r.get("is_adversarial"))]
    t0 = time.time()
    print(f"[Judge] Scoring {len(to_judge)} items in {path.name} with {MODEL}...", flush=True)

    with concurrent.futures.ThreadPoolExecutor(max_workers=12) as ex:
        verdicts = list(ex.map(lambda r: judge_one(client, r), to_judge))

    n_failed = sum(1 for v in verdicts if v is None)
    for r, v in zip(to_judge, verdicts):
        r["judge_indep_luna"] = v
    # Only items with a successful independent verdict enter the statistics.
    to_judge = [r for r in to_judge if r["judge_indep_luna"] is not None]
    if n_failed:
        print(f"[Judge] WARNING: {n_failed} judge calls failed and were excluded from stats.", flush=True)

    # Save enriched JSON back
    path.write_text(json.dumps(blob, indent=2))

    y_self = [int(r["judge_self_qwen"]) for r in to_judge]
    y_ind = [int(r["judge_indep_luna"]) for r in to_judge]
    pct_agree = round(100 * sum(a == b for a, b in zip(y_self, y_ind)) / max(len(y_self), 1), 1)
    kappa = cohens_kappa(y_self, y_ind)

    by_grp = defaultdict(list)
    for r in to_judge:
        by_grp[r[group_key]].append(r)

    grp_stats = {}
    for g, sub in sorted(by_grp.items()):
        s_y = [int(r["judge_self_qwen"]) for r in sub]
        i_y = [int(r["judge_indep_luna"]) for r in sub]
        grp_stats[g] = {
            "n": len(sub),
            "token_f1": round(statistics.mean(r["token_f1"] for r in sub), 2),
            "j_self_qwen": round(100 * statistics.mean(s_y), 2),
            "j_indep_luna": round(100 * statistics.mean(i_y), 2),
            "delta_self_minus_indep": round(100 * (statistics.mean(s_y) - statistics.mean(i_y)), 2),
            "agree_pct": round(100 * sum(a == b for a, b in zip(s_y, i_y)) / len(sub), 1),
            "kappa": cohens_kappa(s_y, i_y),
        }

    overall = {
        "n": len(to_judge),
        "token_f1": round(statistics.mean(r["token_f1"] for r in to_judge), 2),
        "j_self_qwen": round(100 * statistics.mean(y_self), 2),
        "j_indep_luna": round(100 * statistics.mean(y_ind), 2),
        "delta_self_minus_indep": round(100 * (statistics.mean(y_self) - statistics.mean(y_ind)), 2),
        "agree_pct": pct_agree,
        "kappa": kappa,
        "elapsed_s": round(time.time() - t0, 1),
    }
    print(f"  [{path.name}] overall={overall}", flush=True)
    return {"overall": overall, "by_group": grp_stats}


def main():
    api_key = os.environ.get("OPENAI_API_KEY")
    assert api_key and api_key.startswith("sk-"), "Set OPENAI_API_KEY in env"
    client = OpenAI(api_key=api_key, timeout=60.0, max_retries=5)

    out = {"judge_model": MODEL, "reader_model": "Qwen/Qwen3.8-27B"}
    p_loco = RESULTS / "qwen_dcm_locomo.json"
    p_lme = RESULTS / "qwen_dcm_longmemeval.json"
    if p_loco.exists():
        out["locomo"] = score_file(client, p_loco, "category", skip_adversarial=True)
    if p_lme.exists():
        out["longmemeval"] = score_file(client, p_lme, "question_type", skip_adversarial=False)

    out_path = RESULTS / "dcm_independent_judge_summary.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\n[Done] Wrote {out_path}")


if __name__ == "__main__":
    main()
