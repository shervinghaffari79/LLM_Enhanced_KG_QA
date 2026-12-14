"""
Cross-family judge for the v2 DCM-vs-flat-memory comparison (LoCoMo n = 307 answerable, LongMemEval subset n = 144).

The v2 accuracies used the Qwen self-judge.  This script re-judges BOTH arms (DCM `pred` and flat-RAG `flat_pred`) with a judge from
a different model family (gpt-6-luna, same grading prompt for both arms), so the DCM-vs-flat contrast can be reported under an
independent judge, with Cohen's kappa against the self-judge and the cluster-aware statistics of `bench/strict_rescore.py`.

    OPENAI_API_KEY=sk-proxy-injected python bench/judge_dcm_flat_luna.py        # the key is injected by the sandbox proxy; never put a real key here

Outputs results/v2/dcm_independent_judge_v2.json.  A failed judge call is excluded pairwise (never scored as INCORRECT).
Cost: ~900 short judge calls.
"""
from __future__ import annotations

import concurrent.futures
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "bench"))

from openai import OpenAI                                                       # noqa: E402
from bench.judge_dcm_with_luna import JUDGE_SYSTEM, MODEL, cohens_kappa         # noqa: E402
from bench.strict_rescore import _cluster_boot, mcnemar_exact, mde             # noqa: E402

R2 = ROOT / "results" / "v2"


def judge(client: OpenAI, q: str, gold: str, pred: str) -> int | None:
    user = f"Question: {q}\nGold answer: {gold}\nPredicted answer: {pred}\nVerdict:"
    for attempt in range(3):
        try:
            try:
                r = client.chat.completions.create(model=MODEL, messages=[{"role": "system", "content": JUDGE_SYSTEM}, {"role": "user", "content": user}],
                                                   max_completion_tokens=256, reasoning_effort="low")
            except Exception:
                r = client.chat.completions.create(model=MODEL, messages=[{"role": "system", "content": JUDGE_SYSTEM}, {"role": "user", "content": user}],
                                                   max_completion_tokens=256)
            txt = (r.choices[0].message.content or "").strip().upper()
            if not txt:
                continue
            return 1 if ("CORRECT" in txt and "INCORRECT" not in txt) else 0
        except Exception as e:                                                  # noqa: BLE001
            print(f"[judge] attempt {attempt + 1} failed: {type(e).__name__}: {str(e)[:100]}", flush=True)
            time.sleep(2 * (attempt + 1))
    return None


def run_file(client: OpenAI, fname: str, group_key: str, skip_adv: bool) -> dict:
    rows = json.loads((R2 / fname).read_text())["per_question"]
    rows = [r for r in rows if not (skip_adv and r.get("is_adversarial"))]
    t0 = time.time()
    jobs = [(i, arm) for i in range(len(rows)) for arm in ("dcm", "flat")]
    with concurrent.futures.ThreadPoolExecutor(max_workers=12) as ex:
        res = list(ex.map(lambda ja: judge(client, rows[ja[0]]["question"], str(rows[ja[0]]["gold"]),
                                           str(rows[ja[0]]["pred"] if ja[1] == "dcm" else rows[ja[0]]["flat_pred"])), jobs))
    verd = {(i, arm): v for (i, arm), v in zip(jobs, res)}
    pairs = [(i, verd[(i, "dcm")], verd[(i, "flat")]) for i in range(len(rows)) if verd[(i, "dcm")] is not None and verd[(i, "flat")] is not None]
    n_fail = len(rows) - len(pairs)
    a = [p[1] for p in pairs]
    b = [p[2] for p in pairs]
    self_a = [int(rows[p[0]]["judge_self_qwen"]) for p in pairs]
    self_b = [int(rows[p[0]]["flat_judge_self_qwen"]) for p in pairs]
    n = len(pairs)
    t = mcnemar_exact([float(x) for x in a], [float(x) for x in b])
    t_self = mcnemar_exact([float(x) for x in self_a], [float(x) for x in self_b])
    psi = (t["a_only"] + t["b_only"]) / max(n, 1)
    out = {"n": n, "n_failed_pairs": n_fail, "judge": MODEL, "elapsed_s": round(time.time() - t0, 1),
           "indep": {"dcm_acc": round(100 * sum(a) / n, 1), "flat_acc": round(100 * sum(b) / n, 1), **t,
                     "mde_pp_80": None if mde(n, psi) is None else round(100 * mde(n, psi), 1)},
           "self": {"dcm_acc": round(100 * sum(self_a) / n, 1), "flat_acc": round(100 * sum(self_b) / n, 1), **t_self},
           "agreement_with_self_judge": {"dcm_pct": round(100 * sum(x == y for x, y in zip(a, self_a)) / n, 1), "dcm_kappa": cohens_kappa(self_a, a),
                                         "flat_pct": round(100 * sum(x == y for x, y in zip(b, self_b)) / n, 1), "flat_kappa": cohens_kappa(self_b, b)},
           "by_group": {}}
    groups = sorted({rows[p[0]][group_key] for p in pairs})
    for g in groups:
        pg = [p for p in pairs if rows[p[0]][group_key] == g]
        out["by_group"][g] = {"n": len(pg), "dcm": round(100 * sum(p[1] for p in pg) / len(pg), 1), "flat": round(100 * sum(p[2] for p in pg) / len(pg), 1)}
    if group_key == "category":                       # LoCoMo: questions of one conversation share a memory store -> cluster bootstrap
        by_conv: dict[str, list[float]] = {}
        for i, x, y in pairs:
            by_conv.setdefault(rows[i]["conv_id"], []).append(float(x - y))
        m, lo, hi = _cluster_boot(by_conv)
        out["indep"]["cluster_bootstrap_diff_pp"] = {"mean": round(100 * m, 2), "ci95": [round(100 * lo, 2), round(100 * hi, 2)], "n_conv": len(by_conv)}
    out["verdicts"] = [{"i": rows[i].get("question_id") or rows[i].get("conv_id"), "q": rows[i]["question"][:80], "dcm": x, "flat": y} for i, x, y in pairs]
    return out


def main():
    client = OpenAI(api_key=os.getenv("OPENAI_API_KEY", "sk-proxy-injected"), timeout=60.0, max_retries=2)
    res = {"locomo": run_file(client, "qwen_dcm_locomo.json", "category", skip_adv=True),
           "longmemeval": run_file(client, "qwen_dcm_longmemeval.json", "question_type", skip_adv=False)}
    (R2 / "dcm_independent_judge_v2.json").write_text(json.dumps(res, indent=1))
    for k, v in res.items():
        print(f"{k}: n={v['n']} (failed pairs {v['n_failed_pairs']})  independent judge DCM {v['indep']['dcm_acc']} vs flat {v['indep']['flat_acc']} "
              f"({v['indep']['a_only']}:{v['indep']['b_only']}, p={v['indep']['p']:.3g}, MDE {v['indep']['mde_pp_80']} pp); self-judge DCM {v['self']['dcm_acc']} vs flat {v['self']['flat_acc']}; "
              f"kappa vs self {v['agreement_with_self_judge']['dcm_kappa']}/{v['agreement_with_self_judge']['flat_kappa']}")
        if "cluster_bootstrap_diff_pp" in v["indep"]:
            print("   cluster bootstrap diff (pp):", v["indep"]["cluster_bootstrap_diff_pp"])
        print("   by group:", v["by_group"])


if __name__ == "__main__":
    main()
