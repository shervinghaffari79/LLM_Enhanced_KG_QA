"""
Cross-encoder score calibration probe.

Establishes whether the reranker's *absolute* scores can be used as a relevance
threshold on short KG triples, or only as a ranking signal. The answer decides
whether the context pruner may apply a score floor at all.

Method: for a sample of questions, score every candidate triple against the
question, then split the scores by whether the triple's surface form contains a
gold answer string. If answer-bearing triples were separable by an absolute
threshold, a floor would be safe; if they are merely ranked higher while still
sitting deep in the negative range, any absolute floor discards evidence.

Result on CWQ (n=12 questions, 1,303 candidate triples, ms-marco-MiniLM-L-6-v2):

    all candidates    p50 = -8.28   p90 = -0.82   frac >= 0 :  8.7%
    gold-bearing      p50 = -6.74   p90 = +3.29   frac >= 0 : 17.3%

83% of answer-bearing triples score below zero, so the model is a usable ranker
and an unusable classifier here. `pipeline/context_pruner.py` therefore defaults
to no relevance floor and selects by adaptive token budget alone.

Usage:
    python3.11 -m bench.probe_scores --dataset cwq --n 12
"""

import argparse

import numpy as np
from dotenv import load_dotenv

load_dotenv()

from bench import data
from bench.pipeline import KGQAExample, Config
from pipeline.context_pruner import _get_cross_encoder

PCTILES = [1, 5, 10, 25, 50, 75, 90, 95, 99]


def probe(dataset: str, n: int, seed: int) -> dict:
    rows = data.sample(dataset, n, seed=seed)
    ce = _get_cross_encoder()
    # Retrieval without decomposition so the probe costs no LLM calls.
    cfg = Config("probe", use_decomposition=False, use_typed=True, use_pruning=True)

    all_scores: list[float] = []
    gold_scores: list[float] = []
    for row in rows:
        ex = KGQAExample(row)
        cand, _plan = ex._candidate_strings(cfg)
        if not cand:
            continue
        scores = ce.predict([(ex.question, t) for t in cand]).tolist()
        all_scores.extend(scores)
        for s, t in zip(scores, cand):
            if any(g and g.lower() in t.lower() for g in ex.gold):
                gold_scores.append(s)

    return {"all": np.array(all_scores), "gold": np.array(gold_scores)}


def report(res: dict) -> None:
    for label, arr in (("ALL candidate triples", res["all"]),
                       ("GOLD-BEARING triples", res["gold"])):
        print(f"\n{label}  n={len(arr)}")
        if not len(arr):
            continue
        for q in PCTILES:
            print(f"   p{q:<3} {np.percentile(arr, q):8.3f}")
        for thr in (0.0, -5.0, -8.0):
            print(f"   frac >= {thr:5.1f}: {(arr >= thr).mean():7.3%}")

    if len(res["gold"]):
        kept = (res["gold"] >= 0).mean()
        print(f"\nAn absolute floor at 0.0 would discard {1 - kept:.1%} of "
              f"answer-bearing triples — use ranking, not thresholding.")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", default="cwq")
    ap.add_argument("--n", type=int, default=12)
    ap.add_argument("--seed", type=int, default=13)
    args = ap.parse_args()
    report(probe(args.dataset, args.n, args.seed))


if __name__ == "__main__":
    main()
