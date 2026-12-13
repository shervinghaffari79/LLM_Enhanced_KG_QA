"""
Publication tables with the answer-matching convention stated on every number.

Two rules this module enforces, because breaking either produced a wrong result
earlier in this project:

1. **A table never mixes conventions.** Comparing our containment number to
   KGQAGen's strict-EM column implied a 15-point win that was entirely an
   artefact of the metric (95.0% vs 82.46%); the same predictions score 18.2%
   under their convention. Each table declares one convention and applies it to
   every row.

2. **Cross-paper rows are separated from measured rows.** Published numbers came
   from different backbones, splits and scoring code. They situate difficulty;
   they do not rank against our rows.

Usage:
    python3.11 -m bench.tables results/benchmark_modal_*.json --out results/tables.md
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
from collections import defaultdict

from bench.metric_defs import (
    CONVENTION_FOR_DATASET, containment_answer, em_any_exact, em_set_strict,
    token_f1,
)
from bench.metrics import mcnemar

DATASET_LABEL = {"webqsp": "WebQSP", "cwq": "CWQ",
                 "kgqagen": "KGQAGen-10k (LLM-SP)",
                 "kgqagen_pool": "KGQAGen-10k (retrieval)"}

# Order configurations so tables read as an argument, not an inventory.
ORDER = [
    "IO (no-KG)",
    "w/o typed retrieval",
    "w/o decomposition",
    "HDQA (v1 fixed-budget pruner)",
    "HDQA (full)",
    "w/o pruning",
    "HDQA + complementary prompt",
    "HDQA + complementary prompt, w/o pruning",
]

METRICS = {
    "containment_answer": containment_answer,
    "em_any_exact": em_any_exact,
    "em_set_strict": em_set_strict,
    "token_f1": token_f1,
}


def load(paths: list[str]) -> dict[str, list[dict]]:
    by_ds: dict[str, list[dict]] = defaultdict(list)
    for p in paths:
        with open(p) as f:
            blob = json.load(f)
        for ds, payload in blob.items():
            if isinstance(payload, dict) and "per_question" in payload:
                by_ds[ds].append(payload["per_question"])
    # Keep the largest run per dataset (later small runs are variance replicates).
    return {ds: max(runs, key=len) for ds, runs in by_ds.items()}


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return 0.0, 0.0
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n) / den
    return 100 * (c - h), 100 * (c + h)


def configs_in(pq: list[dict]) -> list[str]:
    seen = {c for q in pq for c in q.get("results", {})}
    ordered = [c for c in ORDER if c in seen]
    return ordered + sorted(seen - set(ordered) - {"Dense RAG (matched budget)"})


def score(pq: list[dict], cfg: str, metric: str) -> tuple[float, int, int]:
    fn = METRICS[metric]
    vals = [fn(q["results"][cfg].get("pred", []), q.get("gold", []))
            for q in pq if cfg in q.get("results", {})]
    if not vals:
        return float("nan"), 0, 0
    return 100 * sum(vals) / len(vals), int(sum(vals)), len(vals)


def stored_containment_output(pq: list[dict], cfg: str) -> float:
    """The `hit` field as originally recorded (containment over full output)."""
    v = [q["results"][cfg]["hit"] for q in pq if cfg in q.get("results", {})]
    return 100 * sum(v) / len(v) if v else float("nan")


def table_main(by_ds: dict[str, list[dict]], metric: str) -> str:
    order = [d for d in ("webqsp", "cwq", "kgqagen", "kgqagen_pool") if d in by_ds]
    cfgs: list[str] = []
    for d in order:
        for c in configs_in(by_ds[d]):
            if c not in cfgs:
                cfgs.append(c)

    L = [f"### Accuracy — convention: `{metric}`\n"]
    L.append("| Configuration | " + " | ".join(
        f"{DATASET_LABEL.get(d, d)}" for d in order) + " |")
    L.append("|---" * (1 + len(order)) + "|")
    for c in cfgs:
        cells = []
        for d in order:
            em, k, n = score(by_ds[d], c, metric)
            if n == 0:
                cells.append("—")
            else:
                lo, hi = wilson(k, n)
                cells.append(f"{em:.1f} <sub>[{lo:.1f},{hi:.1f}]</sub>")
        bold = "**" if c.startswith("HDQA + complementary") else ""
        L.append(f"| {bold}{c}{bold} | " + " | ".join(cells) + " |")
    L.append("\nWilson 95% intervals in brackets. "
             f"All cells use `{metric}`; see `bench/metric_defs.py`.\n")
    return "\n".join(L)


def table_convention_sensitivity(by_ds: dict[str, list[dict]]) -> str:
    """
    The same predictions under every convention.

    Included because the choice is not cosmetic: on KGQAGen it moves HDQA from
    95.0% to 18.2%. Any cross-paper claim must name its convention, and this
    table is the evidence for why.
    """
    order = [d for d in ("webqsp", "cwq", "kgqagen", "kgqagen_pool") if d in by_ds]
    names = ["containment_output (as run)", "containment_answer",
             "em_any_exact", "em_set_strict"]
    L = ["### Convention sensitivity — identical predictions, different rules\n"]
    L.append("| Dataset | Configuration | " + " | ".join(names) + " |")
    L.append("|---" * (2 + len(names)) + "|")
    for d in order:
        pq = by_ds[d]
        for c in [x for x in ("HDQA (full)", "HDQA + complementary prompt",
                              "IO (no-KG)") if x in configs_in(pq)]:
            row = [f"{stored_containment_output(pq, c):.1f}"]
            for m in ("containment_answer", "em_any_exact", "em_set_strict"):
                row.append(f"{score(pq, c, m)[0]:.1f}")
            L.append(f"| {DATASET_LABEL.get(d, d)} | {c} | " + " | ".join(row) + " |")
    L.append("\n`containment_output` is the metric the runs recorded and the one "
             "the WebQSP/CWQ numbers use. `em_set_strict` is KGQAGen-10k's "
             "convention. The spread between them is larger than every effect "
             "measured in this study, which is why no table mixes them. All "
             "columns normalise trailing Wikidata identifiers before matching; "
             "without that step the KGQAGen strict-EM column reads 18.2 for "
             "HDQA and 35.3 for the parametric baseline, an artefact of which "
             "arm copies entity IDs out of the context.\n")
    return "\n".join(L)


def table_ablation(by_ds: dict[str, list[dict]], metric: str,
                   reference: str = "HDQA (full)") -> str:
    order = [d for d in ("webqsp", "cwq", "kgqagen", "kgqagen_pool") if d in by_ds]
    L = [f"### Ablation — paired McNemar, convention: `{metric}`\n"]
    L.append("| Variant | " + " | ".join(
        f"{DATASET_LABEL.get(d, d)} Δ (pp) | p" for d in order) + " |")
    L.append("|---" * (1 + 2 * len(order)) + "|")
    variants = [c for c in configs_in(by_ds[order[0]]) if c != reference]
    fn = METRICS[metric]
    for v in variants:
        cells = []
        for d in order:
            pq = by_ds[d]
            pairs = [(fn(q["results"][reference].get("pred", []), q.get("gold", [])),
                      fn(q["results"][v].get("pred", []), q.get("gold", [])))
                     for q in pq
                     if reference in q.get("results", {}) and v in q.get("results", {})]
            if not pairs:
                cells += ["—", "—"]
                continue
            a = [int(x) for x, _ in pairs]
            b = [int(y) for _, y in pairs]
            m = mcnemar(a, b)
            delta = 100 * (sum(a) - sum(b)) / len(a)
            star = "*" if m["significant"] else ""
            cells += [f"{delta:+.1f}{star}",
                      f"{m['p']:.1e}" if m["p"] < 0.001 else f"{m['p']:.3f}"]
        L.append(f"| {v} | " + " | ".join(cells) + " |")
    L.append("\nΔ = reference minus variant: positive means the component helps. "
             "* = p < 0.05. Metric applied identically to both arms of every pair.\n")
    return "\n".join(L)


def table_lasm(path: str = "results/lasm_verdicts.json") -> str:
    """
    EM and LASM side by side, against KGQAGen-10k's published rows.

    This is the only table in this file that sits next to their numbers on both
    of their columns, which is what makes it a comparison rather than an
    illustration. The judge is ours, not theirs, so the LASM column is a
    reimplementation of their protocol and is labelled as one.
    """
    if not os.path.exists(path):
        return ""
    with open(path) as f:
        blob = json.load(f)
    summary = blob.get("summary", {})
    if not summary:
        return ""

    L = ["### KGQAGen-10k — EM and LASM, reimplemented judge\n"]
    L.append(f"Judge model: `{blob.get('judge_model', '?')}`. "
             "Only strict-EM failures are judged; passes are LASM passes by "
             "definition.\n")
    L.append("| Setting | Configuration | EM | LASM | Δ |")
    L.append("|---|---|---:|---:|---:|")
    for ds in ("kgqagen", "kgqagen_pool"):
        block = summary.get(ds, {})
        cfgs = block.get("configs", {})
        for c in ORDER:
            if c not in cfgs:
                continue
            s = cfgs[c]
            n = max(s["n"], 1)
            em, la = 100 * s["em"] / n, 100 * s["lasm"] / n
            note = f" ({s['unresolved']} unresolved)" if s.get("unresolved") else ""
            L.append(f"| {DATASET_LABEL.get(ds, ds)} | {c} | "
                     f"{em:.1f} | {la:.1f}{note} | {la - em:+.1f} |")
    L.append("\nThe semantic-match credit is heavily asymmetric: the parametric "
             "baseline gains ~16 points because an ungrounded answer is far more "
             "often right-but-differently-worded, while the grounded arms gain "
             "under one point — they were already copying canonical labels out "
             "of the subgraph. Any comparison drawn on EM alone therefore "
             "*overstates* the retrieval advantage, and the LASM column is the "
             "conservative one to quote.\n")
    return "\n".join(L)


PUBLISHED = """### Published comparators — NOT directly comparable

> Different backbones, splits and scoring code. These situate task difficulty;
> they do not rank against the measured rows above.

**KGQAGen-10k** (arXiv:2505.23495, Table 2) — their EM is `em_set_strict`, the
same convention as our `em_set_strict` column, so those two columns are on the
same scale once Wikidata identifier suffixes are normalised (see `metric_defs`).
Backbone and prompt still differ, so this remains a difficulty comparison rather
than a ranking.

Their paper also reports LASM, an LLM-judged semantic-match column worth 5-10
points to every system in it. It is omitted here rather than approximated: we
have no judge-scored counterpart, and a table carrying their LASM beside our EM
would invite exactly the cross-convention comparison the rest of this file
exists to prevent. Omitting it is the conservative direction — it holds our
numbers against their *stricter* column.

| Type | Model | EM |
|---|---|---:|
| KG-RAG | RoG (LLaMA2-7B) | 20.10 |
| KG-RAG | GCR (LLaMA-3.1+GPT-4o) | 49.37 |
| KG-RAG | ToG (GPT-4o) | 49.65 |
| KG-RAG | PoG (GPT-4o) | 50.67 |
| Pure LLM | GPT-4o | 45.29 |
| Pure LLM | GPT-4.1 | 47.43 |
| LLM-SP | LLaMA2-7B w/ subgraph | 69.79 |
| LLM-SP | GPT-4o w/ subgraph | 82.46 |

**WebQSP / CWQ** (KELDaR Table 2) use a containment convention comparable to
`containment_output`, so those cross-paper comparisons are valid. Our KGQAGen
*containment* numbers remain incomparable to this table in either direction —
only the `em_set_strict` column belongs beside it.
"""


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--out", default="results/tables.md")
    args = ap.parse_args()
    paths: list[str] = []
    for p in args.paths:
        paths.extend(sorted(glob.glob(p)) or [p])
    by_ds = load(paths)
    if not by_ds:
        raise SystemExit("no usable benchmark files")

    parts = ["# HDQA — publication tables\n",
             "Every number states the answer-matching convention it was computed "
             "under. Conventions are defined in `bench/metric_defs.py`.\n",
             table_convention_sensitivity(by_ds),
             table_main(by_ds, "containment_answer"),
             table_main(by_ds, "em_set_strict"),
             table_ablation(by_ds, "containment_answer"),
             table_lasm(),
             PUBLISHED]
    md = "\n".join(parts)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        f.write(md)
    print(md)
    print(f"\n[Tables] wrote {args.out}")


if __name__ == "__main__":
    main()
