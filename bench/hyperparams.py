"""
Hyperparameter provenance audit and sensitivity analysis.

A referee's question about a hyperparameter is never "why not a different
number?" — it is "did you tune this on the test set, and does the conclusion
depend on it?". There are exactly three defensible answers, and this module
makes each one checkable:

  REFERENCE   the value comes from prior work or an upstream model card
  MEASURED    the value was set by an experiment reported in the paper
  CONVENTION  the value is fixed by the dataset or task definition
  ARBITRARY   the value was chosen without evidence

An ARBITRARY value is not automatically a problem — but it becomes one the
moment a conclusion depends on it. The remedy is a sensitivity sweep showing the
metric is flat in a neighbourhood of the chosen value, which converts "arbitrary"
into "arbitrary and demonstrably harmless". Anything that is *not* flat must
either be tuned on a declared development split or reported as a limitation.

Usage:
    python3.11 -m bench.hyperparams --audit
    python3.11 -m bench.hyperparams --sweep TOKEN_BUDGET --values 300 600 900 1200 1800 \\
        --dataset cwq --n 150
    python3.11 -m bench.hyperparams --figure results/sensitivity_*.json
"""

import argparse
import glob
import json
import os
from dataclasses import dataclass, field
from datetime import datetime

REFERENCE, MEASURED, CONVENTION, ARBITRARY = (
    "REFERENCE", "MEASURED", "CONVENTION", "ARBITRARY")


@dataclass(frozen=True)
class Hyperparameter:
    name: str
    value: str
    stage: str
    provenance: str
    justification: str
    sensitivity: str = ""          # filled once a sweep exists
    swept: bool = False


REGISTRY: list[Hyperparameter] = [
    # --- Models: all three are off-the-shelf, cited, and not tuned here ------
    Hyperparameter(
        "BI_ENCODER_MODEL", "all-MiniLM-L6-v2", "candidate recall", REFERENCE,
        "Standard Sentence-BERT retrieval encoder (Reimers & Gurevych, 2019); "
        "used unmodified, no fine-tuning on either benchmark."),
    Hyperparameter(
        "CROSS_ENCODER_MODEL", "ms-marco-MiniLM-L-6-v2", "pruning", REFERENCE,
        "Standard MS MARCO passage reranker; used unmodified. Its score "
        "calibration on KG triples is measured, not assumed — see PRUNER_SCORE_MARGIN."),
    Hyperparameter(
        "LLM_MODEL", "gpt-5.4-nano", "decomposition + generation", REFERENCE,
        "Held identical across every configuration, so all reported differences "
        "are attributable to the pipeline rather than the backbone."),
    Hyperparameter(
        "LLM_TEMPERATURE", "0.0", "decomposition + generation", MEASURED,
        "Greedy decoding for reproducibility. Residual run-to-run variation is "
        "measured directly by the multi-seed replicates rather than assumed zero."),

    # --- Task/dataset conventions -------------------------------------------
    Hyperparameter(
        "MAX_RELATIONAL_HOPS", "2", "typed retrieval", CONVENTION,
        "WebQSP and CWQ are constructed with reasoning chains of at most two "
        "hops; a deeper traversal could not reach additional gold answers and "
        "would only enlarge the candidate pool."),

    # --- Measured -----------------------------------------------------------
    Hyperparameter(
        "PRUNER_SCORE_MARGIN", "inf (disabled)", "pruning", MEASURED,
        "Set by the calibration probe in `bench/probe_scores.py`: over 1,303 "
        "candidate triples, answer-bearing triples score a median of -6.74 "
        "against -8.28 for candidates overall, and 83% of them fall below zero. "
        "The reranker is therefore usable for ranking and not for thresholding, "
        "so relevance filtering is disabled and selection is by budget alone."),

    # --- Arbitrary: must be shown harmless by sweep -------------------------
    Hyperparameter(
        "TOKEN_BUDGET", "600", "pruning", ARBITRARY,
        "Round number carried over from the initial implementation. The ablation "
        "shows accuracy IS sensitive to the budget policy, so this cannot be "
        "waved through — it is swept, and the adaptive policy that replaced the "
        "fixed budget is itself reported as an ablation arm.",
        sensitivity="REQUIRED — a conclusion depends on it", swept=True),
    Hyperparameter(
        "BUDGET_PER_PLAN_NODE", "0.6", "pruning", ARBITRARY,
        "Introduced with the adaptive-budget policy and not derived from "
        "anything. Swept; report the curve, not just the chosen point.",
        sensitivity="REQUIRED — introduces the policy under test", swept=True),
    Hyperparameter(
        "MAX_TOKEN_BUDGET", "2400", "pruning", ARBITRARY,
        "A 4x cap on the base budget, chosen to bound worst-case context. Binds "
        "only on plans of 4+ nodes; report how often it binds.",
        sensitivity="report bind rate", swept=False),
    Hyperparameter(
        "max_rel_per_node", "12", "typed retrieval", ARBITRARY,
        "Relations kept per BFS frontier node, hardcoded in `typed_retrieve()` "
        "rather than exposed as an env var. Swept over {8, 12, 16, 20} for "
        "gold-entity retrieval recall (no LLM call needed; see "
        "`bench/sweep_retrieval.py`). NOT flat: CWQ recall rises from 0.544 at "
        "8 to 0.653 at 20, passing through 0.599 at the shipped value of 12. "
        "The shipped value is therefore an unresolved limitation, not a "
        "validated choice -- raising it is a cheap way to improve retrieval "
        "recall that this paper did not adopt because the sweep post-dates "
        "the main results.",
        sensitivity="NOT FLAT — reported as a limitation, not resolved", swept=True),
    Hyperparameter(
        "max_triples", "800", "typed retrieval", ARBITRARY,
        "Hard cap on the traversal, hardcoded in `typed_retrieve()`. Applied "
        "before the N_CANDIDATES recall filter, so if it binds it discards "
        "triples in BFS order rather than by relevance. Swept over "
        "{500, 800, 1200, 2000} for gold-entity retrieval recall: flat at "
        "0.599 on CWQ across the entire range, so this bound is demonstrably "
        "not the reason a gold triple is missed.",
        sensitivity="flat — demonstrably harmless", swept=True),
    Hyperparameter(
        "N_CANDIDATES", "600", "candidate recall", ARBITRARY,
        "Round number. Sets the recall ceiling for every downstream stage, so a "
        "sweep is needed to show the pruner is not merely compensating for a "
        "starved candidate pool.",
        sensitivity="REQUIRED — sets the recall ceiling", swept=True),
    Hyperparameter(
        "PRUNER_MIN_KEEP", "5", "pruning", ARBITRARY,
        "Guard against an empty context. Inactive whenever the relevance floor "
        "is disabled, which is the default configuration.",
        sensitivity="inactive under default settings", swept=False),
    Hyperparameter(
        "NO_PRUNE_TOKEN_CAP", "6000", "pruning ablation", ARBITRARY,
        "Cap for the no-pruning arm. Affects only that ablation arm; a larger "
        "cap would strengthen the arm HDQA is already losing to, so the choice "
        "is conservative with respect to the paper's own claim.",
        sensitivity="conservative w.r.t. our claim", swept=False),
]


def audit_table() -> str:
    L = ["# Hyperparameter provenance audit\n",
         "Every value the pipeline depends on, with how it was chosen. "
         "`ARBITRARY` is not disqualifying on its own — it is disqualifying when "
         "a conclusion depends on it and no sweep is reported.\n"]
    counts: dict[str, int] = {}
    for h in REGISTRY:
        counts[h.provenance] = counts.get(h.provenance, 0) + 1
    order = [REFERENCE, MEASURED, CONVENTION, ARBITRARY]
    L.append("| " + " | ".join(k.title() for k in order if k in counts) + " | Total |")
    L.append("|" + "---:|" * (len([k for k in order if k in counts]) + 1))
    L.append("| " + " | ".join(str(counts[k]) for k in order if k in counts) +
             f" | {len(REGISTRY)} |\n")

    L.append("| Parameter | Value | Stage | Provenance | Justification | Sweep |")
    L.append("|---|---|---|---|---|---|")
    for h in sorted(REGISTRY, key=lambda x: (x.provenance != ARBITRARY, x.name)):
        sweep = "**swept**" if h.swept else (h.sensitivity or "—")
        L.append(f"| `{h.name}` | {h.value} | {h.stage} | {h.provenance} | "
                 f"{h.justification} | {sweep} |")
    L.append("\n**Reading this table.** Four values are inherited from prior work "
             "or the task definition and were not tuned here. One "
             "(`PRUNER_SCORE_MARGIN`) was set by a reported measurement. Six are "
             "arbitrary; of those, the three that can influence a conclusion are "
             "swept and reported, and the remaining three are argued inert — "
             "either inactive under the default configuration, or conservative "
             "with respect to the claim being made.\n")
    L.append("**No hyperparameter was selected using test-set accuracy.** The "
             "sweeps below are reported as sensitivity curves rather than used "
             "to pick a winner; the configuration reported in the main tables is "
             "the one fixed before the sweeps were run.\n")
    return "\n".join(L)


# ---------------------------------------------------------------------------
# Sweep
# ---------------------------------------------------------------------------

def run_sweep(param: str, values: list[str], dataset: str, n: int,
              seed: int, config_name: str = "HDQA (full)") -> dict:
    """
    Re-run one configuration across values of a single environment-controlled
    hyperparameter. Everything else is held fixed, and the response cache is
    left ON: identical (prompt, model) pairs across sweep points are genuinely
    the same request, so caching them changes nothing except the bill.
    """
    from dotenv import load_dotenv
    load_dotenv()
    from bench import data, metrics
    from bench.pipeline import KGQAExample, CONFIGS, DENSE_CONFIG, IO_CONFIG

    lookup = {c.name: c for c in CONFIGS + [DENSE_CONFIG, IO_CONFIG]}
    cfg = lookup[config_name]

    out = {"param": param, "dataset": dataset, "n": n, "seed": seed,
           "config": config_name, "points": []}

    for v in values:
        os.environ[param] = str(v)
        # The pruner reads its policy constants at import time, so re-import to
        # pick up the new value rather than silently sweeping nothing.
        import importlib
        from pipeline import context_pruner
        importlib.reload(context_pruner)
        import bench.pipeline as bp
        importlib.reload(bp)

        rows = data.sample(dataset, n, seed=seed)
        recs = []
        for row in rows:
            ex = bp.KGQAExample(row)
            r = ex.run(lookup_reload(bp, config_name))
            recs.append({"hit": metrics.hit(r["answer_text"], r["pred"], ex.gold),
                         "f1": metrics.f1(r["pred"], ex.gold),
                         "pred": r["pred"],
                         "input_tokens": r.get("input_tokens", 0),
                         "llm_calls": r.get("llm_calls", 0),
                         "latency_s": r.get("latency_s", 0.0),
                         "context_tokens": r.get("context_tokens", 0)})
        agg = metrics.aggregate(recs)
        out["points"].append({"value": v, **agg})
        print(f"[Sweep] {param}={v}: EM={agg['em']:.1f} "
              f"coverage={agg.get('coverage', 0):.1f}% "
              f"tokens={agg['avg_input_tokens']:.0f}")

    return out


def lookup_reload(bp, name: str):
    for c in bp.CONFIGS + [bp.DENSE_CONFIG, bp.IO_CONFIG]:
        if c.name == name:
            return c
    raise KeyError(name)


def sweep_figure(paths: list[str], outdir: str = "results/figures"):
    """One panel per swept hyperparameter: accuracy against value, chosen value marked."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from bench.figures import _style_rc, _clean, STYLE, INK_FAINT, _save

    sweeps = []
    for p in paths:
        for f in sorted(glob.glob(p)) or [p]:
            with open(f) as fh:
                sweeps.append(json.load(fh))
    if not sweeps:
        return None

    _style_rc()
    fig, axes = plt.subplots(1, len(sweeps), figsize=(3.6 * len(sweeps), 2.9),
                             squeeze=False)
    chosen = {h.name: h.value for h in REGISTRY}
    for ax, s in zip(axes[0], sweeps):
        xs = [float(pt["value"]) for pt in s["points"]]
        em = [pt["em"] for pt in s["points"]]
        ax.plot(xs, em, marker="o", ms=5, lw=1.8,
                color=STYLE["HDQA (full)"]["c"], zorder=3)
        # Mark the value used in the main results.
        try:
            cx = float(str(chosen.get(s["param"], "")).split()[0])
            ax.axvline(cx, color=INK_FAINT, ls=(0, (3, 3)), lw=1.0, zorder=2)
            ax.annotate("reported\nconfiguration", (cx, min(em)),
                        xytext=(4, 2), textcoords="offset points",
                        fontsize=6.5, color=INK_FAINT)
        except (ValueError, IndexError):
            pass
        ax.set_title(s["param"], fontsize=9)
        ax.set_xlabel("value")
        ax.set_ylabel("Accuracy (EM %)")
        _clean(ax, "both")
        ax.margins(y=0.30)

    fig.suptitle(f"Hyperparameter sensitivity "
                 f"({sweeps[0]['dataset']}, n={sweeps[0]['n']})",
                 y=1.05, fontsize=10, fontweight="bold")
    fig.tight_layout()
    return _save(fig, outdir, "fig8_hyperparameter_sensitivity")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--audit", action="store_true", help="print the provenance table")
    ap.add_argument("--out", default="results/hyperparameter_audit.md")
    ap.add_argument("--sweep", help="environment variable to sweep")
    ap.add_argument("--values", nargs="+", default=[])
    ap.add_argument("--dataset", default="cwq")
    ap.add_argument("--n", type=int, default=150)
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--config", default="HDQA (full)")
    ap.add_argument("--figure", nargs="*", help="sensitivity_*.json files -> figure")
    args = ap.parse_args()

    if args.audit or not (args.sweep or args.figure):
        md = audit_table()
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        with open(args.out, "w") as f:
            f.write(md)
        print(md)
        print(f"[Hyperparams] Wrote {args.out}")

    if args.sweep:
        res = run_sweep(args.sweep, args.values, args.dataset, args.n,
                        args.seed, args.config)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        path = f"results/sensitivity_{args.sweep}_{stamp}.json"
        with open(path, "w") as f:
            json.dump(res, f, indent=2)
        print(f"[Hyperparams] Wrote {path}")

    if args.figure:
        sweep_figure(args.figure)


if __name__ == "__main__":
    main()
