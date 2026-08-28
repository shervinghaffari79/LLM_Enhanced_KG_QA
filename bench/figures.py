"""
Publication figures for the HDQA evaluation.

Every figure is generated from the same benchmark records as the tables in
`bench/analysis.py`, so a number in the text, a cell in a table, and a mark in a
figure can never disagree.

Design decisions that are deliberate, not defaults:

* **Both datasets appear side by side in every figure.** WebQSP and CWQ disagree
  about which components help, and that disagreement is a finding — putting the
  panels adjacent makes it legible instead of forcing a reader to hold one page
  in memory while looking at another.
* **Colour is assigned per configuration and fixed across all figures.** A
  configuration keeps its hue whether or not other configurations are present, so
  colour never encodes rank. Palette slots are taken in fixed order from a
  CVD-validated categorical set (worst adjacent ΔE 9.1 protan, 19.6 normal).
* **Every mark is also direct-labelled or hatched.** Journals print in greyscale
  and readers have colour-vision deficiencies; identity never rests on hue alone.
* **No dual axes anywhere.** Where two measures of different scale matter
  (accuracy and cost), they get two panels or one scatter, never two y-scales.

Usage:
    python3.11 -m bench.figures results/benchmark_*.json --outdir results/figures
"""

import argparse
import glob
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from bench.analysis import (
    load_runs, derive_all, config_names, records_for, ablation_table,
    risk_coverage, pareto, provenance, stratified, REFERENCE,
)

# --- Validated categorical palette (light surface), taken in fixed order ------
PALETTE = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100",
           "#e87ba4", "#008300", "#4a3aa7", "#e34948"]
INK = "#0b0b0b"
INK_SOFT = "#52514e"
INK_FAINT = "#8a8983"
GRID = "#e3e2dd"
SURFACE = "#fcfcfb"

# Stable configuration -> slot mapping. Colour follows the entity, never its
# rank, so adding or removing a configuration never repaints the others.
CONFIG_ORDER = [
    "HDQA (full)",
    "w/o decomposition",
    "w/o typed retrieval",
    "w/o pruning",
    "Dense RAG (matched budget)",
    "HDQA (v1 fixed-budget pruner)",
    "IO (no-KG)",
]
MARKERS = ["o", "s", "^", "D", "v", "P", "X", "*"]
HATCHES = ["", "///", "...", "\\\\\\", "xxx", "|||", "---", "+++"]

DATASET_TITLE = {"webqsp": "WebQSP", "cwq": "CWQ"}


def _slot(name: str) -> int:
    """Stable index for a configuration; cascades inherit their base's slot."""
    base = name.replace(" + cascade", "")
    if base in CONFIG_ORDER:
        return CONFIG_ORDER.index(base)
    return (len(CONFIG_ORDER) + abs(hash(base)) % 3) % len(PALETTE)


def color_for(name: str) -> str:
    return PALETTE[_slot(name) % len(PALETTE)]


def marker_for(name: str) -> str:
    # A cascade is the same entity under a different policy: same hue, hollow marker.
    return MARKERS[_slot(name) % len(MARKERS)]


def short(name: str) -> str:
    return (name.replace("Dense RAG (matched budget)", "Dense RAG")
                .replace("HDQA (v1 fixed-budget pruner)", "HDQA (v1 pruner)")
                .replace("w/o typed retrieval", "w/o typed")
                .replace("w/o decomposition", "w/o decomp")
                .replace(" + cascade", "+casc")
                .replace("IO (no-KG)", "IO (no-KG)"))


def _style():
    plt.rcParams.update({
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
        "font.size": 8.5,
        "font.family": "DejaVu Sans",
        "axes.labelsize": 8.5,
        "axes.titlesize": 9.5,
        "axes.titleweight": "bold",
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 8,
        "axes.edgecolor": INK_FAINT,
        "axes.linewidth": 0.6,
        "xtick.color": INK_SOFT,
        "ytick.color": INK_SOFT,
        "axes.labelcolor": INK,
        "text.color": INK,
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "legend.frameon": False,
        "figure.dpi": 140,
    })


def _clean(ax, grid_axis="y"):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, axis=grid_axis, zorder=0)
    ax.set_axisbelow(True)


def _place_labels(ax, items, min_sep_px=13.0):
    """
    Direct-label scatter points without overlaps.

    Places each label above its mark, flipping to below (then further out) when
    that slot is already occupied within `min_sep_px` on screen. Direct labels
    are mandatory on these scatters — the all-pairs colour floor means hue alone
    is not sufficient identity — so they have to be placed, not skipped.
    """
    ax.figure.canvas.draw()
    # Seed the occupancy map with the marks themselves: a label flipped away
    # from one neighbour must not land on top of another neighbour's marker.
    placed: list[tuple[float, float]] = [
        tuple(ax.transData.transform((x, y))) for x, y, _t, _c in items
    ]
    for x, y, text, color in sorted(items, key=lambda t: (-t[1], t[0])):
        px, py = ax.transData.transform((x, y))
        for dy, va in ((11, "bottom"), (-11, "top"), (22, "bottom"), (-22, "top"),
                       (33, "bottom"), (-33, "top"), (44, "bottom"), (-44, "top")):
            cand = (px, py + dy)
            if all(abs(cand[0] - qx) > 78 or abs(cand[1] - qy) > min_sep_px
                   for qx, qy in placed):
                break
        placed.append(cand)
        ax.annotate(text, (x, y), xytext=(0, dy), textcoords="offset points",
                    ha="center", va=va, fontsize=7, color=INK_SOFT, zorder=6)


def _series_legend(fig, names, ncol=4, y=0.0):
    """
    One legend for the whole figure, keyed by colour AND marker shape.

    With seven configurations, direct-labelling every point produces collisions
    no placement heuristic resolves cleanly. The guidance is a legend for two or
    more series with at most four points *also* direct-labelled, so the legend
    is the identity key and direct labels are spent only where they earn their
    space (the frontier, the extremes).
    """
    handles = [Line2D([], [], marker=marker_for(n), ls="none", ms=6,
                      color=SURFACE if "cascade" in n else color_for(n),
                      mec=color_for(n), mew=1.6, label=short(n))
               for n in names]
    fig.legend(handles, [h.get_label() for h in handles], loc="upper center",
               bbox_to_anchor=(0.5, y), ncol=ncol, handletextpad=0.4,
               columnspacing=1.4)


def _save(fig, outdir, name):
    os.makedirs(outdir, exist_ok=True)
    for ext in ("pdf", "png"):
        path = os.path.join(outdir, f"{name}.{ext}")
        fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"[Figures] {name}.pdf / .png")
    return os.path.join(outdir, f"{name}.pdf")


# ---------------------------------------------------------------------------
# Figure 1 — ablation effect sizes (forest plot)
# ---------------------------------------------------------------------------

def fig_ablation_forest(by_dataset, outdir):
    """
    Paired accuracy difference (reference minus variant) with 95% CI.

    A forest plot is the right form here because the quantity of interest is a
    *difference with uncertainty*, not two magnitudes: the reader's question is
    "does this component help, and is the interval clear of zero?", which a pair
    of bars cannot answer.
    """
    datasets = sorted(by_dataset, key=lambda d: d != "webqsp")
    tables = {ds: {r["variant"]: r for r in ablation_table(by_dataset[ds][0])
                   if "cascade" not in r["variant"]} for ds in datasets}

    # One shared row order across panels. Sorting each panel independently would
    # put different variants on the same row and defeat the side-by-side reading
    # the figure exists for; rows are ordered by the mean effect across datasets.
    variants = sorted(
        {v for t in tables.values() for v in t},
        key=lambda v: np.mean([tables[ds][v]["delta_pp"] for ds in datasets if v in tables[ds]]),
    )

    fig, axes = plt.subplots(1, len(datasets), figsize=(7.4, 2.8),
                            sharex=True, sharey=True)
    axes = np.atleast_1d(axes)

    for ax, ds in zip(axes, datasets):
        for i, v in enumerate(variants):
            r = tables[ds].get(v)
            if not r:
                continue
            lo, hi = r["delta_ci"]
            c = color_for(v)
            ax.plot([lo, hi], [i, i], color=c, lw=1.8, solid_capstyle="round", zorder=3)
            ax.plot([r["delta_pp"]], [i], marker=marker_for(v),
                    ms=6, color=c, mec=SURFACE, mew=1.0, zorder=4)
            star = "*" if r["significant_corrected"] else ""
            # Label on the outer end so it never lands on the zero line.
            outer, off, ha = ((hi, 4, "left") if r["delta_pp"] >= 0
                              else (lo, -4, "right"))
            ax.annotate(f"{r['delta_pp']:+.1f}{star}",
                        (outer, i), xytext=(off, 0), textcoords="offset points",
                        va="center", ha=ha, fontsize=7.5, color=INK_SOFT)
        ax.axvline(0, color=INK_FAINT, lw=0.9, ls=(0, (3, 3)), zorder=2)
        ax.set_title(DATASET_TITLE.get(ds, ds))
        ax.set_xlabel("← removing it helps    Δ pp    removing it hurts →")
        _clean(ax, grid_axis="x")

    axes[0].set_yticks(np.arange(len(variants)), [short(v) for v in variants])
    axes[0].set_ylim(-0.7, len(variants) - 0.3)
    axes[0].set_xlim(-34, 26)
    fig.suptitle("Component contributions differ sharply between datasets", y=1.05,
                 fontsize=10, fontweight="bold")
    fig.text(0.5, -0.12, "Paired difference vs HDQA (full) with 95% CI; paired McNemar, "
             "* significant after Holm–Bonferroni.",
             ha="center", fontsize=7, color=INK_FAINT)
    fig.tight_layout()
    return _save(fig, outdir, "fig1_ablation_forest")


# ---------------------------------------------------------------------------
# Figure 2 — coverage vs selective accuracy
# ---------------------------------------------------------------------------

def fig_coverage_accuracy(by_dataset, outdir):
    """
    Each configuration as an operating point in coverage x selective-accuracy.

    This is the figure that carries the paper's actual thesis: a system that
    abstains is not simply less accurate, it occupies a different point on the
    coverage/precision trade-off. Arrows show where the cascade moves a system.
    """
    datasets = sorted(by_dataset, key=lambda d: d != "webqsp")
    # Shared y: the absolute level differs a lot between datasets, and that
    # difference is itself informative — a shared scale shows it directly.
    fig, axes = plt.subplots(1, len(datasets), figsize=(7.4, 3.3), sharey=True)
    axes = np.atleast_1d(axes)

    for ax, ds in zip(axes, datasets):
        run = by_dataset[ds][0]
        rc = risk_coverage(run, config_names(run))
        labels = []
        for name, m in rc.items():
            c, mk = color_for(name), marker_for(name)
            casc = "cascade" in name
            ax.plot(m["coverage"], m["selective_acc"], marker=mk, ms=7,
                    color=SURFACE if casc else c, mec=c, mew=1.6, zorder=4)
            if "cascade" in name or name in ("IO (no-KG)", "HDQA (full)"):
                labels.append((m["coverage"], m["selective_acc"], short(name), c))
        # Cascade transitions: base -> cascaded.
        for name in list(rc):
            if "cascade" in name:
                base = name.replace(" + cascade", "")
                if base in rc:
                    ax.annotate("", xy=(rc[name]["coverage"], rc[name]["selective_acc"]),
                                xytext=(rc[base]["coverage"], rc[base]["selective_acc"]),
                                arrowprops=dict(arrowstyle="->", color=color_for(base),
                                                lw=1.0, alpha=0.55,
                                                shrinkA=7, shrinkB=7))
        ax.set_title(DATASET_TITLE.get(ds, ds))
        ax.set_xlabel("Coverage (% answered)")
        ax.set_xlim(0, 112)
        ax.margins(y=0.20)
        _clean(ax, grid_axis="both")
        _place_labels(ax, labels)
    axes[0].set_ylabel("Selective accuracy (%)")

    _series_legend(fig, list(risk_coverage(by_dataset[datasets[0]][0],
                                           config_names(by_dataset[datasets[0]][0]))),
                   ncol=4, y=0.02)
    fig.suptitle("Abstention buys precision; the cascade converts it back to coverage",
                 y=1.04, fontsize=10, fontweight="bold")
    fig.tight_layout()
    return _save(fig, outdir, "fig2_coverage_accuracy")


# ---------------------------------------------------------------------------
# Figure 3 — cost/accuracy Pareto
# ---------------------------------------------------------------------------

def fig_pareto(by_dataset, outdir):
    """
    Accuracy against input tokens, with the Pareto frontier drawn.

    Log x because the cost range spans two orders of magnitude. Every point is
    direct-labelled: this is a scatter, where the all-pairs colour floor applies
    and hue alone is not sufficient identity.
    """
    datasets = sorted(by_dataset, key=lambda d: d != "webqsp")
    fig, axes = plt.subplots(1, len(datasets), figsize=(7.2, 3.2))
    axes = np.atleast_1d(axes)

    for ax, ds in zip(axes, datasets):
        run = by_dataset[ds][0]
        pts = pareto(run, config_names(run))
        front = sorted([p for p in pts if p["pareto_optimal"]],
                       key=lambda p: p["avg_input_tokens"])
        if len(front) > 1:
            ax.plot([p["avg_input_tokens"] for p in front],
                    [p["em"] for p in front],
                    color=INK_FAINT, lw=1.0, ls="--", zorder=2)
        labels = []
        for p in pts:
            c, mk = color_for(p["config"]), marker_for(p["config"])
            casc = "cascade" in p["config"]
            ax.plot(p["avg_input_tokens"], p["em"], marker=mk, ms=7,
                    color=SURFACE if casc else c, mec=c, mew=1.6, zorder=4)
            # Direct-label only the frontier: those are the points the reader
            # is asked to compare; the legend identifies the rest.
            if p["pareto_optimal"]:
                labels.append((p["avg_input_tokens"], p["em"], short(p["config"]), c))
        ax.set_xscale("log")
        ax.set_title(DATASET_TITLE.get(ds, ds))
        ax.set_xlabel("Avg input tokens / question (log)")
        ax.set_ylabel("Accuracy (EM %)")
        _clean(ax, grid_axis="both")
        ax.margins(y=0.22, x=0.30)
        _place_labels(ax, labels)

    _series_legend(fig, [p["config"] for p in pareto(by_dataset[datasets[0]][0],
                                                     config_names(by_dataset[datasets[0]][0]))],
                   ncol=4, y=0.02)
    fig.suptitle("Cascading puts the graph pipeline on the cost–accuracy frontier",
                 y=1.04, fontsize=10, fontweight="bold")
    fig.tight_layout()
    fig.text(0.5, -0.20, "Dashed line marks the Pareto frontier; frontier points are "
             "labelled. Hollow markers are cascaded configurations.",
             ha="center", fontsize=7, color=INK_FAINT)
    return _save(fig, outdir, "fig3_pareto")


# ---------------------------------------------------------------------------
# Figure 4 — provenance
# ---------------------------------------------------------------------------

def fig_provenance(by_dataset, outdir):
    """
    Faithfulness / groundedness / citation rate per configuration.

    Grouped bars with hatching: the parametric baseline's zero groundedness is
    the point of the figure, and a zero bar must still be visibly labelled.
    """
    datasets = sorted(by_dataset, key=lambda d: d != "webqsp")
    metrics = [("faithfulness", "Faithfulness"),
               ("groundedness", "Groundedness"),
               ("citation_rate", "Citation rate")]
    fig, axes = plt.subplots(1, len(datasets), figsize=(7.2, 3.0), sharey=True)
    axes = np.atleast_1d(axes)
    any_data = False

    for ax, ds in zip(axes, datasets):
        run = by_dataset[ds][0]
        prov = provenance(run, config_names(run))
        prov = {k: v for k, v in prov.items() if "cascade" not in k}
        if not prov:
            ax.text(0.5, 0.5, "Not recorded in this run\n(requires citation-capturing run)",
                    ha="center", va="center", transform=ax.transAxes,
                    fontsize=8, color=INK_FAINT)
            ax.set_title(DATASET_TITLE.get(ds, ds))
            ax.set_axis_off()
            continue
        any_data = True
        names = list(prov)
        x = np.arange(len(metrics))
        w = 0.8 / max(len(names), 1)
        for i, name in enumerate(names):
            vals = [prov[name].get(k) or 0.0 for k, _ in metrics]
            ax.bar(x + i * w - 0.4 + w / 2, vals, w * 0.88,
                   color=color_for(name), edgecolor=SURFACE, linewidth=1.2,
                   hatch=HATCHES[_slot(name) % len(HATCHES)], label=short(name), zorder=3)
            for xi, v in zip(x + i * w - 0.4 + w / 2, vals):
                ax.annotate(f"{v:.0f}", (xi, v), xytext=(0, 2),
                            textcoords="offset points", ha="center",
                            fontsize=6.5, color=INK_SOFT)
        ax.set_xticks(x, [lbl for _, lbl in metrics])
        ax.set_title(DATASET_TITLE.get(ds, ds))
        ax.set_ylim(0, 108)
        _clean(ax)

    if not any_data:
        plt.close(fig)
        print("[Figures] fig4_provenance skipped (no provenance recorded)")
        return None
    axes[0].set_ylabel("%")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.02),
               ncol=min(4, len(labels)))
    fig.suptitle("Provenance: only retrieval-grounded systems can cite",
                 y=1.03, fontsize=10, fontweight="bold")
    fig.tight_layout()
    return _save(fig, outdir, "fig4_provenance")


# ---------------------------------------------------------------------------
# Figure 5 — stratified accuracy
# ---------------------------------------------------------------------------

def fig_stratified(by_dataset, outdir, stratum="surface_form"):
    """
    Accuracy within question strata — where each component actually acts.

    Aggregate ablation numbers hide sign flips: typed retrieval helps overall on
    CWQ but is strongly negative on comparative/superlative questions. That is
    only visible stratified.
    """
    datasets = sorted(by_dataset, key=lambda d: d != "webqsp")
    fig, axes = plt.subplots(1, len(datasets), figsize=(7.2, 3.1), sharey=True)
    axes = np.atleast_1d(axes)
    drew = False

    for ax, ds in zip(axes, datasets):
        run = by_dataset[ds][0]
        cfgs = [c for c in config_names(run) if "cascade" not in c]
        st = stratified(run, cfgs).get(stratum)
        if not st:
            ax.set_axis_off()
            continue
        drew = True
        buckets = list(st)
        x = np.arange(len(buckets))
        w = 0.8 / max(len(cfgs), 1)
        for i, cfg in enumerate(cfgs):
            vals = [st[b].get(cfg) or 0.0 for b in buckets]
            ax.bar(x + i * w - 0.4 + w / 2, vals, w * 0.88,
                   color=color_for(cfg), edgecolor=SURFACE, linewidth=1.0,
                   hatch=HATCHES[_slot(cfg) % len(HATCHES)], label=short(cfg), zorder=3)
        ax.set_xticks(x, [f"{b}\n(n={st[b]['n']})" for b in buckets], fontsize=7)
        ax.set_title(DATASET_TITLE.get(ds, ds))
        _clean(ax)

    if not drew:
        plt.close(fig)
        return None
    axes[0].set_ylabel("Accuracy (EM %)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.02),
               ncol=min(4, len(labels)))
    fig.suptitle(f"Accuracy by {stratum.replace('_', ' ')}",
                 y=1.03, fontsize=10, fontweight="bold")
    fig.tight_layout()
    return _save(fig, outdir, f"fig5_stratified_{stratum}")


# ---------------------------------------------------------------------------
# Figure 6 — latency distribution
# ---------------------------------------------------------------------------

def fig_latency(by_dataset, outdir):
    """
    Complementary CDF of per-question latency on a log axis.

    A mean hides a right tail two orders of magnitude long (observed singles at
    107s / 212s / 273s against a ~7s mean). A CCDF shows the whole distribution
    and makes the p95/p99 quoted in the table readable off the plot.
    """
    datasets = sorted(by_dataset, key=lambda d: d != "webqsp")
    fig, axes = plt.subplots(1, len(datasets), figsize=(7.2, 3.0), sharey=True)
    axes = np.atleast_1d(axes)

    for ax, ds in zip(axes, datasets):
        run = by_dataset[ds][0]
        for cfg in [c for c in config_names(run) if "cascade" not in c]:
            lat = sorted(r.get("latency_s", 0.0) for r in records_for(run, cfg))
            lat = [v for v in lat if v > 0]
            if not lat:
                continue
            y = 1.0 - np.arange(len(lat)) / len(lat)
            ax.step(lat, y * 100, where="post", lw=1.5,
                    color=color_for(cfg), label=short(cfg), zorder=3)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_title(DATASET_TITLE.get(ds, ds))
        ax.set_xlabel("Latency (s, log)")
        _clean(ax, grid_axis="both")

    axes[0].set_ylabel("% of questions slower (log)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.02),
               ncol=min(4, len(labels)))
    fig.suptitle("Latency tail", y=1.03, fontsize=10, fontweight="bold")
    fig.tight_layout()
    return _save(fig, outdir, "fig6_latency_ccdf")


# ---------------------------------------------------------------------------
# Figure 7 — cross-encoder calibration
# ---------------------------------------------------------------------------

def fig_calibration(outdir, dataset="cwq", n=12, seed=13):
    """
    Cross-encoder score distributions for answer-bearing vs all candidate triples.

    Justifies a design decision rather than reporting a result: the reranker
    separates the two distributions enough to rank with, but not enough to
    threshold with, so the pruner selects by budget rather than by score cutoff.
    """
    from bench.probe_scores import probe
    res = probe(dataset, n, seed)
    if not len(res["all"]):
        return None

    fig, ax = plt.subplots(figsize=(3.6, 2.9))
    bins = np.linspace(-12, 6, 40)
    ax.hist(res["all"], bins=bins, density=True, color=PALETTE[0], alpha=0.55,
            label=f"all candidates (n={len(res['all']):,})", zorder=3)
    ax.hist(res["gold"], bins=bins, density=True, histtype="step", lw=1.8,
            color=PALETTE[1], label=f"answer-bearing (n={len(res['gold']):,})", zorder=4)
    ax.axvline(0, color=INK, lw=1.0, ls=(0, (3, 3)), zorder=5)
    frac = (res["gold"] >= 0).mean()
    ax.annotate(f"threshold at 0 keeps\nonly {frac:.0%} of answer-bearing triples",
                xy=(0, ax.get_ylim()[1] * 0.72), xytext=(-11.5, ax.get_ylim()[1] * 0.86),
                fontsize=7, color=INK_SOFT,
                arrowprops=dict(arrowstyle="->", color=INK_FAINT, lw=0.8))
    ax.set_xlabel("Cross-encoder score")
    ax.set_ylabel("Density")
    ax.set_title("Rankable, not thresholdable")
    ax.legend(loc="upper left", fontsize=7)
    _clean(ax, grid_axis="y")
    fig.tight_layout()
    return _save(fig, outdir, "fig7_ce_calibration")


# ---------------------------------------------------------------------------

ALL_FIGURES = {
    "ablation": fig_ablation_forest,
    "coverage": fig_coverage_accuracy,
    "pareto": fig_pareto,
    "provenance": fig_provenance,
    "stratified": fig_stratified,
    "latency": fig_latency,
}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("paths", nargs="+", help="benchmark_*.json files (globs ok)")
    ap.add_argument("--outdir", default="results/figures")
    ap.add_argument("--no-derive", action="store_true")
    ap.add_argument("--calibration", action="store_true",
                    help="also regenerate the cross-encoder calibration figure "
                         "(runs the probe; no LLM calls, but loads the model)")
    args = ap.parse_args()

    paths: list[str] = []
    for p in args.paths:
        paths.extend(sorted(glob.glob(p)) or [p])
    by_dataset = load_runs(paths)
    if not by_dataset:
        raise SystemExit("No usable benchmark files found.")
    if not args.no_derive:
        derive_all(by_dataset)

    _style()
    made = []
    for fn in (fig_ablation_forest, fig_coverage_accuracy, fig_pareto,
               fig_provenance, fig_latency):
        out = fn(by_dataset, args.outdir)
        if out:
            made.append(out)
    for stratum in ("surface_form", "plan_size", "subgraph_size", "answer_cardinality"):
        out = fig_stratified(by_dataset, args.outdir, stratum)
        if out:
            made.append(out)
    if args.calibration:
        out = fig_calibration(args.outdir)
        if out:
            made.append(out)

    print(f"\n[Figures] {len(made)} figures written to {args.outdir}/")


if __name__ == "__main__":
    main()
