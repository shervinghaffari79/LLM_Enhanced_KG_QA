"""Publication-ready figures for the HDQA evaluation.

Every mark is computed from the same per-question benchmark records used by
``bench.analysis``.  The suite is intentionally small and argument-driven:

1. Overall accuracy with uncertainty.
2. Paired component contributions with corrected significance.
3. Coverage/selective-accuracy trade-offs with iso-EM contours.
4. Accuracy/token Pareto frontiers.
5. Provenance quality.
6. Stratified effects relative to HDQA.
7. The incremental value of abstention cascades.
8. Correct / wrong / abstained outcome composition.

Usage:
    python3.11 -m bench.figures results/benchmark_modal_*.json \
        --outdir results/figures
"""

from __future__ import annotations

import argparse
import glob
import math
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from bench.analysis import (
    REFERENCE,
    ablation_table,
    config_names,
    derive_all,
    load_runs,
    pareto,
    provenance,
    records_for,
    risk_coverage,
    stratified,
)


# Journal layout -------------------------------------------------------------
COL_SINGLE = 3.45
COL_DOUBLE = 7.10

INK = "#202124"
INK_SOFT = "#5f6368"
INK_FAINT = "#8c9095"
GRID = "#dfe3e6"
SURFACE = "#ffffff"

# Okabe-Ito-derived palette.  Identity is stable across all figures and is
# reinforced with marker shape, so interpretation never depends on hue alone.
STYLE: dict[str, dict[str, str]] = {
    "HDQA (full)":                   {"c": "#0072B2", "m": "o"},
    "HDQA + complementary prompt":   {"c": "#009E73", "m": "D"},
    "w/o decomposition":             {"c": "#D55E00", "m": "s"},
    "w/o typed retrieval":           {"c": "#56B4E9", "m": "^"},
    "w/o pruning":                   {"c": "#E69F00", "m": "v"},
    "HDQA (v1 fixed-budget pruner)": {"c": "#CC79A7", "m": "P"},
    "IO (no-KG)":                    {"c": "#6F4C9B", "m": "X"},
    "Dense RAG (matched budget)":    {"c": "#999999", "m": "*"},
}

MAIN = [
    "IO (no-KG)",
    "w/o typed retrieval",
    "w/o decomposition",
    "HDQA (full)",
    "w/o pruning",
    "HDQA + complementary prompt",
]
ABLATIONS = [
    "w/o decomposition",
    "w/o typed retrieval",
    "w/o pruning",
]
# Configurations measured but not reported. Dense RAG duplicates `w/o typed
# retrieval` (see bench/pipeline.py). The v1 fixed-budget pruner is a prior
# version of our own pruner rather than a comparator, and the manuscript states
# the budget policy directly instead of contrasting it with an earlier one; the
# arm stays in the result files so the exclusion is a reporting choice and not a
# loss of data.
EXCLUDE = {"Dense RAG (matched budget)", "Dense RAG (matched budget) + cascade",
           "HDQA (v1 fixed-budget pruner)", "HDQA (v1 fixed-budget pruner) + cascade"}

SHORT = {
    "HDQA (full)": "Strict HDQA",
    "HDQA + complementary prompt": "Complementary HDQA",
    "w/o decomposition": "No decomposition",
    "w/o typed retrieval": "Dense retrieval",
    "w/o pruning": "No pruning",
    "HDQA (v1 fixed-budget pruner)": "Fixed-budget pruner",
    "IO (no-KG)": "No KG",
}
DATASET = {"webqsp": "WebQSP", "cwq": "CWQ",
           "kgqagen": "KGQAGen-10k (LLM-SP)",
           "kgqagen_pool": "KGQAGen-10k (retrieval)"}
# Panel headers carry the panel letter, so the dataset name has to stay short
# enough that a three- or four-panel row does not run titles into each other.
DATASET_SHORT = {"webqsp": "WebQSP", "cwq": "CWQ",
                 "kgqagen": "KGQAGen (SP)",
                 "kgqagen_pool": "KGQAGen (retrieval)"}
# Okabe-Ito, chosen to stay distinguishable in greyscale and to common forms of
# colour-vision deficiency. Every dataset needs an entry: several figures index
# this table directly when building legends.
DATASET_STYLE = {
    "webqsp": {"c": "#0072B2", "m": "o"},
    "cwq": {"c": "#D55E00", "m": "s"},
    "kgqagen": {"c": "#009E73", "m": "^"},
    "kgqagen_pool": {"c": "#CC79A7", "m": "D"},
}

STRATUM_ORDER = {
    "answer_cardinality": ["single-answer", "multi-answer"],
    "subgraph_size": ["small (<2k)", "medium (2-5k)", "large (>=5k)"],
    "plan_size": ["single-hop (1)", "2 steps", "3+ steps"],
    "surface_form": ["simple", "conjunctive", "comparative/superlative"],
}
STRATUM_LABEL = {
    "single-answer": "single answer",
    "multi-answer": "multiple answers",
    "small (<2k)": "small\n(<2k triples)",
    "medium (2-5k)": "medium\n(2–5k triples)",
    "large (>=5k)": "large\n(≥5k triples)",
    "single-hop (1)": "single hop",
    "2 steps": "2 steps",
    "3+ steps": "3+ steps",
    "simple": "simple",
    "conjunctive": "conjunctive",
    "comparative/superlative": "comparative /\nsuperlative",
}


def _base(name: str) -> str:
    return name.removesuffix(" + cascade")


def style_for(name: str) -> dict[str, str]:
    base = _base(name)
    if base not in STYLE:
        raise KeyError(f"No declared visual style for configuration {name!r}")
    return STYLE[base]


def short(name: str) -> str:
    base = _base(name)
    label = SHORT.get(base, base)
    return f"{label} + cascade" if name != base else label


def _dataset_order(by_dataset: dict) -> list[str]:
    rank = {"webqsp": 0, "cwq": 1, "kgqagen": 2, "kgqagen_pool": 3}
    return sorted(by_dataset, key=lambda d: (rank.get(d, 99), d))


def _offsets(n: int, spread: float = 0.34) -> list[float]:
    """
    Symmetric vertical offsets for n markers sharing one dumbbell row.

    The spread has to grow with the number of datasets: at four datasets and a
    0.11 spread the markers sat within one marker width of each other, so a
    dataset whose value coincided with another disappeared underneath it.
    """
    if n == 1:
        return [0.0]
    step = spread / (n - 1)
    return [-spread / 2 + i * step for i in range(n)]


def _present(run: dict, wanted: list[str]) -> list[str]:
    have = set(config_names(run))
    return [c for c in wanted if c in have and c not in EXCLUDE]


def _records(run: dict, cfg: str) -> list[dict]:
    return records_for(run, cfg)


def _em(run: dict, cfg: str) -> float | None:
    recs = _records(run, cfg)
    return 100 * sum(r["hit"] for r in recs) / len(recs) if recs else None


def _em_ci(run: dict, cfg: str) -> tuple[float, float, float]:
    """EM and a Wilson 95% interval, using stored intervals when available."""
    recs = _records(run, cfg)
    if not recs:
        return math.nan, math.nan, math.nan
    p = sum(r["hit"] for r in recs) / len(recs)
    aggregate = run.get("aggregates", {}).get(cfg, {})
    stored = aggregate.get("em_ci")
    if stored and len(stored) == 2:
        return 100 * p, float(stored[0]), float(stored[1])
    n, z = len(recs), 1.96
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n) / den
    return 100 * p, 100 * (centre - half), 100 * (centre + half)


def _style_rc() -> None:
    plt.rcParams.update({
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
        "font.family": "DejaVu Sans",
        "font.size": 8.1,
        "axes.labelsize": 8.2,
        "axes.titlesize": 9.2,
        "axes.titleweight": "bold",
        "xtick.labelsize": 7.6,
        "ytick.labelsize": 7.6,
        "legend.fontsize": 7.4,
        "axes.edgecolor": INK_FAINT,
        "axes.linewidth": 0.65,
        "axes.labelcolor": INK,
        "xtick.color": INK_SOFT,
        "ytick.color": INK_SOFT,
        "text.color": INK,
        "grid.color": GRID,
        "grid.linewidth": 0.55,
        "grid.alpha": 0.9,
        "legend.frameon": False,
        "figure.dpi": 160,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def _clean(ax, grid: str = "x") -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if grid != "none":
        ax.grid(True, axis=grid, zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(length=3, width=0.65)


def _panel_label(ax, label: str) -> None:
    """
    Prefix the panel letter onto the axis title.

    It used to be a separate text anchored at the left edge, which overlapped
    the centred title as soon as a dataset name grew past "CWQ".
    """
    current = ax.get_title()
    ax.set_title(f"({label}) {current}" if current else f"({label})")


def _save(fig, outdir: str, name: str) -> str:
    os.makedirs(outdir, exist_ok=True)
    fig.savefig(os.path.join(outdir, f"{name}.pdf"), bbox_inches="tight",
                pad_inches=0.045)
    fig.savefig(os.path.join(outdir, f"{name}.png"), dpi=400,
                bbox_inches="tight", pad_inches=0.045)
    plt.close(fig)
    print(f"[Figures] {name}")
    return name


def _config_legend(run: dict, ncol: int = 3) -> list[Line2D]:
    return [
        Line2D([], [], marker=style_for(c)["m"], linestyle="none", markersize=5.3,
               markerfacecolor=style_for(c)["c"], markeredgecolor=SURFACE,
               markeredgewidth=0.7, label=short(c))
        for c in _present(run, MAIN)
    ]


# Fig. 1 — overall performance ----------------------------------------------
def _row_width(n_panels: int) -> float:
    """
    Canvas width for a one-row, n-panel figure.

    COL_DOUBLE is the journal's two-column width and is right for two panels.
    Past that, holding the width fixed squeezes each panel until the "100" tick
    of one abuts the "0" of the next; the figure is submitted at its natural
    size and scaled by the typesetter instead.
    """
    return COL_DOUBLE * (1.0 + 0.30 * max(0, n_panels - 2))


def _facet_grid(n_panels: int) -> tuple[int, int]:
    """Compact journal layout: four datasets become a readable 2 x 2 grid."""
    if n_panels <= 1:
        return 1, 1
    if n_panels == 2:
        return 1, 2
    return 2, 2


def _facet_axes(fig, axes, n_panels: int) -> list:
    """Flatten subplot arrays and remove any unused grid cells."""
    flat = list(np.atleast_1d(axes).ravel())
    for ax in flat[n_panels:]:
        fig.delaxes(ax)
    return flat[:n_panels]


def _padded_percent_domain(values: list[float], *, minimum_span: float = 18.0,
                           pad: float = 4.0) -> tuple[float, float]:
    """Readable local percentage domain without implying values outside 0--100."""
    lo, hi = min(values), max(values)
    centre = (lo + hi) / 2
    span = max(minimum_span, hi - lo + 2 * pad)
    lo, hi = centre - span / 2, centre + span / 2
    if lo < 0:
        hi -= lo
        lo = 0
    if hi > 100:
        lo -= hi - 100
        hi = 100
    return max(0, lo), min(100, hi)


def fig_main(by_dataset: dict, outdir: str) -> str:
    """Accuracy with uncertainty in dataset-local, non-empty panels."""
    order = _dataset_order(by_dataset)
    runs = {d: by_dataset[d][0] for d in order}
    nrows, ncols = _facet_grid(len(order))
    fig, raw_axes = plt.subplots(nrows, ncols, figsize=(COL_DOUBLE, 5.05),
                                 sharex=True, squeeze=False)
    axes = _facet_axes(fig, raw_axes, len(order))
    for j, (ax, ds) in enumerate(zip(axes, order)):
        run = runs[ds]
        cfgs = _present(run, MAIN)
        y = np.arange(len(cfgs))
        for yi, cfg in zip(y, cfgs):
            em, lo, hi = _em_ci(run, cfg)
            s = style_for(cfg)
            ax.plot([lo, hi], [yi, yi], color=s["c"], lw=1.4,
                    solid_capstyle="round", zorder=2)
            ax.plot(em, yi, marker=s["m"], ms=6.2, color=s["c"],
                    mec=SURFACE, mew=0.8, zorder=3)
            # Flip the value label inside the axis near the right edge; at 85+
            # a right-hand label is clipped by the panel boundary.
            right = em > 80
            ax.annotate(f"{em:.1f}", (em, yi), xytext=(-6 if right else 5, 0),
                        textcoords="offset points", va="center",
                        ha="right" if right else "left",
                        fontsize=7.1, color=INK_SOFT)
        ax.set_title(DATASET_SHORT.get(ds, DATASET.get(ds, ds)))
        ax.set_xlim(0, 100)
        ax.set_yticks(y, [short(c) for c in cfgs])
        ax.set_ylim(len(cfgs) - 0.55, -0.55)
        if j % ncols:
            ax.tick_params(labelleft=False)
        _clean(ax, "x")
        _panel_label(ax, chr(ord("a") + j))
        for tick, cfg in zip(ax.get_yticklabels(), cfgs):
            if cfg in {REFERENCE, "HDQA + complementary prompt"}:
                tick.set_fontweight("bold")
                tick.set_color(style_for(cfg)["c"])
    fig.supxlabel("Answer accuracy (%)", y=0.035)
    fig.subplots_adjust(left=0.22, right=0.99, bottom=0.12, top=0.94,
                        wspace=0.46, hspace=0.42)
    return _save(fig, outdir, "fig1_main_comparison")


# Fig. 2 — paired component contributions -----------------------------------
def fig_ablation(by_dataset: dict, outdir: str) -> str:
    """Paired effects with every dataset showing the ablations it evaluated."""
    order = _dataset_order(by_dataset)
    tabs = {
        d: {row["variant"]: row for row in ablation_table(by_dataset[d][0])}
        for d in order
    }
    available = {d: [v for v in ABLATIONS if v in tabs[d]] for d in order}
    all_lows = [tabs[d][v]["delta_ci"][0] for d in order for v in available[d]]
    all_highs = [tabs[d][v]["delta_ci"][1] for d in order for v in available[d]]
    # Room on BOTH sides: negative effects carry their label to the left of the
    # interval, so the left margin has to hold a label too.
    xmin, xmax = min(all_lows) - 5.0, max(all_highs) + 3.5
    max_rows = max(len(available[d]) for d in order)

    nrows, ncols = _facet_grid(len(order))
    fig, raw_axes = plt.subplots(nrows, ncols, figsize=(COL_DOUBLE, 4.55),
                                 sharex=True, squeeze=False)
    axes = _facet_axes(fig, raw_axes, len(order))
    for j, (ax, ds) in enumerate(zip(axes, order)):
        variants = available[ds]
        y = np.arange(len(variants))
        ds_style = DATASET_STYLE.get(ds, {"c": INK_SOFT, "m": "o"})
        ax.axvspan(xmin, 0, color="#f8eee9", zorder=0)
        ax.axvspan(0, xmax, color="#eaf5f0", zorder=0)
        for yi, variant in zip(y, variants):
            row = tabs[ds][variant]
            lo, hi = row["delta_ci"]
            face = ds_style["c"] if row["significant_corrected"] else SURFACE
            ax.plot([lo, hi], [yi, yi], color=ds_style["c"],
                    lw=1.45, solid_capstyle="round", zorder=2)
            ax.plot(row["delta_pp"], yi, marker=ds_style["m"], ms=5.8,
                    mfc=face, mec=ds_style["c"], mew=1.0, zorder=3)
            # Label on the far side of the interval from zero. Anchoring every
            # label at the right end printed negative effects on top of the zero
            # axis line, which struck through the digits.
            if row["delta_pp"] < 0:
                anchor, dx, ha = lo, -4, "right"
            else:
                anchor, dx, ha = hi, 4, "left"
            star = "*" if row["significant_corrected"] else ""
            ax.annotate(f"{row['delta_pp']:+.1f}{star}", (anchor, yi),
                        xytext=(dx, 0), textcoords="offset points", va="center",
                        ha=ha, fontsize=6.9, color=INK_SOFT)
        ax.axvline(0, color=INK_SOFT, lw=0.9, zorder=1)
        ax.set_xlim(xmin, xmax)
        ax.set_yticks(y, [short(v) for v in variants])
        # A common row extent across panels: with per-panel limits, a panel
        # holding one variant stretched that row to the height of three.
        ax.set_ylim(max_rows - 0.55, -0.55)
        if j % ncols:
            ax.tick_params(labelleft=False)
        ax.set_title(DATASET_SHORT.get(ds, DATASET.get(ds, ds)))
        _clean(ax, "x")
        _panel_label(ax, chr(ord("a") + j))
    fig.supxlabel("HDQA − altered configuration (accuracy percentage points)",
                  y=0.045)
    fig.text(0.99, 0.015, "95% paired CI; filled = Holm–Bonferroni significant",
             ha="right", fontsize=6.8, color=INK_FAINT)
    fig.subplots_adjust(left=0.22, right=0.99, bottom=0.14, top=0.94,
                        wspace=0.46, hspace=0.52)
    return _save(fig, outdir, "fig2_ablation_forest")


# Fig. 3 — selective prediction ---------------------------------------------
def fig_coverage(by_dataset: dict, outdir: str) -> str:
    """Coverage/precision operating points on readable dataset-local scales."""
    order = _dataset_order(by_dataset)
    nrows, ncols = _facet_grid(len(order))
    fig, raw_axes = plt.subplots(nrows, ncols, figsize=(COL_DOUBLE, 5.05),
                                 squeeze=False)
    axes = _facet_axes(fig, raw_axes, len(order))

    for j, (ax, ds) in enumerate(zip(axes, order)):
        run = by_dataset[ds][0]
        cfgs = _present(run, MAIN)
        metrics = risk_coverage(run, cfgs)
        xlim = _padded_percent_domain([metrics[c]["coverage"] for c in cfgs],
                                      minimum_span=22)
        ylim = _padded_percent_domain([metrics[c]["selective_acc"] for c in cfgs],
                                      minimum_span=18)
        x_grid = np.linspace(*xlim, 180)
        y_grid = np.linspace(*ylim, 180)
        xx, yy = np.meshgrid(x_grid, y_grid)
        em_min, em_max = xlim[0] * ylim[0] / 100, xlim[1] * ylim[1] / 100
        levels = [v for v in (20, 40, 60, 80) if em_min < v < em_max]
        if levels:
            contours = ax.contour(xx, yy, xx * yy / 100, levels=levels,
                                  colors=GRID, linewidths=0.7, zorder=0)
            ax.clabel(contours, fmt=lambda v: f"EM {int(v)}", fontsize=6.2,
                      colors=INK_FAINT, inline_spacing=2)
        for cfg in cfgs:
            m = metrics[cfg]
            s = style_for(cfg)
            ax.plot(m["coverage"], m["selective_acc"], marker=s["m"], ms=6.8,
                    color=s["c"], mec=SURFACE, mew=0.8, zorder=3)
        if REFERENCE in metrics and "HDQA + complementary prompt" in metrics:
            a, b = metrics[REFERENCE], metrics["HDQA + complementary prompt"]
            ax.annotate("", xy=(b["coverage"], b["selective_acc"]),
                        xytext=(a["coverage"], a["selective_acc"]),
                        arrowprops={"arrowstyle": "->", "lw": 1.0,
                                    "color": STYLE["HDQA + complementary prompt"]["c"],
                                    "linestyle": "--", "shrinkA": 6, "shrinkB": 7},
                        zorder=2)
            strict_dy = -12 if a["selective_acc"] > ylim[1] - 4 else 7
            ax.annotate("strict", (a["coverage"], a["selective_acc"]),
                        xytext=(-4, strict_dy), textcoords="offset points", ha="right",
                        fontsize=6.8, color=STYLE[REFERENCE]["c"],
                        bbox={"facecolor": SURFACE, "edgecolor": "none",
                              "alpha": 0.85, "pad": 0.6})
            comp_dy = -12 if b["selective_acc"] > ylim[1] - 4 else 7
            ax.annotate("complementary",
                        (b["coverage"], b["selective_acc"]), xytext=(-4, comp_dy),
                        textcoords="offset points", ha="right", fontsize=6.8,
                        color=STYLE["HDQA + complementary prompt"]["c"],
                        bbox={"facecolor": SURFACE, "edgecolor": "none",
                              "alpha": 0.85, "pad": 0.6})
        ax.set_title(DATASET_SHORT.get(ds, DATASET.get(ds, ds)))
        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
        _clean(ax, "both")
        _panel_label(ax, chr(ord("a") + j))
    fig.supxlabel("Coverage — questions answered (%)", y=0.11)
    fig.supylabel("Accuracy among answered questions (%)", x=0.025)
    fig.legend(handles=_config_legend(by_dataset[order[0]][0]), loc="lower center",
               bbox_to_anchor=(0.5, 0.015), ncol=3, columnspacing=1.25,
               handletextpad=0.45)
    fig.subplots_adjust(left=0.10, right=0.99, bottom=0.20, top=0.94,
                        wspace=0.25, hspace=0.38)
    return _save(fig, outdir, "fig3_coverage_accuracy")


# Fig. 4 — accuracy/cost frontier -------------------------------------------
def fig_pareto(by_dataset: dict, outdir: str) -> str:
    """Accuracy against average input tokens, with dominated systems visible."""
    order = _dataset_order(by_dataset)
    nrows, ncols = _facet_grid(len(order))
    fig, raw_axes = plt.subplots(nrows, ncols, figsize=(COL_DOUBLE, 4.85),
                                 sharex=True, squeeze=False)
    axes = _facet_axes(fig, raw_axes, len(order))
    for j, (ax, ds) in enumerate(zip(axes, order)):
        run = by_dataset[ds][0]
        cfgs = _present(run, MAIN)
        points = [p for p in pareto(run, cfgs) if p["config"] in cfgs]
        front = sorted((p for p in points if p["pareto_optimal"]),
                       key=lambda p: p["avg_input_tokens"])
        if len(front) > 1:
            ax.plot([p["avg_input_tokens"] for p in front],
                    [p["em"] for p in front], color=INK_SOFT, lw=1.0,
                    ls=(0, (3, 2)), zorder=1)
        for p in points:
            s = style_for(p["config"])
            ax.plot(p["avg_input_tokens"], p["em"], marker=s["m"], ms=6.8,
                    color=s["c"], mec=SURFACE, mew=0.8, zorder=3)
        ax.set_xscale("log")
        ax.set_xlim(40, 4000)
        ymin = min(p["em"] for p in points)
        ymax = max(p["em"] for p in points)
        ax.set_ylim(max(0, ymin - 8), min(100, ymax + 8))
        ax.set_title(DATASET_SHORT.get(ds, DATASET.get(ds, ds)))
        _clean(ax, "both")
        _panel_label(ax, chr(ord("a") + j))
    fig.supxlabel("Average input tokens per question (log scale)", y=0.105)
    fig.supylabel("Answer accuracy (%)", x=0.025)
    fig.legend(handles=_config_legend(by_dataset[order[0]][0]), loc="lower center",
               bbox_to_anchor=(0.5, 0.01), ncol=3, columnspacing=1.25,
               handletextpad=0.45)
    fig.subplots_adjust(left=0.10, right=0.99, bottom=0.19, top=0.94,
                        wspace=0.22, hspace=0.38)
    return _save(fig, outdir, "fig4_cost_accuracy")


# Fig. 5 — provenance --------------------------------------------------------
def fig_provenance(by_dataset: dict, outdir: str) -> str:
    """Groundedness and citation rate, using dataset dumbbells rather than bars."""
    order = _dataset_order(by_dataset)
    runs = {d: by_dataset[d][0] for d in order}
    cfgs = _present(runs[order[0]], MAIN)
    y = np.arange(len(cfgs))
    metrics = [
        ("groundedness", "Entity groundedness"),
        ("citation_rate", "Citation coverage"),
    ]
    prov = {d: provenance(runs[d], cfgs) for d in order}

    # Height scales with the number of configurations: four dataset markers
    # share every row, and at 2.95in they were closer together than one marker
    # width, so coincident values hid each other.
    fig, axes = plt.subplots(1, 2, figsize=(COL_DOUBLE, 1.05 + 0.62 * len(cfgs)),
                             sharex=True, sharey=True)
    for j, (ax, (key, title)) in enumerate(zip(axes, metrics)):
        for yi, cfg in zip(y, cfgs):
            vals = [prov[d].get(cfg, {}).get(key) for d in order]
            vals = [0.0 if v is None else float(v) for v in vals]
            # The connector spans the dataset range, so the dumbbell reads the
            # same whether two datasets or four are plotted.
            ax.plot([min(vals), max(vals)], [yi, yi], color=GRID, lw=1.4, zorder=1)
            for d, value, off in zip(order, vals, _offsets(len(order))):
                s = DATASET_STYLE.get(d, {"c": INK_SOFT, "m": "o"})
                ax.plot(value, yi + off, marker=s["m"], ms=5.5,
                        color=s["c"], mec=SURFACE, mew=0.7, zorder=3)
        ax.set_title(f"({chr(ord('a') + j)}) {title}")
        ax.set_xlim(0, 100)
        ax.set_xlabel("Rate (%)")
        ax.set_yticks(y, [short(c) for c in cfgs])
        ax.set_ylim(len(cfgs) - 0.55, -0.55)
        _clean(ax, "x")
    handles = [
        Line2D([], [], marker=DATASET_STYLE[d]["m"], ls="none", ms=5.2,
               color=DATASET_STYLE[d]["c"], label=DATASET.get(d, d))
        for d in order
    ]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.01),
               ncol=2, columnspacing=1.4, handletextpad=0.45)
    # Margins in inches rather than figure fractions: the canvas height now
    # varies with the number of configurations, and a fixed fraction left a
    # growing empty band between the axes and the legend.
    H = fig.get_figheight()
    fig.subplots_adjust(left=0.25, right=0.99, bottom=0.92 / H,
                        top=1 - 0.34 / H, wspace=0.18)
    return _save(fig, outdir, "fig5_provenance")


# Fig. 6 — stratified effects ------------------------------------------------
def fig_stratified(by_dataset: dict, outdir: str, stratum: str) -> str | None:
    """Dataset-local heatmaps of component and policy heterogeneity."""
    order = _dataset_order(by_dataset)
    # The no-KG baseline is intentionally omitted: its ~50 pp deficits dominate
    # the colour scale and conceal the component effects this figure is meant to
    # diagnose. Overall no-KG performance remains visible in Figs. 1, 3, 4 and 8.
    cfgs = [
        "w/o typed retrieval",
        "w/o decomposition",
        "w/o pruning",
        "HDQA + complementary prompt",
    ]
    panels: list[tuple[str, dict, list[str], list[str]]] = []
    max_abs = 0.0
    for ds in order:
        run = by_dataset[ds][0]
        available = _present(run, cfgs)
        st = stratified(run, [REFERENCE, *available]).get(stratum)
        if not st:
            continue
        wanted = [b for b in STRATUM_ORDER.get(stratum, list(st)) if b in st]
        panels.append((ds, st, wanted, available))
        for bucket in wanted:
            ref = st[bucket].get(REFERENCE)
            for cfg in available:
                val = st[bucket].get(cfg)
                if ref is not None and val is not None:
                    max_abs = max(max_abs, abs(val - ref))
    if not panels:
        return None
    limit = max(5.0, math.ceil(max_abs / 5.0) * 5.0)
    cmap = LinearSegmentedColormap.from_list(
        "effect", ["#9c3f17", "#f5d7c8", "#ffffff", "#cce9df", "#087f5b"]
    )
    norm = TwoSlopeNorm(vmin=-limit, vcenter=0, vmax=limit)

    nrows, ncols = _facet_grid(len(panels))
    fig, raw_axes = plt.subplots(nrows, ncols, figsize=(COL_DOUBLE, 5.45),
                                 squeeze=False)
    axes = _facet_axes(fig, raw_axes, len(panels))
    image = None
    for j, (ax, (ds, st, buckets, available)) in enumerate(zip(axes, panels)):
        data = np.full((len(available), len(buckets)), np.nan)
        for row, cfg in enumerate(available):
            for col, bucket in enumerate(buckets):
                ref = st[bucket].get(REFERENCE)
                val = st[bucket].get(cfg)
                if ref is not None and val is not None:
                    data[row, col] = val - ref
        image = ax.imshow(data, cmap=cmap, norm=norm, aspect="auto",
                          interpolation="nearest")
        for row in range(data.shape[0]):
            for col in range(data.shape[1]):
                value = data[row, col]
                if np.isnan(value):
                    continue
                color = SURFACE if abs(value) > 0.58 * limit else INK
                ax.text(col, row, f"{value:+.1f}", ha="center", va="center",
                        fontsize=7.0, color=color,
                        fontweight="bold" if abs(value) >= 10 else "normal")
        xlabels = [f"{STRATUM_LABEL.get(b, b)}\nn={st[b]['n']:,}" for b in buckets]
        ax.set_xticks(np.arange(len(buckets)), xlabels)
        ax.set_yticks(np.arange(len(available)), [short(c) for c in available])
        if j % ncols:
            ax.tick_params(labelleft=False)
        ax.set_title(DATASET_SHORT.get(ds, DATASET.get(ds, ds)))
        ax.tick_params(length=0)
        ax.set_xticks(np.arange(-0.5, len(buckets), 1), minor=True)
        ax.set_yticks(np.arange(-0.5, len(available), 1), minor=True)
        ax.grid(which="minor", color=SURFACE, linewidth=2)
        ax.tick_params(which="minor", bottom=False, left=False)
        for spine in ax.spines.values():
            spine.set_visible(False)
        _panel_label(ax, chr(ord("a") + j))
    fig.subplots_adjust(left=0.18, right=0.99, bottom=0.17, top=0.94,
                        wspace=0.42, hspace=0.48)
    if image is not None:
        cax = fig.add_axes([0.20, 0.055, 0.68, 0.022])
        cbar = fig.colorbar(image, cax=cax, orientation="horizontal")
        cbar.set_label("Difference from strict HDQA accuracy (percentage points)")
        cbar.outline.set_visible(False)
    return _save(fig, outdir, f"fig6_stratified_{stratum}")


# Fig. 7 — abstention cascade ------------------------------------------------
def fig_cascade(by_dataset: dict, outdir: str) -> str:
    """Compact comparison of the derived abstention-cascade gain."""
    order = _dataset_order(by_dataset)
    bases = [REFERENCE, "w/o pruning", "HDQA (v1 fixed-budget pruner)"]
    rows: list[tuple[str, list[tuple[str, float]]]] = []
    for ds in order:
        run = by_dataset[ds][0]
        have = set(config_names(run))
        gains = []
        for base in bases:
            casc = f"{base} + cascade"
            if base not in have or casc not in have:
                continue
            before, after = _em(run, base), _em(run, casc)
            if before is not None and after is not None:
                gains.append((base, after - before))
        rows.append((ds, gains))

    fig, ax = plt.subplots(figsize=(COL_DOUBLE, 2.85))
    y = np.arange(len(rows)) * 1.25
    offsets = {REFERENCE: -0.23, "w/o pruning": 0.0,
               "HDQA (v1 fixed-budget pruner)": 0.23}
    all_gains = [gain for _, gains in rows for _, gain in gains]
    for yi, (ds, gains) in zip(y, rows):
        for base, gain in gains:
            s = style_for(base)
            yy = yi + offsets[base]
            ax.plot(gain, yy, marker=s["m"], ms=6.2, color=s["c"],
                    mec=SURFACE, mew=0.8, zorder=3)
            ax.annotate(f"{gain:+.1f}", (gain, yy), xytext=(5, 0),
                        textcoords="offset points", va="center", ha="left",
                        fontsize=6.9, color=s["c"])
    ax.axvline(0, color=INK_SOFT, lw=0.8, zorder=1)
    ax.set_xlim(min(-1.5, min(all_gains) - 1.5), max(all_gains) + 3.5)
    ax.set_yticks(y, [DATASET_SHORT.get(ds, DATASET.get(ds, ds)) for ds, _ in rows])
    ax.set_ylim(y[-1] + 0.55, -0.55)
    ax.set_xlabel("Gain from derived abstention cascade (percentage points)")
    _clean(ax, "x")
    legend = [
        Line2D([], [], marker=style_for(base)["m"], ls="none", ms=5.5,
               color=style_for(base)["c"], label=short(base))
        for base in bases
    ]
    fig.legend(handles=legend, loc="lower center", bbox_to_anchor=(0.5, 0.005),
               ncol=3, columnspacing=1.3, handletextpad=0.45)
    fig.subplots_adjust(left=0.22, right=0.98, bottom=0.27, top=0.96)
    return _save(fig, outdir, "fig7_cascade_supplement")


# Fig. 8 — outcome composition ----------------------------------------------
def fig_outcomes(by_dataset: dict, outdir: str) -> str:
    """Partition every question into correct, answered-wrong, and abstained."""
    order = _dataset_order(by_dataset)
    colors = {"correct": "#168AAD", "wrong": "#D55E00", "abstain": "#D9DEE2"}

    nrows, ncols = _facet_grid(len(order))
    fig, raw_axes = plt.subplots(nrows, ncols, figsize=(COL_DOUBLE, 5.25),
                                 sharex=True, squeeze=False)
    axes = _facet_axes(fig, raw_axes, len(order))
    for j, (ax, ds) in enumerate(zip(axes, order)):
        run = by_dataset[ds][0]
        cfgs = _present(run, MAIN)
        y = np.arange(len(cfgs))
        correct, wrong, abstain = [], [], []
        for cfg in cfgs:
            recs = _records(run, cfg)
            n = len(recs)
            if n == 0:
                # Configuration not evaluated on this dataset. The panels share
                # a y-axis, so the row must exist; drawing it at zero leaves a
                # visibly empty row rather than an implied result.
                correct.append(0.0)
                wrong.append(0.0)
                abstain.append(0.0)
                continue
            c = 100 * sum(r["hit"] for r in recs) / n
            answered = 100 * sum(bool(r.get("pred")) for r in recs) / n
            correct.append(c)
            wrong.append(max(0.0, answered - c))
            abstain.append(max(0.0, 100 - answered))
        left = np.zeros(len(cfgs))
        for key, values in (("correct", correct), ("wrong", wrong), ("abstain", abstain)):
            ax.barh(y, values, left=left, height=0.62, color=colors[key],
                    edgecolor=SURFACE, linewidth=0.7, zorder=2)
            for yi, start, value in zip(y, left, values):
                if value >= 8:
                    txt_color = SURFACE if key != "abstain" else INK_SOFT
                    ax.text(start + value / 2, yi, f"{value:.0f}", ha="center",
                            va="center", fontsize=6.8, color=txt_color)
            left += np.asarray(values)
        ax.set_title(DATASET_SHORT.get(ds, DATASET.get(ds, ds)))
        ax.set_xlim(0, 100)
        ax.set_yticks(y, [short(c) for c in cfgs])
        ax.set_ylim(len(cfgs) - 0.55, -0.55)
        if j % ncols:
            ax.tick_params(labelleft=False)
        _clean(ax, "x")
        _panel_label(ax, chr(ord("a") + j))
    handles = [Patch(facecolor=colors[k], label=label) for k, label in (
        ("correct", "correct"), ("wrong", "answered, wrong"),
        ("abstain", "abstained"))]
    fig.supxlabel("Share of questions (%)", y=0.10)
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.01),
               ncol=3, columnspacing=1.5)
    fig.subplots_adjust(left=0.22, right=0.99, bottom=0.18, top=0.94,
                        wspace=0.46, hspace=0.42)
    return _save(fig, outdir, "fig8_outcome_decomposition")


def fig_calibration(outdir: str, dataset: str = "cwq", n: int = 12,
                    seed: int = 13) -> str | None:
    """Optional cross-encoder calibration plot used by the hyperparameter audit."""
    from bench.probe_scores import probe

    res = probe(dataset, n, seed)
    if not len(res["all"]):
        return None
    fig, ax = plt.subplots(figsize=(COL_SINGLE, 2.45))
    bins = np.linspace(min(res["all"].min(), res["gold"].min()),
                       max(res["all"].max(), res["gold"].max()), 38)
    ax.hist(res["all"], bins=bins, density=True, color="#56B4E9", alpha=0.55,
            label=f"all candidates (n={len(res['all']):,})", zorder=2)
    ax.hist(res["gold"], bins=bins, density=True, histtype="step", lw=1.5,
            color="#D55E00", label=f"answer-bearing (n={len(res['gold']):,})",
            zorder=3)
    ax.axvline(0, color=INK_SOFT, lw=0.9, ls=(0, (3, 2)))
    ax.set_xlabel("Cross-encoder score")
    ax.set_ylabel("Density")
    ax.legend(loc="upper left")
    _clean(ax, "y")
    fig.subplots_adjust(left=0.18, right=0.98, bottom=0.20, top=0.96)
    return _save(fig, outdir, "fig9_ce_calibration")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="+")
    parser.add_argument("--outdir", default="results/figures")
    parser.add_argument("--calibration", action="store_true")
    args = parser.parse_args()

    paths: list[str] = []
    for path in args.paths:
        paths.extend(sorted(glob.glob(path)) or [path])
    by_dataset = load_runs(paths)
    if not by_dataset:
        raise SystemExit("No usable benchmark files found.")
    derive_all(by_dataset)
    _style_rc()

    made = [
        fig_main(by_dataset, args.outdir),
        fig_ablation(by_dataset, args.outdir),
        fig_coverage(by_dataset, args.outdir),
        fig_pareto(by_dataset, args.outdir),
        fig_provenance(by_dataset, args.outdir),
    ]
    for stratum in ("surface_form", "plan_size", "subgraph_size",
                    "answer_cardinality"):
        result = fig_stratified(by_dataset, args.outdir, stratum)
        if result:
            made.append(result)
    made.extend([
        fig_cascade(by_dataset, args.outdir),
        fig_outcomes(by_dataset, args.outdir),
    ])
    if args.calibration:
        result = fig_calibration(args.outdir)
        if result:
            made.append(result)
    print(f"\n[Figures] {len(made)} figures written to {args.outdir}/")


if __name__ == "__main__":
    main()
