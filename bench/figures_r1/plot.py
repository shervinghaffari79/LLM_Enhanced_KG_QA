"""
Publication figures for the revised manuscript. Every value comes from bench/figures_r1/data.py (stored results,
verified against the documented values). All figures share one width (7.0 in, the text width), one font scale and a
constrained layout saved at a fixed canvas size, so margins are identical across figures. Figures carry plain system
names only; sample sizes and test statistics are given in the captions.

    python3 -I bench/figures_r1/plot.py      # writes figures_revision/<name>.{png,pdf,svg}
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patheffects as pe  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.patches import Patch, PathPatch, Rectangle  # noqa: E402
from matplotlib.path import Path as MPath  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import data as D  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
FIG = REPO / "figures_revision"
WIDTH = 7.0

BLUE, LBLUE, TEAL, ORANGE, LORANGE = "#1A73E8", "#8AB4F8", "#12B5CB", "#F28B30", "#F8C291"
GREY, LGREY, RED, NAVY, MUTED, SHADE = "#9AA0A6", "#D2D5D9", "#D93025", "#0B3D91", "#5F6368", "#E8F0FE"
DARK = {BLUE, NAVY, ORANGE, RED, TEAL, GREY}
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 7.5, "axes.titlesize": 8.5, "axes.labelsize": 7.5, "xtick.labelsize": 7,
    "ytick.labelsize": 7, "legend.fontsize": 6.8, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.grid.axis": "y", "grid.color": "#E8E8E8", "grid.linewidth": 0.6, "axes.axisbelow": True,
    "axes.edgecolor": "#555555", "axes.linewidth": 0.7, "svg.fonttype": "none", "pdf.fonttype": 42, "legend.frameon": False,
    "axes.titlelocation": "left", "axes.titleweight": "bold", "axes.titlepad": 5, "svg.hashsalt": "figures-r1",
})
SET = {"webqsp": "WebQSP", "cwq": "CWQ", "metaqa3": "MetaQA 3-hop", "kgqagen": "KGQAGen", "metaqa2": "MetaQA 2-hop"}


def new(h, nrows=1, ncols=1, **kw):
    fig, axs = plt.subplots(nrows, ncols, figsize=(WIDTH, h), layout="constrained", **kw)
    fig.get_layout_engine().set(w_pad=0.06, h_pad=0.06, wspace=0.06, hspace=0.08)
    return fig, axs


def legend_below(fig, handles=None, labels=None, ncol=4):
    if handles is None:
        handles, labels = [], []
        for ax in fig.axes:
            for h, lab in zip(*ax.get_legend_handles_labels()):
                if lab not in labels:
                    handles.append(h); labels.append(lab)
    fig.legend(handles, labels, loc="outside lower center", ncol=ncol, handlelength=1.2, columnspacing=1.2)


def vbars(ax, xs, vals, width, color, label=None, fmt="{:.1f}", inside=True, bold=False):
    ax.bar(xs, vals, width, color=color, label=label, linewidth=0)
    top = ax.get_ylim()[1]
    for x, v in zip(xs, vals):
        if inside:
            ax.text(x, top * 0.02, fmt.format(v), rotation=90, ha="center", va="bottom", fontsize=6.2,
                    color="white" if color in DARK else "#202124", fontweight="bold" if bold else "normal")
        else:
            ax.text(x, v + top * 0.012, fmt.format(v), ha="center", va="bottom", fontsize=6.4,
                    color=NAVY if bold else "#202124", fontweight="bold" if bold else "normal")


def delta(ax, x, y, text, color=BLUE):
    ax.text(x, y, text, ha="center", va="bottom", fontsize=6.6, color=color, fontweight="bold")


def save(fig, name):
    FIG.mkdir(exist_ok=True)
    meta = {"pdf": {"CreationDate": None}, "svg": {"Date": None}, "png": {}}   # no timestamps: reruns are byte-stable
    for ext in ("png", "pdf", "svg"):
        fig.savefig(FIG / f"{name}.{ext}", dpi=300, metadata=meta[ext])   # fixed canvas: identical margins
    plt.close(fig)


# ------------------------------------------------------------------------------ external comparators
def fig_comparators(d):
    fig, axs = new(5.6, 2, 2)
    ax = axs[0, 0]; ax.set_ylim(0, 110); ax.set_title("A. Trained KG-RAG systems, identical questions")
    order = [("HDQA-strict", "HDQA-strict", LBLUE), ("HDQA-cascade", "HDQA-cascade", BLUE), ("RoG", "RoG", ORANGE),
             ("SubgraphRAG + gpt-4o-mini", "SubgraphRAG (gpt-4o-mini)", GREY), ("SubgraphRAG + Llama-3.1-8B", "SubgraphRAG (Llama-3.1-8B)", LGREY)]
    acc = {(r["set"], r["system"]): float(r["acc"]) for r in d["a16"]}; w = 0.16
    for i, (k, lab, col) in enumerate(order):
        vbars(ax, [j + (i - 2) * w for j in range(2)], [acc[(s, k)] for s in ("webqsp", "cwq")], w, col, lab, bold=(k == "HDQA-cascade"))
    ax.set_xticks(range(2), ["WebQSP", "CWQ"]); ax.set_ylabel("Accuracy (%)")
    ax.legend(loc="upper right", fontsize=6, ncol=1, handlelength=1)
    ax = axs[0, 1]; ax.set_ylim(0, 110); ax.set_title("B. Same reader, retrieval exchanged")
    p3 = d["p3"]; xs = list(range(len(p3))); w = 0.34
    vbars(ax, [x - w / 2 for x in xs], [r["hdqa"] for r in p3], w, BLUE, "HDQA retrieval", bold=True)
    vbars(ax, [x + w / 2 for x in xs], [r["sgr"] for r in p3], w, GREY, "SubgraphRAG retrieval")
    ax.scatter([x - w / 2 for x in xs] + [x + w / 2 for x in xs], [r["gic_hdqa"] for r in p3] + [r["gic_sgr"] for r in p3],
               marker="D", s=16, color="white", edgecolor="#202124", zorder=4, label="answer in context")
    ax.set_xticks(xs, [SET[r["set"]] for r in p3]); ax.legend(loc="upper right", fontsize=6)
    ax = axs[1, 0]; ax.set_ylim(0, 110); ax.set_title("C. Transfer to unseen graphs")
    p2 = d["p2"]; xs = list(range(len(p2))); w = 0.25
    vbars(ax, [x - w for x in xs], [r["hdqa"] for r in p2], w, BLUE, "HDQA-cascade", bold=True)
    vbars(ax, xs, [r["rog"] for r in p2], w, ORANGE, "RoG")
    vbars(ax, [x + w for x in xs], [r["rog_relmap"] for r in p2], w, LORANGE, "RoG, relations mapped to graph")
    for x, r in zip(xs, p2):
        delta(ax, x - w / 2, r["hdqa"] + 3, f"+{r['hdqa'] - r['rog']:.0f}")
    ax.set_xticks(xs, [SET[r["set"]] for r in p2]); ax.set_ylabel("Accuracy (%)"); ax.legend(loc="upper left", fontsize=6)
    ax = axs[1, 1]; ax.set_ylim(0, 110); ax.set_title("D. Training-free, same backbone")
    p1 = d["p1"]; xs = list(range(len(p1))); w = 0.36
    for x, r in zip(xs, p1):
        if r["verdict"] == "HDQA better":
            ax.axvspan(x - 0.48, x + 0.48, color=SHADE, zorder=0)
    vbars(ax, [x - w / 2 for x in xs], [r["hdqa"] for r in p1], w, BLUE, "HDQA-cascade", bold=True)
    vbars(ax, [x + w / 2 for x in xs], [r["tog"] for r in p1], w, TEAL, "Think-on-Graph")
    for x, r in zip(xs, p1):
        win = r["verdict"] == "HDQA better"
        delta(ax, x, max(r["hdqa"], r["tog"]) + 3, f"{r['hdqa'] - r['tog']:+.0f}", BLUE if win else MUTED)
    ax.set_xticks(xs, ["WebQSP", "CWQ", "MetaQA 3-hop", "KGQAGen"]); ax.legend(loc="upper left", fontsize=6)
    save(fig, "fig_external_comparators")


# ------------------------------------------------------------------------------ efficiency
def fig_efficiency(d):
    fig, axs = new(2.7, 1, 3, gridspec_kw={"width_ratios": [1.05, 1.15, 1.0]})
    cost = d["cost"]; names = ["WebQSP", "CWQ", "MetaQA\n3-hop", "KGQAGen"]
    ax = axs[0]; ax.grid(axis="x"); ax.grid(axis="y", visible=False); ax.set_title("A. LLM calls per question")
    y = list(range(len(cost))); h = 0.36
    ax.barh([i - h / 2 for i in y], [r["calls_hdqa"] for r in cost], h, color=BLUE, label="HDQA")
    ax.barh([i + h / 2 for i in y], [r["calls_tog"] for r in cost], h, color=TEAL, label="Think-on-Graph")
    for i, r in zip(y, cost):
        ax.text(r["calls_hdqa"] + 0.3, i - h / 2, f"{r['calls_hdqa']:.1f}", va="center", fontsize=6.2,
                color=NAVY, fontweight="bold")
        ax.text(r["calls_tog"] + 0.3, i + h / 2, f"{r['calls_tog']:.1f}", va="center", fontsize=6.2)
    ax.set_yticks(y, names); ax.invert_yaxis(); ax.set_xlim(0, 14); ax.set_xlabel("Calls per question (mean)")
    ax = axs[1]; ax.grid(axis="x"); ax.grid(axis="y", visible=False); ax.set_title("B. Cost per correct answer")
    mets = [("calls", "LLM calls", BLUE, "o"), ("total_tok", "total tokens", ORANGE, "s"), ("out_tok", "generated tokens", RED, "^")]
    ratio = {(r["set"], r["metric"]): r for r in d["ratio"]}
    for i, s in enumerate([r["set"] for r in cost]):
        for j, (m, lab, col, mk) in enumerate(mets):
            r = ratio[(s, m)]; yy = i + (j - 1) * 0.24
            ax.errorbar(r["ratio"], yy, xerr=[[r["ratio"] - r["ci_lo"]], [r["ci_hi"] - r["ratio"]]], fmt=mk, color=col, ms=3.6,
                        capsize=1.5, lw=0.9, label=lab if i == 0 else None)
    ax.axvline(1, color=MUTED, ls="--", lw=0.8)
    ax.set_yticks(range(len(cost)), names); ax.invert_yaxis(); ax.set_xlim(0, 1.15)
    ax.set_xlabel("HDQA ÷ Think-on-Graph")
    ax = axs[2]; ax.set_ylim(0, 72); ax.set_title("C. Wrong answers")
    q = d["qual"]; xs = list(range(len(q))); w = 0.36
    vbars(ax, [x - w / 2 for x in xs], [r["wrong_hdqa"] for r in q], w, BLUE, None, fmt="{:.0f}", inside=False, bold=True)
    vbars(ax, [x + w / 2 for x in xs], [r["wrong_tog"] for r in q], w, TEAL, None, fmt="{:.0f}", inside=False)
    ax.set_xticks(xs, ["WebQSP", "CWQ", "MetaQA\n3-hop", "KGQA-\nGen"], fontsize=6.3); ax.set_ylabel("% of questions")
    legend_below(fig, ncol=6)
    save(fig, "fig_efficiency")


# ------------------------------------------------------------------------------ source policy across backbones (slopegraph)
def fig_backbones(rows):
    """Slopegraph: policies along x, one line per backbone, so the dip from no retrieval to strict reads as a V."""
    fig, axs = new(2.9, 1, 2, sharey=True)
    pols = [("IO", "No\nretrieval"), ("strict", "HDQA-\nstrict"), ("cascade", "Strict-first\ncascade"), ("complementary", "HDQA-\ncomplementary")]
    bbs = [("gpt-5.4-nano", "gpt-5.4-nano (n = 1,000)", NAVY, "o", "-"), ("gpt-6-luna", "gpt-6-luna (n = 150)", ORANGE, "s", "-"),
           ("Qwen3.8-27B", "Qwen3.8-27B (n = 200)", TEAL, "D", "-"),
           ("Qwen3.8-27B held-out", "Qwen3.8-27B, held-out (n = 200)", TEAL, "D", "--")]
    g = {(r["set"], r["backbone"], r["policy"]): float(r["acc"]) for r in rows}
    for ax, s, letter in zip(axs, ("webqsp", "cwq"), "AB"):
        ax.set_title(f"{letter}. {SET[s]}")
        for b, lab, col, mk, ls in bbs:
            ys = [g[(s, b, p)] for p, _ in pols]
            ax.plot(range(4), ys, ls=ls, color=col, lw=1.5, marker=mk, ms=4.6, mfc="white" if ls == "--" else col, mec=col, label=lab)
        fsv = g.get((s, "Qwen3.8-27B", "complementary_format_strict"))
        if fsv is not None and abs(fsv - g[(s, "Qwen3.8-27B", "complementary")]) >= 1:
            ax.scatter(3, fsv, marker="_", s=110, color=RED, zorder=4, linewidths=1.8, label="Qwen3.8-27B, format-strict scoring")
        ax.set_xticks(range(4), [l for _, l in pols]); ax.set_xlim(-0.3, 3.3); ax.set_ylim(20, 92)
    axs[0].set_ylabel("Accuracy (%)")
    legend_below(fig, ncol=3)
    save(fig, "fig_policy_backbones")


# ------------------------------------------------------------------------------ knowledge suppression x pipeline stage (alluvial)
VCOL = {"preserved": BLUE, "lost": RED, "gained": TEAL, "still_wrong": LGREY}
VLAB = {"preserved": "Preserved", "lost": "Lost", "gained": "Gained", "still_wrong": "Still wrong"}
SORDER = ["in_context_correct", "in_context_abstained", "in_context_wrong", "pruned_out", "not_retrieved"]
SLAB = {"in_context_correct": "In context, correct", "in_context_abstained": "In context, abstained",
        "in_context_wrong": "In context, wrong", "pruned_out": "Retrieved, pruned out", "not_retrieved": "Not retrieved"}
VORDER = ["preserved", "lost", "gained", "still_wrong"]


def _ribbon(ax, x0, y0, x1, y1, h, color):
    xm = (x0 + x1) / 2
    verts = [(x0, y0), (xm, y0), (xm, y1), (x1, y1), (x1, y1 - h), (xm, y1 - h), (xm, y0 - h), (x0, y0 - h), (x0, y0)]
    codes = [MPath.MOVETO, MPath.CURVE4, MPath.CURVE4, MPath.CURVE4, MPath.LINETO, MPath.CURVE4, MPath.CURVE4, MPath.CURVE4,
             MPath.CLOSEPOLY]
    ax.add_patch(PathPatch(MPath(verts, codes), facecolor=color, edgecolor="none", alpha=0.55, zorder=1))


def _alluvial(ax, flows, headers):
    """flows: {(backbone, stage, verdict): n}. Columns: backbone without retrieval -> stage -> verdict; ribbons coloured by verdict."""
    halo = [pe.withStroke(linewidth=2.4, foreground="white")]
    N = sum(flows.values()); gap = 0.058; bw = 0.05
    cols = [["known", "unknown"], SORDER, VORDER]
    unit = (1 - gap * (max(len(c) for c in cols) - 1)) / N
    tops = []
    for ci, nodes in enumerate(cols):
        tot = {k: sum(n for key, n in flows.items() if key[ci] == k) for k in nodes}
        h = sum(tot.values()) * unit + gap * (sum(1 for k in nodes if tot[k]) - 1)
        y, pos = 1 - (1 - h) / 2, {}
        for k in nodes:
            if tot[k]:
                pos[k] = (y, tot[k]); y -= tot[k] * unit + gap
        tops.append(pos)
    xs = [0.0, 1.0, 2.0]
    out0 = {k: v[0] for k, v in tops[0].items()}; in1 = {k: v[0] for k, v in tops[1].items()}
    out1 = {k: v[0] for k, v in tops[1].items()}; in2 = {k: v[0] for k, v in tops[2].items()}
    o_b = {"known": 0, "unknown": 1}
    left = sorted(flows.items(), key=lambda kv: (SORDER.index(kv[0][1]), VORDER.index(kv[0][2])))
    ys0 = {}
    for (b, s, v), n in left:
        ys0[(b, s, v)] = out0[b]; out0[b] -= n * unit
    for (b, s, v), n in sorted(flows.items(), key=lambda kv: (VORDER.index(kv[0][2]), o_b[kv[0][0]])):
        _ribbon(ax, xs[0] + bw / 2, ys0[(b, s, v)], xs[1] - bw / 2, in1[s], n * unit, VCOL[v]); in1[s] -= n * unit
    right = {}
    for (b, s, v), n in flows.items():
        right[(s, v)] = right.get((s, v), 0) + n
    ys1 = {}
    for s in SORDER:
        for v in VORDER:
            if (s, v) in right:
                ys1[(s, v)] = out1[s]; out1[s] -= right[(s, v)] * unit
    for (s, v), n in sorted(right.items(), key=lambda kv: (VORDER.index(kv[0][1]), SORDER.index(kv[0][0]))):
        _ribbon(ax, xs[1] + bw / 2, ys1[(s, v)], xs[2] - bw / 2, in2[v], n * unit, VCOL[v]); in2[v] -= n * unit
    for ci, pos in enumerate(tops):
        for k, (y, n) in pos.items():
            col = (NAVY if k == "known" else GREY) if ci == 0 else (MUTED if ci == 1 else VCOL[k])
            ax.add_patch(Rectangle((xs[ci] - bw / 2, y - n * unit), bw, n * unit, color=col, lw=0, zorder=2))
            yc = y - n * unit / 2
            if ci == 0:
                ax.text(xs[0] - bw, yc, f"{'Known' if k == 'known' else 'Unknown'}\n{n}", ha="right", va="center", fontsize=6.6)
            elif ci == 1:
                ax.text(xs[1] + bw * 0.9, yc, f"{SLAB[k]} {n}", ha="left", va="center", fontsize=5.9, zorder=3, path_effects=halo)
            else:
                ax.text(xs[2] + bw, yc, f"{VLAB[k]} {n}", ha="left", va="center", fontsize=6.6)
    if headers:
        for x, t in zip(xs, ("Without retrieval", "Evidence and reply", "Verdict")):
            ax.text(x, 1.06, t, ha="center", va="bottom", fontsize=6.8, color=MUTED, fontweight="bold")
    ax.set_xlim(-0.5, 2.75); ax.set_ylim(-0.02, 1.1); ax.axis("off")


def fig_flows(rows):
    fig, axs = new(5.0, 2, 2)
    letters = iter("ABCD")
    for i, s in enumerate(("webqsp", "cwq")):
        for j, (pol, name) in enumerate((("strict", "strict"), ("complementary", "complementary"))):
            ax = axs[i, j]
            flows = {(r["backbone"], r["stage"], r["verdict"]): int(r["n"]) for r in rows if r["set"] == s and r["policy"] == pol}
            _alluvial(ax, flows, headers=(i == 0))
            ax.set_title(f"{next(letters)}. {SET[s]}, HDQA-{name}", pad=12 if i == 0 else 4)
    legend_below(fig, [Patch(color=VCOL[v], alpha=0.7) for v in VORDER], [VLAB[v] for v in VORDER], ncol=4)
    save(fig, "fig_suppression_flows")


# ------------------------------------------------------------------------------ failure stages
def fig_stages(rows):
    fig, ax = new(2.1); ax.grid(axis="x"); ax.grid(axis="y", visible=False)
    segs = [("correct", "Correct", BLUE), ("in_context_missed", "Answer in context, not given", ORANGE),
            ("pruned_out", "Answer pruned out", RED), ("not_retrieved", "Answer not retrieved", GREY)]
    for i, r in enumerate(rows):
        left = 0
        for k, lab, col in segs:
            v = r[k]
            ax.barh(i, v, left=left, color=col, height=0.62, label=lab if i == 0 else None, edgecolor="white", linewidth=0.6)
            if v >= 4:
                ax.text(left + v / 2, i, f"{v:.1f}", ha="center", va="center", fontsize=6.4, color="white", fontweight="bold")
            left += v
    ax.set_yticks(range(len(rows)), [f"{SET[r['set']]}, {r['policy']}" for r in rows]); ax.invert_yaxis()
    ax.set_xlim(0, 100); ax.set_xlabel("Share of questions (%)")
    legend_below(fig, ncol=4)
    save(fig, "fig_failure_stages")


# ------------------------------------------------------------------------------ provenance audit and format compliance
def fig_provenance(d):
    fig, axs = new(2.75, 1, 3, gridspec_kw={"width_ratios": [1.15, 0.7, 1.4]})
    aud = {r["declared_source"]: r for r in d["audit"]}
    srcs = [("graph", "Graph"), ("mixed", "Mixed"), ("parametric", "Parametric")]
    ax = axs[0]; ax.grid(axis="x"); ax.grid(axis="y", visible=False); ax.set_title("A. Entailed by context")
    for i, (k, _) in enumerate(srcs):
        r = aud[k]; left = 0
        for part, col, lab in (("full", NAVY, "fully"), ("partial", LBLUE, "partly"), ("none", "#F6AEA9", "not")):
            v = 100 * r[part] / r["n"]
            ax.barh(i, v, left=left, color=col, height=0.62, label=lab if i == 0 else None, edgecolor="white", linewidth=0.6)
            if v >= 9:
                ax.text(left + v / 2, i, f"{v:.0f}", ha="center", va="center", fontsize=6.4, color="white" if col == NAVY else "#202124")
            left += v
    ax.set_yticks(range(3), [f"{lab} (n = {aud[k]['n']})" for k, lab in srcs]); ax.invert_yaxis(); ax.set_xlim(0, 100)
    ax.set_xlabel("% of audited answers"); ax.set_ylabel("Declared source")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.27), ncol=3, fontsize=6.2, handlelength=1)
    ax = axs[1]; ax.grid(axis="x"); ax.grid(axis="y", visible=False); ax.set_title("B. Label correct")
    for i, (k, _) in enumerate(srcs):
        r = aud[k]; v = 100 * r["label_valid"] / r["n"]
        ax.barh(i, v, color=TEAL, height=0.62, label="correct" if i == 0 else None)
        ax.barh(i, 100 - v, left=v, color=LGREY, height=0.62, label="incorrect" if i == 0 else None)
        ax.text(v / 2, i, f"{v:.0f}", ha="center", va="center", fontsize=6.4, color="white")
    ax.set_yticks(range(3), [""] * 3); ax.invert_yaxis(); ax.set_xlim(0, 100); ax.set_xlabel("%")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.27), ncol=2, fontsize=6.2, handlelength=1)
    ax = axs[2]; ax.grid(axis="x"); ax.grid(axis="y", visible=False); ax.set_title("C. Reply format")
    comp = d["compliance"]
    for i, r in enumerate(comp):
        ax.scatter(float(r["source_label_given"]), i, marker="o", s=26, color=BLUE, zorder=3, label="SOURCE label given" if i == 0 else None)
        if r["answer_field_given"] != "":
            ax.scatter(float(r["answer_field_given"]), i, marker="s", s=22, color="white", edgecolor=NAVY, zorder=3,
                       label="ANSWER field given" if i == 1 else None)
        else:
            ax.text(2, i, "ANSWER field not logged", va="center", fontsize=5.8, color=MUTED)
    names = {"webqsp": "WebQSP", "cwq": "CWQ", "metaqa3": "MetaQA 3-hop"}
    ax.set_yticks(range(len(comp)), [f"{r['backbone']}, {names[r['set']]}" for r in comp], fontsize=6.2); ax.invert_yaxis()
    ax.set_xlim(0, 104); ax.set_xlabel("% of replies")
    ax.legend(loc="upper center", bbox_to_anchor=(0.4, -0.2), ncol=2, fontsize=6.2, handletextpad=0.3)
    save(fig, "fig_provenance_audit")


# ------------------------------------------------------------------------------ metric-convention sensitivity
def fig_metrics(rows):
    fig = plt.figure(figsize=(WIDTH, 4.2), layout="constrained")
    fig.get_layout_engine().set(w_pad=0.06, h_pad=0.06, hspace=0.06, wspace=0.06)
    sf_top, sf_bot = fig.subfigures(2, 1, height_ratios=[2.35, 1.35])
    g = {(r["set"], r["system"]): r for r in rows}
    conv = [("output_containment", "Output\ncont."), ("answer_containment", "Answer\ncont."), ("any_entity", "Any\nentity"),
            ("strict_em", "Set\nEM")]
    systems = [("IO", "No retrieval", GREY, "s"), ("strict", "HDQA-strict", TEAL, "o"), ("complementary", "HDQA-complementary", BLUE, "o")]
    top = sf_top.subplots(1, 3, sharey=True, gridspec_kw={"width_ratios": [4, 4, 5]})
    for ax, (s_, title) in zip(top, (("webqsp", "A. WebQSP"), ("cwq", "B. CWQ"), ("kgqagen", "C. KGQAGen (proof only)"))):
        cs = conv + ([("lasm", "LASM")] if s_ == "kgqagen" else [])
        for key, lab, col, mk in systems:
            ax.plot(range(len(cs)), [float(g[(s_, key)][c]) for c, _ in cs], "-", marker=mk, color=col, lw=1.5, ms=4, label=lab)
        ax.set_xticks(range(len(cs)), [l for _, l in cs], fontsize=6.3); ax.set_ylim(0, 100); ax.set_xlim(-0.35, len(cs) - 0.65)
        ax.set_title(title)
    top[0].set_ylabel("Accuracy (%)")
    k_ = {sy: g[("kgqagen", sy)] for sy, *_ in systems}
    col = {sy: c for sy, _, c, _ in systems}; name = {sy: lab for sy, lab, _, _ in systems}
    blocks = [("D. Identifier suffix removed (KGQAGen)",
               [(sy, float(k_[sy]["strict_em_with_qid_suffix"]), float(k_[sy]["strict_em"])) for sy, *_ in systems]),
              ("E. Semantic judge added (KGQAGen)", [(sy, float(k_[sy]["strict_em"]), float(k_[sy]["lasm"])) for sy, *_ in systems])]
    bot = sf_bot.subplots(1, 2, sharey=True)
    for ax, (title, items) in zip(bot, blocks):
        ax.grid(axis="x"); ax.grid(axis="y", visible=False); ax.set_title(title, fontsize=8)
        for y, (sy, a, b) in enumerate(items):
            ax.annotate("", xy=(b, y), xytext=(a, y), arrowprops=dict(arrowstyle="-|>", color=col[sy], lw=1.5, shrinkA=0, shrinkB=0))
            ax.scatter(a, y, s=16, color="white", edgecolor=col[sy], zorder=3)
            ax.text(max(a, b) + 2, y, f"{b - a:+.1f}", va="center", fontsize=6.4, color=col[sy], fontweight="bold")
        ax.set_yticks(range(len(items)), [name[sy] for sy, *_ in items], fontsize=6.4); ax.set_ylim(len(items) - 0.5, -0.6)
        ax.set_xlim(0, 108); ax.set_xlabel("Accuracy (%)")
    h, l = top[0].get_legend_handles_labels()
    fig.legend(h, l, loc="outside lower center", ncol=3, handlelength=1.2, columnspacing=1.2)
    save(fig, "fig_metric_conventions")


# ------------------------------------------------------------------------------ counterfactual grounding
def fig_counterfactual(rows):
    g = {(r["policy"], r["condition"]): r for r in rows}
    fig, axs = new(2.7, 1, 2, gridspec_kw={"width_ratios": [1.1, 1]})
    ax = axs[0]; ax.set_ylim(0, 70); ax.set_title("A. Accuracy under evidence interventions")
    conds = [("full", "original\ngraph"), ("del_irr", "other triples\nremoved"), ("del_supp", "supporting\ntriples removed"),
             ("swap", "answer edited\nin graph")]
    w = 0.36
    for i, (pol, col, lab) in enumerate((("strict", TEAL, "HDQA-strict"), ("complementary", BLUE, "HDQA-complementary"))):
        vbars(ax, [j + (i - 0.5) * w for j in range(4)], [g[(pol, c)]["acc"] for c, _ in conds], w, col, lab, inside=False)
    ax.set_xticks(range(4), [l for _, l in conds], fontsize=6.4); ax.set_ylabel("Accuracy (%)"); ax.legend(loc="upper right", fontsize=6.3)
    ax = axs[1]; ax.grid(axis="x"); ax.grid(axis="y", visible=False); ax.set_title("B. Outcomes after the intervention")
    seg = [("acc", "correct", NAVY), ("abstain", "abstained", GREY), ("wrong", "wrong", RED), ("unparsed", "unparsable", LGREY)]
    order = [("strict", "del_supp"), ("complementary", "del_supp"), ("strict", "swap"), ("complementary", "swap")]
    for i, (p, c) in enumerate(order):
        r = dict(g[(p, c)]); r["wrong"] = round(100 - r["acc"] - r["abstain"] - r["unparsed"], 1)
        left = 0
        for k, lab, col in seg:
            ax.barh(i, r[k], left=left, color=col, height=0.6, label=lab if i == 0 else None, edgecolor="white", linewidth=0.5)
            if r[k] >= 7:
                ax.text(left + r[k] / 2, i, f"{r[k]:.0f}", ha="center", va="center", fontsize=6.2, color="white" if col != LGREY else "#202124")
            left += r[k]
    ax.set_yticks(range(4), ["strict, removed", "complementary, removed", "strict, edited", "complementary, edited"])
    ax.invert_yaxis(); ax.set_xlim(0, 100); ax.set_xlabel("Share of questions (%)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.4, -0.2), ncol=4, fontsize=6.3, handlelength=1)
    save(fig, "fig_counterfactual_grounding")


# ------------------------------------------------------------------------------ KGQAGen stress test (broken axis)
def fig_stress(rows):
    g = {(r["regime"], r["arm"]): r for r in rows}
    regs = [("complete_hard", "complete proof,\nhard distractors"), ("complete_random", "complete proof,\nrandom distractors"),
            ("proof75_random", "75% of proof\nedges"), ("proof50_random", "50% of proof\nedges")]
    fig = plt.figure(figsize=(WIDTH, 2.85), layout="constrained")
    fig.get_layout_engine().set(w_pad=0.06, h_pad=0.03, hspace=0.0, wspace=0.06)
    gs = fig.add_gridspec(2, 1, height_ratios=[4.3, 1.0])
    ax = fig.add_subplot(gs[0]); axb = fig.add_subplot(gs[1], sharex=ax)
    for a in (ax, axb):
        a.axvspan(-0.45, 1.5, color=SHADE, zorder=0)
    for arm, lab, col, mk, off in (("strict", "HDQA-strict", BLUE, "o", -0.06), ("dense", "Dense RAG", GREY, "s", 0.0),
                                   ("comp", "HDQA-complementary", ORANGE, "^", 0.06)):
        ys = [g[(r, arm)]["acc"] for r, _ in regs]
        lo = [y - g[(r, arm)]["ci_lo"] for y, (r, _) in zip(ys, regs)]; hi = [g[(r, arm)]["ci_hi"] - y for y, (r, _) in zip(ys, regs)]
        ax.errorbar([i + off for i in range(4)], ys, yerr=[lo, hi], fmt=f"-{mk}", color=col, lw=1.3, ms=4, capsize=2, label=lab)
    io = g[("all", "IO")]
    axb.axhspan(io["ci_lo"], io["ci_hi"], color=LGREY, alpha=0.45, lw=0)
    axb.axhline(io["acc"], color=MUTED, ls="--", lw=0.9, label="No retrieval (95% CI shaded)")
    ax.set_ylim(50, 96); axb.set_ylim(18, 38); axb.set_yticks([20, 30])
    ax.spines["bottom"].set_visible(False); ax.tick_params(axis="x", bottom=False, labelbottom=False)
    axb.spines["top"].set_visible(False)
    kw = dict(marker=[(-1, -0.6), (1, 0.6)], markersize=7, linestyle="none", color="#555555", mec="#555555", mew=0.8, clip_on=False)
    ax.plot([0], [0], transform=ax.transAxes, **kw); axb.plot([0], [1], transform=axb.transAxes, **kw)
    axb.set_xticks(range(4), [l for _, l in regs]); ax.set_xlim(-0.45, 3.45)
    ax.set_ylabel("Strict set EM (%)")
    h1, l1 = ax.get_legend_handles_labels(); h2, l2 = axb.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="lower left", ncol=2, fontsize=6.4)
    save(fig, "fig_kgqagen_stress")


# ------------------------------------------------------------------------------ retrieval bounds
def fig_bounds(d):
    sw, e2 = d["sweep"], d["e2"]
    fig, axs = new(5.2, 2, 2)
    for ax, bound, shipped, xl, ttl in ((axs[0, 0], "relations_per_node", 12, "Relations expanded per node", "A. Recall vs relation cap"),
                                        (axs[0, 1], "hops", 2, "Hop limit", "B. Recall vs hop limit")):
        ax.set_title(ttl)
        for s, col in (("webqsp", BLUE), ("cwq", ORANGE)):
            pts = sorted((r["value"], r["recall"]) for r in sw if r["set"] == s and r["bound"] == bound)
            ax.plot([p[0] for p in pts], [100 * p[1] for p in pts], "-o", color=col, ms=3.6, lw=1.3, label=SET[s])
        ax.axvline(shipped, color=MUTED, ls=":", lw=0.9)
        ax.set_ylim(30, 95); ax.set_xlabel(xl); ax.set_ylabel("Answer among retrieved triples (%)")
        ax.legend(loc="lower right", fontsize=6.4)
    for ax, s, ttl in ((axs[1, 0], "webqsp", "C. End-to-end, WebQSP"), (axs[1, 1], "cwq", "D. End-to-end, CWQ")):
        rows = [r for r in e2 if r["set"] == s]; xs = list(range(len(rows))); w = 0.34
        ax.set_ylim(0, 100); ax.set_title(ttl)
        vbars(ax, [x - w / 2 for x in xs], [r["acc_strict"] for r in rows], w, TEAL, "accuracy, strict")
        vbars(ax, [x + w / 2 for x in xs], [r["acc_comp"] for r in rows], w, BLUE, "accuracy, complementary")
        ax.scatter(xs, [r["gold_recall_retrieved"] for r in rows], marker="D", s=24, color="white", edgecolor="#202124", zorder=4,
                   label="answer retrieved")
        ax.scatter(xs, [r["gold_recall_context"] for r in rows], marker="D", s=24, color="#202124", zorder=4, label="answer in context")
        ax.set_xticks(xs, [r["setting"].replace(" shipped", "") for r in rows])
        ax.set_xlabel("(hops, relations per node)"); ax.set_ylabel("%")
    h, l = axs[1, 0].get_legend_handles_labels()
    legend_below(fig, h, l, ncol=4)
    save(fig, "fig_retrieval_bounds")


# ------------------------------------------------------------------------------ component effects (compact forest plot)
def fig_forest(rows):
    """Budget-matched structural ablations of Table 7 on one shared axis; the no-decomposition arm is left out because
    its context budget is not matched (Fig. 5A)."""
    groups = [("relation-guided retrieval", "Relation-guided retrieval (vs flat dense)", BLUE,
               ["webqsp", "cwq", "kgqagen", "kgqagen_pool"]), ("pruning", "Pruning (vs no pruning)", ORANGE, ["webqsp", "cwq"])]
    names = {"webqsp": "WebQSP", "cwq": "CWQ", "kgqagen": "KGQAGen, proof only", "kgqagen_pool": "KGQAGen, retrieval pool"}
    by = {(r["component"], r["set"]): r for r in rows if r["budget_matched"]}
    fig, ax = new(2.25)
    ax.grid(axis="y", visible=False); ax.grid(axis="x")
    ticks, labels, heads, y = [], [], [], 0.0
    for comp, head, col, sets in groups:
        ticks.append(y); labels.append(head); heads.append(len(ticks) - 1); y += 1
        for ds in sets:
            r = by[(comp, ds)]
            sig = r["holm_significant"]
            ax.plot([r["ci_lo"], r["ci_hi"]], [y, y], color=col, lw=1.6, solid_capstyle="butt", zorder=2)
            ax.plot(r["effect_pp"], y, "o", ms=6.2, mfc=col if sig else "white", mec=col, mew=1.4, zorder=3)
            left = r["ci_hi"] < 0   # wholly negative: label on the left, clear of the zero line
            ax.text(r["ci_lo"] - 0.5 if left else r["ci_hi"] + 0.5, y, f"{r['effect_pp']:+.1f}".replace("-", "\u2212"),
                    va="center", ha="right" if left else "left", fontsize=6.6, color=col)
            ticks.append(y); labels.append(names[ds]); y += 1
        y += 0.35
    ax.axvline(0, color="#555555", lw=0.8, zorder=1)
    ax.set_yticks(ticks, labels)
    for i in heads:
        ax.get_yticklabels()[i].set_fontweight("bold")
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_ylim(y - 0.85, -0.6)
    ax.set_xlim(-11, 20)
    ax.set_xlabel("Accuracy with the component minus without it, points (95% CI)")
    save(fig, "fig_ablation_forest")


# ------------------------------------------------------------------------------ decomposition controls
def fig_decomposition(d):
    fig, axs = new(2.9, 1, 3, gridspec_kw={"width_ratios": [1.2, 1.0, 1.0]})
    ax = axs[0]; ax.set_ylim(0, 75); ax.set_title("A. Matched budgets, CWQ")
    e7 = d["e7"]; buds = ["adaptive", "600", "1000"]
    arms = [("decomposition + relation-guided", "HDQA-strict", NAVY),
            ("no decomposition + relation-guided", "relation-guided, no decomposition", TEAL), ("dense", "Dense RAG", GREY)]
    g = {(r["budget"], r["arm"]): r for r in e7}; w = 0.26
    for i, (a, lab, col) in enumerate(arms):
        xs = [j + (i - 1) * w for j in range(3)]
        vbars(ax, xs, [g[(b, a)]["acc"] for b in buds], w, col, lab)
        ax.scatter(xs, [g[(b, a)]["gold_in_context"] for b in buds], marker="D", s=13, color="white", edgecolor=col, zorder=4)
    ax.scatter([], [], marker="D", s=13, color="white", edgecolor="#202124", label="answer in context")
    ax.set_xticks(range(3), ["adaptive", "600", "1,000"]); ax.set_xlabel("Context budget (tokens)"); ax.set_ylabel("% of questions")
    ax = axs[1]; ax.set_ylim(0, 108); ax.set_title("B. MetaQA")
    mq = d["mq"]; marms = [("Dense RAG (budget = HDQA)", "Dense RAG", GREY), ("No decomposition (hops=pred, budget = HDQA)", "relation-guided, no decomposition", TEAL),
                           ("HDQA-strict (hops=pred)", "HDQA-strict", NAVY), ("HDQA-cascade (hops=pred)", "HDQA-cascade", ORANGE)]
    g2 = {(r["set"], r["arm"]): r for r in mq}; w = 0.2
    for i, (a, lab, col) in enumerate(marms):
        vbars(ax, [j + (i - 1.5) * w for j in range(2)], [g2[(s, a)]["acc"] for s in ("metaqa2", "metaqa3")], w, col, lab, fmt="{:.0f}")
    ax.set_xticks(range(2), ["2-hop", "3-hop"]); ax.set_ylabel("Accuracy (%)")
    ax = axs[2]; ax.set_ylim(0, 90); ax.set_title("C. CoT baselines")
    cot = d["cot"]; carms = [("CoT + Dense RAG", "CoT + dense", LGREY), ("CoT + Relation-Guided", "CoT + relation-guided", LORANGE),
                             ("No decomposition", "relation-guided, no decomposition", TEAL), ("HDQA-strict", "HDQA-strict", NAVY)]
    g3 = {(r["set"], r["arm"]): r["acc"] for r in cot}
    for i, (a, lab, col) in enumerate(carms):
        vbars(ax, [j + (i - 1.5) * w for j in range(2)], [g3[(s, a)] for s in ("webqsp", "cwq")], w, col, lab, fmt="{:.1f}")
    ax.set_xticks(range(2), ["WebQSP", "CWQ"])
    legend_below(fig, ncol=4)
    save(fig, "fig_decomposition_controls")


# ------------------------------------------------------------------------------ memory write path
ABL = {"Flat memory": "Flat memory", "Dedup only (no guard)": "Deduplication only", "Dedup only (+numeric guard)": "Deduplication + guard",
       "Supersession only (learned)": "Supersession only", "Single cylinder": "Single cylinder", "Dual cylinder, no layers": "No abstraction layers",
       "Unrestricted semantic links": "Unrestricted links", "Full DCM (learned supersession + guard)": "Full DCM"}
DET_SHORT = {"Regex router (shipped)": "Regex router", "Fine-tuned pair classifier": "Fine-tuned classifier",
             "LLM extractor, closed schema": "LLM, closed schema", "LLM extractor, open schema": "LLM, open schema", "Zero-shot NLI": "Zero-shot NLI"}
DET_LABEL = {("blind", "Regex router (shipped)"): (27, 72), ("blind", "Fine-tuned pair classifier"): (28, 22),
             ("indep", "Regex router (shipped)"): (7, 8), ("indep", "LLM extractor, closed schema"): (14, 90),
             ("indep", "LLM extractor, open schema"): (23, 40), ("indep", "Zero-shot NLI"): (47, 5),
             ("indep", "Fine-tuned pair classifier"): (26, 105)}


def fig_memory_write(d):
    fig, axs = new(5.6, 2, 2)
    ax = axs[0, 0]; ax.grid(axis="both"); ax.set_title("A. Conflict detection")
    ffmap = LinearSegmentedColormap.from_list("ff", ["#F6C7C3", RED, "#7A1410"])
    for r in d["det"]:
        ff = float(r["false_forgetting"]); blind = r["set"].startswith("blind"); c = ffmap(min(ff, 40) / 40)
        ax.scatter(float(r["recall"]), float(r["precision"]), s=20 + 9 * ff, facecolor="white" if blind else c,
                   edgecolor=c if blind else "#202124", linewidth=1.4 if blind else 0.4, zorder=3)
        tx, ty = DET_LABEL[("blind" if blind else "indep", r["detector"])]
        ax.annotate(f"{DET_SHORT[r['detector']]}, {'blind' if blind else 'indep.'} (FF {ff:.1f}%)", (float(r["recall"]), float(r["precision"])),
                    xytext=(tx, ty), textcoords="data", ha="left", va="center", fontsize=5.9,
                    arrowprops=dict(arrowstyle="-", color="#9AA0A6", lw=0.5, shrinkA=1, shrinkB=4))
    ax.set_xlim(-6, 106); ax.set_ylim(-8, 112); ax.set_xlabel("Recall (%)"); ax.set_ylabel("Precision (%)")
    ax = axs[0, 1]; ax.grid(axis="x"); ax.grid(axis="y", visible=False); ax.set_title("B. Component ablation")
    abl = d["abl"]
    for i, r in enumerate(abl):
        ax.scatter(r["k3"], i - 0.15, color=BLUE, s=18, zorder=3, label="top-3 retrieval" if i == 0 else None)
        ax.scatter(r["k12"], i + 0.15, color=ORANGE, s=18, zorder=3, label="top-12 retrieval" if i == 0 else None)
    full = [r for r in abl if r["config"].startswith("Full DCM")][0]
    ax.axvline(full["k3"], color=BLUE, ls="--", lw=0.7); ax.axvline(full["k12"], color=ORANGE, ls="--", lw=0.7)
    ax.set_yticks(range(len(abl)), [ABL.get(r["config"], r["config"]) for r in abl], fontsize=6.3); ax.invert_yaxis()
    ax.set_xlabel("Overall SubEM (%)"); ax.set_xlim(60, 95); ax.legend(loc="lower left", fontsize=6)
    ax = axs[1, 0]; ax.set_ylim(0, 110); ax.set_title("C. FactConsolidation")
    fc = d["fc"]; g = {(r["size"], r["task"], r["arm"]): r["subem"] for r in fc}
    groups = [("6k", "sh"), ("32k", "sh"), ("6k", "mh"), ("32k", "mh")]; w = 0.36
    vbars(ax, [j - w / 2 for j in range(4)], [g[(s, t, "Flat memory")] for s, t in groups], w, GREY, "Flat memory", fmt="{:.0f}")
    vbars(ax, [j + w / 2 for j in range(4)], [g[(s, t, "DCM (LLM slots)")] for s, t in groups], w, BLUE, "DCM", fmt="{:.0f}", bold=True)
    ax.set_xticks(range(4), ["single\n6k", "single\n32k", "multi\n6k", "multi\n32k"], fontsize=6.3); ax.set_ylabel("SubEM (%)")
    ax.legend(loc="upper right", fontsize=6)
    ax = axs[1, 1]; ax.grid(axis="x"); ax.grid(axis="y", visible=False); ax.set_title("D. History-preserving read path")
    ov = {(r["arm"], r["k"]): r for r in d["ov"]}
    tasks = [("update_sh", "update, single"), ("update_mh", "update, multi"), ("history", "history"), ("retention", "retention")]
    ys, labs, y = [], [], 0.0
    for k in (3, 12):
        for key, lab in tasks:
            dv = ov[("DCM overlay + rerank", k)][key] - ov[("Flat memory + rerank", k)][key]
            ax.barh(y, dv, 0.62, color=BLUE if dv > 0 else "#F28B82")
            ax.text(dv + (1 if dv >= 0 else -1), y, f"{dv:+.1f}", va="center", ha="left" if dv >= 0 else "right", fontsize=6.2)
            ys.append(y); labs.append(f"{lab} (top-{k})"); y += 1
        y += 0.6
    ax.axvline(0, color="#202124", lw=0.8)
    ax.set_yticks(ys, labs, fontsize=6.3); ax.invert_yaxis(); ax.set_xlim(-20, 32)
    ax.set_xlabel("DCM minus reranked flat memory (points)")
    save(fig, "fig_memory_write_path")


# ------------------------------------------------------------------------------ memory on real conversations, judge agreement, joint task
KCAT = [("LoCoMo", "overall", "LoCoMo, all"), ("LoCoMo", "single_hop", "single-hop"), ("LoCoMo", "temporal", "temporal"),
        ("LoCoMo", "multi_hop", "multi-hop"), ("LoCoMo", "open_domain", "open-domain"),
        ("LongMemEval-S", "overall", "LongMemEval-S, all"), ("LongMemEval-S", "single-session-assistant", "single-session assistant"),
        ("LongMemEval-S", "single-session-user", "single-session user"), ("LongMemEval-S", "knowledge-update", "knowledge update"),
        ("LongMemEval-S", "temporal-reasoning", "temporal reasoning"), ("LongMemEval-S", "multi-session", "multi-session"),
        ("LongMemEval-S", "single-session-preference", "single-session preference")]


def fig_memory_real(d):
    fig, axs = new(3.1, 1, 3, gridspec_kw={"width_ratios": [1.1, 1.35, 1.0]})
    ax = axs[0]; ax.set_ylim(0, 70); ax.set_title("A. Real conversations")
    real = d["real"]; benches = list(dict.fromkeys(r["benchmark"] for r in real))
    arms = [("Flat memory", "Flat memory", GREY), ("DCM (stored read path)", "DCM", LBLUE),
            ("Flat + rerank (RAW-RAG-lite)", "Flat memory, reranked", ORANGE), ("DCM overlay + rerank", "DCM, history kept, reranked", BLUE)]
    g = {(r["benchmark"], r["arm"]): r["judged_acc"] for r in real}; w = 0.2
    for i, (a, lab, col) in enumerate(arms):
        vbars(ax, [j + (i - 1.5) * w for j in range(2)], [g[(b, a)] for b in benches], w, col, lab)
    ax.set_xticks(range(2), ["LoCoMo", "LongMem-\nEval-S"], fontsize=6.4); ax.set_ylabel("Judged accuracy (%)")
    ax = axs[1]; ax.grid(axis="x"); ax.grid(axis="y", visible=False); ax.set_title("B. Judge agreement")
    kk = {(r["benchmark"], r["category"]): r for r in d["kappa"]}
    ys, labs, y = [], [], 0.0
    for i, (b, c, lab) in enumerate(KCAT):
        if i == 5:
            y += 0.6
        r = kk[(b, c)]; kd, kf = float(r["kappa_dcm"]), float(r["kappa_flat"])
        weak = kd < 0.6
        ax.hlines(y, 0, kd, color=RED if weak else BLUE, lw=1.3)
        ax.scatter(kd, y, s=22, color=RED if weak else BLUE, zorder=3)
        ax.scatter(kf, y, s=20, color="white", edgecolor=MUTED, zorder=3)
        if weak:
            ax.text(kd + 0.04, y - 0.05, f"{kd:.2f}", fontsize=6.2, color=RED, va="center", fontweight="bold")
        ys.append(y); labs.append(f"{lab} ({r['n']})"); y += 1
    ax.set_yticks(ys, labs, fontsize=6.1); ax.invert_yaxis(); ax.set_xlim(0, 1.05)
    ax.set_xlabel("Cohen's κ  (filled: DCM; open: flat memory)")
    ax = axs[2]; ax.grid(axis="x"); ax.grid(axis="y", visible=False); ax.set_title("C. Joint task")
    jt = [r for r in d["joint"] if r["system"] != "HDQA(PPAP) + full DCM"]
    names = {"HDQA only": "HDQA only", "HDQA + flat memory": "+ flat memory", "HDQA + DCM without supersession": "+ DCM, no supersession",
             "HDQA + full DCM": "+ DCM", "HDQA + full transcript (reference)": "+ full transcript"}
    for i, r in enumerate(jt):
        v = float(r["history_recovery"]); col = BLUE if r["system"] == "HDQA + full DCM" else GREY
        ax.barh(i, v, 0.6, color=col)
        ax.text(v + 1.5, i, f"{v:.1f}", va="center", fontsize=6.3, color=NAVY if col == BLUE else "#202124", fontweight="bold" if col == BLUE else "normal")
    ax.set_yticks(range(len(jt)), [names[r["system"]] for r in jt]); ax.invert_yaxis(); ax.set_xlim(0, 118)
    ax.set_xlabel("Preference recovered (%)")
    h, l = axs[0].get_legend_handles_labels()
    legend_below(fig, h, l, ncol=4)
    save(fig, "fig_memory_real_joint")


# ------------------------------------------------------------------------------ entity linking
def fig_linking(rows):
    fig, axs = new(2.5, 1, 2, sharey=True)
    conds = [("gold_anchors", "benchmark\nentities"), ("drop20_anchors", "20% of anchors\ndropped"), ("drop40_anchors", "40% of anchors\ndropped"),
             ("predicted_open_anchors", "question-only\nlinker")]
    g = {(r["set"], r["anchors"], r["policy"]): r for r in rows}
    for ax, s, letter in zip(axs, ("webqsp", "cwq"), "AB"):
        ax.set_ylim(0, 100); ax.set_title(f"{letter}. {SET[s]}"); w = 0.36
        for i, (p, col, lab) in enumerate((("strict", TEAL, "HDQA-strict"), ("comp", BLUE, "HDQA-complementary"))):
            xs = [j + (i - 0.5) * w for j in range(4)]
            ys = [float(g[(s, c, p)]["acc"]) for c, _ in conds]
            lo = [y - float(g[(s, c, p)]["ci_lo"]) for y, (c, _) in zip(ys, conds)]
            hi = [float(g[(s, c, p)]["ci_hi"]) - y for y, (c, _) in zip(ys, conds)]
            ax.bar(xs, ys, w, color=col, label=lab, yerr=[lo, hi], error_kw=dict(lw=0.7, capsize=1.5, ecolor=MUTED))
            for x, y in zip(xs, ys):
                ax.text(x, 2, f"{y:.0f}", ha="center", fontsize=6.2, color="white", fontweight="bold")
        ax.set_xticks(range(4), [l for _, l in conds], fontsize=6.4)
    axs[0].set_ylabel("Accuracy (%)")
    h, l = axs[0].get_legend_handles_labels()
    legend_below(fig, h, l, ncol=2)
    save(fig, "fig_entity_linking")


# ------------------------------------------------------------------------------ subgraph-size strata
def fig_strata(rows):
    fig, axs = new(2.6, 1, 2, sharey=True)
    g = {(r["set"], r["stratum"], r["arm"]): r for r in rows}
    st = [("small", "small\n(<2k triples)"), ("medium", "medium\n(2k–5k)"), ("large", "large\n(≥5k)")]
    for ax, s, letter in zip(axs, ("webqsp", "cwq"), "AB"):
        ax.set_title(f"{letter}. {SET[s]}"); w = 0.36
        for i, (arm, lab, col) in enumerate((("dense", "Dense retrieval minus HDQA-strict", GREY),
                                             ("complementary", "HDQA-complementary minus HDQA-strict", BLUE))):
            xs = [j + (i - 0.5) * w for j in range(3)]
            v = [float(g[(s, k, arm)]["diff_pp"]) for k, _ in st]
            lo = [x - float(g[(s, k, arm)]["ci_lo"]) for x, (k, _) in zip(v, st)]
            hi = [float(g[(s, k, arm)]["ci_hi"]) - x for x, (k, _) in zip(v, st)]
            ax.bar(xs, v, w, color=col, label=lab, yerr=[lo, hi], error_kw=dict(lw=0.8, capsize=2, ecolor="#202124"))
            for x, val, l_, h_ in zip(xs, v, lo, hi):
                yy = val + h_ + 1.5 if val >= 0 else val - l_ - 1.5
                ax.text(x, yy, f"{val:+.1f}", ha="center", va="bottom" if val >= 0 else "top", fontsize=6.2)
        ax.axhline(0, color="#202124", lw=0.8)
        ax.set_xticks(range(3), [f"{lab}\nn = {g[(s, k, 'dense')]['n']}" for k, lab in st], fontsize=6.4)
        ax.set_ylim(-42, 52)
    axs[0].set_ylabel("Accuracy difference, points (95% CI)")
    legend_below(fig, ncol=2)
    save(fig, "fig_subgraph_strata")


FIGS = [("fig_external_comparators", "comparators", fig_comparators), ("fig_ablation_forest", "forest", fig_forest), ("fig_decomposition_controls", "decomposition", fig_decomposition),
        ("fig_kgqagen_stress", "stress", fig_stress), ("fig_suppression_flows", "flows", fig_flows), ("fig_failure_stages", "stages", fig_stages),
        ("fig_policy_backbones", "backbones", fig_backbones), ("fig_provenance_audit", "provenance", fig_provenance),
        ("fig_counterfactual_grounding", "counterfactual", fig_counterfactual), ("fig_efficiency", "efficiency", fig_efficiency),
        ("fig_memory_real_joint", "memory_real_k", fig_memory_real), ("fig_memory_write_path", "memory_write", fig_memory_write),
        ("fig_metric_conventions", "metrics", fig_metrics), ("fig_retrieval_bounds", "bounds", fig_bounds),
        ("fig_subgraph_strata", "strata", fig_strata), ("fig_entity_linking", "linking", fig_linking)]


def main():
    d = D.load_all()
    d["memory_real_k"] = {**d["memory_real"], "kappa": d["kappa"]}
    for _, key, fn in FIGS:
        fn(d[key])
    keep = {name for name, _, _ in FIGS}
    for f in FIG.glob("*.*"):   # remove outputs of retired figures
        if f.stem not in keep:
            f.unlink()
    print(f"{len(FIGS)} data figures written to {FIG.relative_to(REPO)}")


if __name__ == "__main__":
    main()
