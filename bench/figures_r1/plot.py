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
import matplotlib.pyplot as plt  # noqa: E402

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
    "axes.titlelocation": "left", "axes.titleweight": "bold", "axes.titlepad": 5,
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
    for ext in ("png", "pdf", "svg"):
        fig.savefig(FIG / f"{name}.{ext}", dpi=300)   # fixed canvas: identical margins across figures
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


# ------------------------------------------------------------------------------ source policy across backbones (dot plot)
def fig_backbones(rows):
    """Dot plot: one row per backbone, the four policies as markers on a shared accuracy axis."""
    fig, axs = new(2.6, 1, 2, sharey=True)
    bbs = [("gpt-5.4-nano", "gpt-5.4-nano (n = 1,000)"), ("gpt-6-luna", "gpt-6-luna (n = 150)"),
           ("Qwen3.8-27B", "Qwen3.8-27B (n = 200)"), ("Qwen3.8-27B held-out", "Qwen3.8-27B, held-out (n = 200)")]
    pols = [("IO", "No retrieval", GREY, "s"), ("strict", "HDQA-strict", TEAL, "o"), ("cascade", "Strict-first cascade", ORANGE, "D"),
            ("complementary", "HDQA-complementary", BLUE, "o")]
    g = {(r["set"], r["backbone"], r["policy"]): float(r["acc"]) for r in rows}
    for ax, s, letter in zip(axs, ("webqsp", "cwq"), "AB"):
        ax.grid(axis="x"); ax.grid(axis="y", visible=False); ax.set_title(f"{letter}. {SET[s]}")
        for j, (b, _) in enumerate(bbs):
            vals = [g[(s, b, p)] for p, *_ in pols]
            ax.plot([min(vals), max(vals)], [j, j], color="#D5D8DC", lw=2.2, zorder=1, solid_capstyle="round")
            ax.annotate("", xy=(g[(s, b, "complementary")], j), xytext=(g[(s, b, "strict")], j),
                        arrowprops=dict(arrowstyle="-|>", color=BLUE, lw=1.0, shrinkA=4, shrinkB=4), zorder=2)
            for p, lab, col, mk in pols:
                ax.scatter(g[(s, b, p)], j, color=col, marker=mk, s=30 if p != "complementary" else 38, zorder=3,
                           label=lab if j == 0 else None, edgecolor="white", linewidth=0.5)
            ax.text(g[(s, b, "complementary")] + 2.2, j, f"{g[(s, b, 'complementary')] - g[(s, b, 'strict')]:+.1f}", va="center",
                    fontsize=6.4, color=BLUE, fontweight="bold")
            fsv = g.get((s, b, "complementary_format_strict"))
            if fsv is not None and abs(fsv - g[(s, b, "complementary")]) >= 1:
                ax.scatter(fsv, j, marker="|", s=60, color=RED, zorder=3, label="complementary, format-strict")
        ax.set_yticks(range(len(bbs)), [lab for _, lab in bbs]); ax.invert_yaxis(); ax.set_ylim(len(bbs) - 0.5, -0.6)
        ax.set_xlim(20, 100); ax.set_xlabel("Accuracy (%)")
    legend_below(fig, ncol=5)
    save(fig, "fig_policy_backbones")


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


# ------------------------------------------------------------------------------ KGQAGen stress test
def fig_stress(rows):
    g = {(r["regime"], r["arm"]): r for r in rows}
    regs = [("complete_hard", "complete proof,\nhard distractors"), ("complete_random", "complete proof,\nrandom distractors"),
            ("proof75_random", "75% of proof\nedges"), ("proof50_random", "50% of proof\nedges")]
    fig, ax = new(2.7)
    ax.axvspan(-0.45, 1.5, color=SHADE, zorder=0)
    for arm, lab, col, mk, off in (("strict", "HDQA-strict", BLUE, "o", -0.06), ("dense", "Dense RAG", GREY, "s", 0.0),
                                   ("comp", "HDQA-complementary", ORANGE, "^", 0.06)):
        ys = [g[(r, arm)]["acc"] for r, _ in regs]
        lo = [y - g[(r, arm)]["ci_lo"] for y, (r, _) in zip(ys, regs)]; hi = [g[(r, arm)]["ci_hi"] - y for y, (r, _) in zip(ys, regs)]
        ax.errorbar([i + off for i in range(4)], ys, yerr=[lo, hi], fmt=f"-{mk}", color=col, lw=1.3, ms=4, capsize=2, label=lab)
    io = g[("all", "IO")]["acc"]
    ax.axhline(io, color=MUTED, ls="--", lw=0.8, label="No retrieval")
    ax.set_xticks(range(4), [l for _, l in regs]); ax.set_ylim(20, 100); ax.set_xlim(-0.45, 3.45)
    ax.set_ylabel("Strict set EM (%)"); ax.legend(loc="lower left", ncol=2, fontsize=6.4)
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
        rows = [r for r in e2 if r["set"] == s]; xs = list(range(len(rows)))
        ax.set_ylim(30, 100); ax.set_title(ttl)
        for k, lab, col, mk, ls in (("gold_recall_retrieved", "answer retrieved", GREY, "s", "--"),
                                    ("gold_recall_context", "answer in context", MUTED, "s", "-"),
                                    ("acc_strict", "accuracy, strict", TEAL, "o", "-"), ("acc_comp", "accuracy, complementary", BLUE, "o", "-")):
            ys = [r[k] for r in rows]
            ax.plot(xs, ys, ls, marker=mk, color=col, lw=1.3, ms=3.8, label=lab)
        ax.set_xticks(xs, [r["setting"].replace(" shipped", "").replace(", ", ", ") for r in rows]); ax.set_xlim(-0.25, 3.25)
        ax.set_xlabel("(hops, relations per node)"); ax.set_ylabel("%")
    h, l = axs[1, 0].get_legend_handles_labels()
    legend_below(fig, h, l, ncol=4)
    save(fig, "fig_retrieval_bounds")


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


def fig_memory_write(d):
    fig, axs = new(5.4, 2, 2)
    ax = axs[0, 0]; ax.grid(axis="x"); ax.grid(axis="y", visible=False); ax.set_title("A. Conflict detection")
    det = d["det"]
    for i, r in enumerate(det):
        ax.plot([min(r["precision"], r["recall"]), max(r["precision"], r["recall"])], [i, i], color="#C9CCD0", lw=1, zorder=1)
        for k, col, mk, lab in (("precision", BLUE, "o", "precision"), ("recall", TEAL, "s", "recall"), ("false_forgetting", RED, "X", "false forgetting")):
            ax.scatter(r[k], i, color=col, marker=mk, s=20, zorder=3, label=lab if i == 0 else None)
    ax.axhline(1.5, color=MUTED, lw=0.5)
    short = {"Regex router (shipped)": "Regex router", "Fine-tuned pair classifier": "Fine-tuned classifier",
             "LLM extractor, closed schema": "LLM, closed schema", "LLM extractor, open schema": "LLM, open schema", "Zero-shot NLI": "Zero-shot NLI"}
    ax.set_yticks(range(len(det)), [short[r["detector"]] + (" (blind)" if r["set"].startswith("blind") else " (indep.)") for r in det], fontsize=6.3)
    ax.invert_yaxis(); ax.set_xlim(-3, 103); ax.set_xlabel("%")
    ax.legend(loc="upper center", bbox_to_anchor=(0.3, -0.14), ncol=3, fontsize=6.2)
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
    ax = axs[1, 1]; ax.grid(axis="x"); ax.grid(axis="y", visible=False); ax.set_title("D. Read path keeping history")
    ov = {(r["arm"], r["k"]): r for r in d["ov"]}
    tasks = [("update_sh", "update, single"), ("update_mh", "update, multi"), ("history", "history"), ("retention", "retention")]
    yl, yy = [], 0
    for k in (3, 12):
        for key, lab in tasks:
            f, m = ov[("Flat memory + rerank", k)][key], ov[("DCM overlay + rerank", k)][key]
            ax.plot([f, m], [yy, yy], color="#D5D8DC", lw=2.2, zorder=1)
            ax.scatter(f, yy, color=GREY, s=26, zorder=3, label="Flat memory, reranked" if yy == 0 else None)
            ax.scatter(m, yy, color=BLUE, s=26, zorder=3, label="DCM, history kept" if yy == 0 else None)
            yl.append(f"{lab} (top-{k})"); yy += 1
        yy += 0.6
    ys = [i for i in range(4)] + [i + 4.6 for i in range(4)]
    ax.set_yticks(ys, yl, fontsize=6.3); ax.invert_yaxis(); ax.set_xlim(0, 105); ax.set_xlabel("SubEM (%)")
    ax.legend(loc="lower left", fontsize=6.2)
    save(fig, "fig_memory_write_path")


# ------------------------------------------------------------------------------ memory on real conversations, joint task
def fig_memory_real(d):
    fig, axs = new(2.7, 1, 3, gridspec_kw={"width_ratios": [1.15, 1.0, 1.1]})
    ax = axs[0]; ax.set_ylim(0, 70); ax.set_title("A. Real conversations")
    real = d["real"]; benches = list(dict.fromkeys(r["benchmark"] for r in real))
    arms = [("Flat memory", "Flat memory", GREY), ("DCM (stored read path)", "DCM", LBLUE),
            ("Flat + rerank (RAW-RAG-lite)", "Flat memory, reranked", ORANGE), ("DCM overlay + rerank", "DCM, history-preserving reranked", BLUE)]
    g = {(r["benchmark"], r["arm"]): r["judged_acc"] for r in real}; w = 0.2
    for i, (a, lab, col) in enumerate(arms):
        vbars(ax, [j + (i - 1.5) * w for j in range(2)], [g[(b, a)] for b in benches], w, col, lab)
    ax.set_xticks(range(2), [b.split(" (")[0] for b in benches]); ax.set_ylabel("Judged accuracy (%)")
    ax = axs[1]; ax.set_ylim(0, 1.05); ax.set_title("B. Judge agreement")
    jd = d["judge"]; xs = list(range(len(jd)))
    ax.bar(xs, [r["kappa"] for r in jd], 0.6, color=[BLUE if r["arm"] == "DCM" else GREY for r in jd])
    for x, r in zip(xs, jd):
        ax.text(x, r["kappa"] + 0.015, f"{r['kappa']:.2f}", ha="center", fontsize=6.3)
    ax.set_xticks(xs, [f"{'LoCoMo' if r['benchmark'] == 'LoCoMo' else 'LME-S'}\n{r['arm']}" for r in jd], fontsize=5.9)
    ax.set_ylabel("Cohen's κ")
    ax = axs[2]; ax.grid(axis="x"); ax.grid(axis="y", visible=False); ax.set_title("C. Joint task")
    jt = [r for r in d["joint"] if r["system"] != "HDQA(PPAP) + full DCM"]
    names = {"HDQA only": "HDQA only", "HDQA + flat memory": "+ flat memory", "HDQA + DCM without supersession": "+ DCM, no supersession",
             "HDQA + full DCM": "+ DCM", "HDQA + full transcript (reference)": "+ full transcript"}
    for i, r in enumerate(jt):
        v = float(r["history_recovery"]); col = BLUE if r["system"] == "HDQA + full DCM" else GREY
        ax.barh(i, v, 0.6, color=col)
        ax.text(v + 1.5, i, f"{v:.1f}", va="center", fontsize=6.3, color=NAVY if col == BLUE else "#202124", fontweight="bold" if col == BLUE else "normal")
    ax.set_yticks(range(len(jt)), [names[r["system"]] for r in jt]); ax.invert_yaxis(); ax.set_xlim(0, 115)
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


FIGS = [("fig_external_comparators", "comparators", fig_comparators), ("fig_efficiency", "efficiency", fig_efficiency),
        ("fig_policy_backbones", "backbones", fig_backbones), ("fig_failure_stages", "stages", fig_stages),
        ("fig_counterfactual_grounding", "counterfactual", fig_counterfactual), ("fig_kgqagen_stress", "stress", fig_stress),
        ("fig_retrieval_bounds", "bounds", fig_bounds), ("fig_decomposition_controls", "decomposition", fig_decomposition),
        ("fig_memory_write_path", "memory_write", fig_memory_write), ("fig_memory_real_joint", "memory_real", fig_memory_real),
        ("fig_entity_linking", "linking", fig_linking)]


def main():
    d = D.load_all()
    for _, key, fn in FIGS:
        fn(d[key])
    keep = {name for name, _, _ in FIGS}
    for f in FIG.glob("*.*"):   # remove outputs of discarded drafts
        if f.stem not in keep:
            f.unlink()
    print(f"{len(FIGS)} figures written to {FIG.relative_to(REPO)}")


if __name__ == "__main__":
    main()
