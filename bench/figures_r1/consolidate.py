"""
Second revision step for the manuscript, run after insert_figures.py: the figure set the authors chose, with tables in
place of the figures that were not kept.

* \\rvfigstrue shows the revised figure set:
  * Figs. 2, 4, 10, 11 and 13, Fig. E.20 and Table C.19 are hidden;
  * Fig. D.18 is replaced by the paired-difference chart;
  * the metric-convention chart is added in Section 8.4;
  * text references to hidden figures point to the tables that hold their numbers;
  * the Fig. 7 caption is corrected.
* \\rvtabstrue shows the new tables, each placed next to its discussion: the KGQAGen stress test and the memory results
  (replacing the two revision figures that were not kept), the stages at which known answers are lost, the provenance
  audit, and the subgraph strata.
* Every change carries a [REVISION NOTE -- REMOVE BEFORE SUBMISSION] box shown with \\rvannottrue.
* With \\rvfigsfalse, \\rvtabsfalse and \\rvannotfalse the compiled text is the submitted manuscript.
* Hard-coded table numbers in the notes become \\ref, so they follow the new numbering.

    python3 -I bench/figures_r1/tables.py                          # writes tables_revision/*.tex
    python3 -I bench/figures_r1/consolidate.py <manuscript.tex>    # edits the file in place; refuses to run twice
"""
from __future__ import annotations

import importlib.util
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
TAB = HERE.parents[1] / "tables_revision"
spec = importlib.util.spec_from_file_location("insert_figures", HERE / "insert_figures.py")
INS = importlib.util.module_from_spec(spec)
spec.loader.exec_module(INS)
OLD = {f["label"]: f for f in INS.FIGS}

PREAMBLE = r"""\newif\ifrvtabs \rvtabstrue
\DeclareRobustCommand{\rvswap}[2]{\ifrvfigs#2\else#1\fi}
\newcommand{\rvtabref}[1]{\ifrvtabs Table~\ref{#1}\else a new table (hidden)\fi}
"""
RESTORE = r"\texttt{\textbackslash rvfigsfalse} restores it"


# ----------------------------------------------------------------------------------- text helpers
def once(text: str, old: str) -> int:
    n = text.count(old)
    if n != 1:
        raise SystemExit(f"expected one occurrence, found {n}: {old[:90]!r}")
    return text.index(old)


def replace(text: str, old: str, new: str) -> str:
    i = once(text, old)
    return text[:i] + new + text[i + len(old):]


def match_brace(text: str, k: int) -> int:
    """Index of the brace closing the group that opens at text[k]; escaped braces are skipped."""
    assert text[k] == "{"
    depth, i = 0, k
    while i < len(text):
        c = text[i]
        if c == "\\":
            i += 2
            continue
        depth += c == "{"
        depth -= c == "}"
        if depth == 0:
            return i
        i += 1
    raise ValueError("unbalanced braces")


def env_span(text: str, label: str, env: str) -> tuple[int, int]:
    i = once(text, "\\label{" + label + "}")
    s = text.rfind("\\begin{" + env + "}", 0, i)
    e = text.index("\\end{" + env + "}", i) + len("\\end{" + env + "}")
    return s, e


def revision_block(text: str, label: str) -> tuple[int, int]:
    """Span of a figure inserted by insert_figures.py: \\ifrvfigs ... \\fi plus its note."""
    i = once(text, "\\label{" + label + "}")
    s = text.rfind("\\ifrvfigs\n\\begin{figure}", 0, i)
    j = text.index("\\fi\n\\rvfignote{", i) + len("\\fi\n\\rvfignote")
    return s, match_brace(text, j) + 2


def note(body: str, switch: str) -> str:
    """A revision note, shown only when the change it describes is switched on (so its references resolve)."""
    return f"\\if{switch}\n\\rvfignote{{{body}}}\n\\fi\n"


def table_block(name: str, body: str) -> str:
    return "\n\\ifrvtabs\n" + (TAB / f"{name}.tex").read_text() + "\\fi\n" + note(body, "rvtabs") + "\n"


def figure(file: str, caption: str, label: str) -> str:
    return ("\\begin{figure}[!htbp]\n\\centering\n" f"\\includegraphics[width=\\textwidth]{{figures/{file}.pdf}}\n"
            f"\\caption{{{caption}}}\n\\label{{{label}}}\n\\end{{figure}}\n")


# ----------------------------------------------------------------------------------- figures hidden in the revised set
HIDDEN = {
    "fig:main": r"Table~\ref{tab:main} holds every value; the text now cites it. Fig.~\ref{fig:policy-backbones} shows the main "
                r"policy arms across backbones.",
    "fig:ablation": r"Table~\ref{tab:ablation} holds every value; all of them reproduce from the stored per-question runs "
                    r"(\texttt{results/figures\_r1/fig\_ablation\_forest.csv}). \textbf{Revise:} the no-decomposition rows are "
                    r"not budget-matched (Fig.~\ref{fig:decomposition-controls}A); say so in the table note.",
    "fig:coverage": r"Table~\ref{tab:coverage} holds every value; Fig.~\ref{fig:outcomes} keeps the correct, wrong and "
                    r"abstained shares.",
    "fig:provenance": r"Table~\ref{tab:provenance-detail} holds every value and leaves the KGQAGen cells that were never run "
                      r"blank (the figure drew them as 0\%); \rvtabref{tab:provenance-audit} adds entailment and label validity.",
    "fig:cost": r"Table~\ref{tab:efficiency} holds every value; Fig.~\ref{fig:efficiency-tog} is the efficiency figure.",
    "fig:cascade": r"Table~\ref{tab:cascade} holds the cascade numbers. The figure plotted a \emph{fixed-budget pruner} series "
                   r"that the text never defines: define it in Section~\ref{subsec:implementation} or leave it out of the table.",
}

# ----------------------------------------------------------------------------------- references to hidden figures and tables
SWAPS = [
    (r"Table~\ref{tab:main}; Table~\ref{tab:ablation}; Fig.~\ref{fig:main}; Fig.~\ref{fig:ablation}",
     r"Tables~\ref{tab:main} and \ref{tab:ablation}"),
    (r"Table~\ref{tab:ablation}; Fig.~\ref{fig:ablation}", r"Table~\ref{tab:ablation}"),
    (r"Figs.~\ref{fig:coverage}, \ref{fig:provenance}, \ref{fig:cost}; Tables~", r"Tables~"),
    (r"Table~\ref{tab:main}; Figs.~\ref{fig:main}, \ref{fig:ablation}", r"Tables~\ref{tab:main} and \ref{tab:ablation}"),
    (r"as reported in Fig.~\ref{fig:provenance}.", r"as reported in Table~\ref{tab:provenance-detail}."),
    ("Fig.~\\ref{fig:coverage}\nreports coverage", "Table~\\ref{tab:coverage}\nreports coverage"),
    (r"the citation rate in Fig.~\ref{fig:provenance}.", r"the citation rate in Table~\ref{tab:provenance-detail}."),
    ("despite overlapping intervals in\nFig.~\\ref{fig:main}.", "even though the Wilson intervals of the two configurations overlap."),
    ("and Fig.~\\ref{fig:ablation} marks only the\neffects that survive correction.",
     "and only the\neffects that survive correction are called significant."),
    (r"\rvhl{r-sota}{Table~\ref{tab:main} and Fig.~\ref{fig:main} give the end-to-end results}",
     r"\rvhl{r-sota}{Table~\ref{tab:main} gives the end-to-end results}"),
    (r"Table~\ref{tab:ablation} and Fig.~\ref{fig:ablation} report each component", r"Table~\ref{tab:ablation} reports each component"),
    (r", the same orientation as Fig.~\ref{fig:ablation}:", ":"),
    (r"the deficit visible in Fig.~\ref{fig:main}.", r"the deficit in Table~\ref{tab:main}."),
    (r"and Fig.~\ref{fig:coverage} (numbers in Table~\ref{tab:coverage}) separates the two.",
     r"and Table~\ref{tab:coverage} separates the two."),
    (r"Coverage and selective accuracy underlying Fig.~\ref{fig:coverage}.", "Coverage and selective accuracy by configuration."),
    ("Fig.~\\ref{fig:provenance} reports the two provenance measures defined in\n"
     "Section~\\ref{subsec:provenance-method}, tabulated in Table~\\ref{tab:provenance-detail}.",
     "Table~\\ref{tab:provenance-detail} reports the two provenance measures defined in\nSection~\\ref{subsec:provenance-method}."),
    ("It is shown in\nFig.~\\ref{fig:provenance} to make", "It is shown in\nTable~\\ref{tab:provenance-detail} to make"),
    (r"Groundedness and citation rate underlying Fig.~\ref{fig:provenance}.", "Groundedness and citation rate by configuration."),
    (r"\rvhl{r-eff}{Table~\ref{tab:efficiency} and Fig.~\ref{fig:cost} report what this accuracy costs.}",
     r"\rvhl{r-eff}{Table~\ref{tab:efficiency} reports what this accuracy costs.}"),
    (r"sits on the Pareto front in Fig.~\ref{fig:cost}.", r"sits on the accuracy--cost Pareto front (Table~\ref{tab:efficiency})."),
    (r"Coverage and selective accuracy in Fig.~\ref{fig:coverage} are the", r"Coverage and selective accuracy in Table~\ref{tab:coverage} are the"),
    (r"(Table~\ref{tab:retrieval-sweep}). Raising", r"(Fig.~\ref{fig:retrieval-bounds}). Raising"),
]

# ----------------------------------------------------------------------------------- captions and notes of kept revision figures
CAPTION_EDITS = {
    "fig:policy-backbones": [
        ("the strict-first cascade and HDQA-complementary",
         "the strict-first cascade (the strict answer, or the complementary answer when strict abstains) and HDQA-complementary")],
    "fig:efficiency-tog": [
        ("with 95\\% paired-bootstrap intervals; the dashed line marks equal cost.",
         "with 95\\% paired-bootstrap intervals; the dashed line marks equal cost. On MetaQA 3-hop HDQA uses 20\\% more total "
         "tokens per question but 0.86 times Think-on-Graph's total tokens per correct answer, because it answers 20 points "
         "more questions correctly.")],
    "fig:memory-write-path": [
        ("(D) Current-state updates, history recovery and retention when superseded entries remain retrievable, against a "
         "reranked flat store, without any history flag at query time.",
         "(D) DCM with superseded entries kept retrievable minus a reranked flat store, in points, for current-state updates, "
         "history recovery and retention at top-3 and top-12 retrieval; no history flag is given at query time.")],
}
NOTE_EDITS = {
    "fig:policy-backbones": [
        (r"\textbf{Sources:} Table~\ref{tab:main} and Table~\ref{tab:cascade} (gpt-5.4-nano), ",
         r"\textbf{Sources:} the stored gpt-5.4-nano runs of Table~\ref{tab:main}, "),
        (r"data in \texttt{fig\_r3\_backbones.csv}.",
         r"data in \texttt{fig\_r3\_backbones.csv}. The cascade is recomputed per question for every backbone as the strict "
         r"answer, or the complementary answer when strict abstains (gpt-5.4-nano 82.5 / 58.3); Table~\ref{tab:cascade} falls "
         r"back to the no-retrieval answer instead (81.5 / 52.5)."),
        (r"conditional on the backbone.", r"conditional on the backbone; use one cascade definition across the paper, or name both.")],
    "fig:retrieval-bounds": [
        (r"\textbf{Type:} replaces Table~\ref{tab:retrieval-sweep} (keep the table until the text is updated, then delete it).",
         r"\textbf{Type:} new figure; replaces Table~C.19 of the submitted version, hidden with \texttt{\textbackslash rvfigstrue}."),
        (r"($n = 150$; the values in Table~\ref{tab:retrieval-sweep})", r"($n = 150$; the values in Table~C.19)")],
    "fig:failure-stages": [
        (r"Add the stage counts for the gpt-5.4-nano lost cases from \texttt{results/revision\_diagnostics.json} if the "
         r"Table~\ref{tab:knowledge} sample is kept.",
         r"The stages of the gpt-5.4-nano lost questions of Table~\ref{tab:knowledge} are in \rvtabref{tab:lost-stages}; the "
         r"known and unknown flows behind this figure are in \rvtabref{tab:knowledge-stages}.")],
    "fig:memory-write-path": [
        (r"history is recovered 85--92.5\% of the time without a flag.",
         r"history is recovered 85.0--92.5\% of the time without a flag, less often than by the reranked flat store "
         r"(97.5--100\%), while updates gain 5.0--12.5 points.")],
}

FIG7_OLD = "Questions known by the no-KG backbone that retrieval preserves or suppresses, and questions retrieval newly answers."
FIG7_NEW = (r"Outcome of every question by configuration (gpt-5.4-nano): share answered correctly, answered wrongly, and abstained "
            r"on WebQSP (a), CWQ (b), and KGQAGen with the supplied proof (c) or with the retrieval pool (d). Which known answers "
            r"retrieval preserves or loses is reported in Table~\ref{tab:knowledge}.")

STRATA_CAPTION = (r"Paired accuracy difference to HDQA-strict by supplied subgraph size (gpt-5.4-nano, $n = 1{,}000$ per dataset): "
                  r"dense retrieval minus HDQA-strict and HDQA-complementary minus HDQA-strict on WebQSP (A) and CWQ (B), in "
                  r"points with 95\% paired-bootstrap intervals; the number of questions is given below each group. "
                  r"Parsed-answer containment.")
METRIC_CAPTION = (r"The same predictions scored under different answer-matching conventions (gpt-5.4-nano). (A--C) Output "
                  r"containment, answer containment, any-entity match and strict set EM (and LASM on KGQAGen) for the "
                  r"no-retrieval baseline, HDQA-strict and HDQA-complementary on WebQSP, CWQ and KGQAGen with the supplied "
                  r"proof. (D) Strict set EM on KGQAGen before and after the trailing Wikidata identifier is removed from "
                  r"answers. (E) Strict set EM and the semantic judge (LASM) on KGQAGen. Numbers give the change in points.")

NOTES = {
    "fig7": r"\textbf{Type:} caption corrected; the submitted caption described Table~\ref{tab:knowledge}, not the bars.",
    "strata_fig": (r"\textbf{Type:} replaces the four-panel figure; its KGQAGen panels repeated Table~\ref{tab:ablation}. "
                   r"\textbf{Sources:} the stored gpt-5.4-nano runs of Table~\ref{tab:main}, stratified with "
                   r"\texttt{bench.analysis.strata}; data in \texttt{results/figures\_r1/fig\_subgraph\_strata.csv}. "
                   r"\textbf{Revise:} the submitted caption and Section~\ref{subsec:discussion-retrieval} say the advantage of "
                   r"relation-guided retrieval is concentrated in the larger subgraphs; on WebQSP the data show the opposite "
                   r"(see the note under \rvtabref{tab:strata-levels}). \textbf{Message:} on WebQSP the gap to dense retrieval "
                   r"closes as subgraphs grow ($-27.1$, $-16.2$, $-2.8$ points; the last interval includes 0); on CWQ it widens "
                   r"($-3.3$, $-5.9$, $-7.1$). The complementary policy gains 14.6--38.4 points in every stratum."),
    "metric_fig": (r"\textbf{Type:} new figure. \textbf{Sources:} the stored predictions of the runs in Table~\ref{tab:main}, "
                   r"rescored in \texttt{bench/figures\_r1/data.py}, and \texttt{results/lasm\_verdicts.json}; data in "
                   r"\texttt{fig\_metric\_conventions.csv}. \textbf{Revise:} Table~\ref{tab:metric-sensitivity} gives 95.3 and 95.2 "
                   r"for KGQAGen HDQA-strict output containment; the stored value is 95.0 in both regimes (the cells repeat answer "
                   r"containment), as the text says. \textbf{Message:} on KGQAGen the strict-EM convention decides the reading: "
                   r"with the identifier suffix kept HDQA-strict scores 18.2, with it removed 85.8, while the no-retrieval baseline "
                   r"does not move; the semantic judge adds 16.3 points to the no-retrieval baseline and 0.7 to HDQA-strict."),
    "c19": (r"\textbf{Type:} table hidden in the revised version; Fig.~\ref{fig:retrieval-bounds} replaces it (" + RESTORE + "). "
            r"\textbf{Revise:} its relation-cap values come from a 150-question sweep and differ from the 1{,}000-question sweep "
            r"of Fig.~\ref{fig:retrieval-bounds}A (0.753 / 0.620 against 79.1 / 59.9\% at 12 relations); "
            r"Section~\ref{subsec:retrieval} quotes the 150-question values, so name the sample there."),
    "tab_stress": (r"\textbf{Type:} new table; replaces the KGQAGen stress-test figure. \textbf{Sources:} "
                   r"\texttt{results/v2/qwen\_exp4\_kgqagen\_stress\_predicted\_anchors.json}; data in \texttt{fig\_r6\_stress.csv} "
                   r"and \texttt{tab\_stress\_paired.csv}. \textbf{Revise:} the KGQAGen paragraph of Section~\ref{subsec:ablation}, "
                   r"the 15.4-point claim in the abstract and Section~\ref{subsec:limitations}: confine the advantage to complete "
                   r"evidence. \textbf{Message:} HDQA-strict is ahead of dense retrieval only when the proof is complete "
                   r"(8 : 1 and 7 : 1 questions), not when proof edges are missing; the complementary policy loses accuracy as the "
                   r"proof thins because more of its replies omit the \texttt{ANSWER:} field (8.0--27.5\%)."),
    "tab_lost": (r"\textbf{Type:} new table (where known answers are lost). \textbf{Sources:} "
                 r"\texttt{results/revision\_diagnostics.json} (\texttt{bench/revision\_diagnostics.py}), replaying the stored "
                 r"gpt-5.4-nano runs; data in \texttt{tab\_nano\_lost\_stages.csv}. \textbf{Revise:} "
                 r"Section~\ref{subsec:knowledge-interaction}, which attributes the losses to suppression alone. \textbf{Message:} "
                 r"on WebQSP a third of the lost questions get a wrong entity (63 of 185) and 57 are abstentions with the answer in "
                 r"the context; on CWQ abstentions dominate (234 of 267): 119 with the answer in the context and 106 before it "
                 r"(not in the subgraph or missed by traversal). Pruning accounts for 14 and 9. The complementary policy recovers "
                 r"139 and 179 of them."),
    "tab_flows": (r"\textbf{Type:} new table; holds the known/unknown flows by stage (the data of the knowledge-flow chart that "
                  r"was not kept). \textbf{Sources:} \texttt{results/v2/qwen\_exp1\_5\_cross\_backbone\_cot.json} (per question); "
                  r"data in \texttt{fig\_suppression\_flows.csv}; the lost and gained totals reproduce the run's knowledge-interaction "
                  r"summary. \textbf{Message:} CWQ strict loses 35 known answers, 18 never retrieved and 14 abstained with the answer "
                  r"in the context; the complementary policy loses 15 and gains 44."),
    "tab_prov": (r"\textbf{Type:} new table (R2 Maj 6, R5 Maj 8); with Table~\ref{tab:provenance-detail} it replaces the "
                 r"groundedness figure. \textbf{Sources:} \texttt{results/provenance\_audit\_90.json} "
                 r"(\texttt{bench/provenance\_audit.py}), the stored runs of Table~\ref{tab:main}, "
                 r"\texttt{results/gpt6\_luna\_replication.json}, \texttt{results/v2/qwen\_exp1\_5\_cross\_backbone\_cot.json}, "
                 r"\texttt{qwen\_exp6b\_metaqa\_predhops.json}; data in \texttt{fig\_provenance\_audit.csv} and "
                 r"\texttt{fig\_format\_compliance.csv}. \textbf{Revise:} Section~\ref{subsec:provenance-results}: report label "
                 r"validity ($n = 88$; 34.8\% for parametric labels), not the share that ``avoided a false graph claim''. "
                 r"\textbf{Message:} three quarters of graph-declared answers are fully entailed by the context; parametric labels "
                 r"are correct for about a third; Qwen3.8-27B omits the label on a third of CWQ replies and on most MetaQA replies."),
    "tab_mem": (r"\textbf{Type:} new table; with \rvtabref{tab:joint-task} it replaces the figure on real conversations. "
                r"\textbf{Sources:} \texttt{results/v2/qwen\_dcm\_locomo.json}, \texttt{qwen\_dcm\_longmemeval.json}, "
                r"\texttt{results/v3/v3\_rawrag\_lite.json}, \texttt{v3\_dcm\_overlay\_real.json}, "
                r"\texttt{results/v2/dcm\_independent\_judge\_v2.json}; data in \texttt{fig\_r10*.csv}, \texttt{fig\_kappa\_by\_category.csv} "
                r"and \texttt{tab\_memory\_paired.csv}. \textbf{Revise:} the ranking statements in Section~\ref{subsec:memory-results} "
                r"(they conflict with Section~\ref{subsec:limitations}); state that the gpt-5.4-nano figures in "
                r"Tables~\ref{tab:longmemeval-memory} and \ref{tab:locomo-memory} are self-judged; the preference split has "
                r"$\kappa = 0.44$ ($n = 20$), and the 0.39 in earlier documents comes from the superseded first judging run. "
                r"\textbf{Message:} on real conversations DCM matches a reranked flat store but does not beat it; the judge agrees "
                r"with an independent judge ($\kappa$ 0.90--0.96 overall), least on preference questions."),
    "tab_joint": (r"\textbf{Type:} new table. \textbf{Sources:} \texttt{results/v3/v3\_joint\_eval.json} "
                  r"(\texttt{bench/v3/joint\_eval.py}); data in \texttt{fig\_r10c\_joint.csv} and \texttt{tab\_memory\_paired.csv}. "
                  r"\textbf{Revise:} add the joint task to Section~\ref{sec:memory}. \textbf{Message:} with DCM the system recalls the "
                  r"previous interest in 98.3\% of conversations against 88.3\% with flat memory, at about 6\% more input tokens; "
                  r"without memory almost no recommendation is relevant."),
    "tab_strata": (r"\textbf{Type:} new table (appendix). \textbf{Sources:} as Fig.~\ref{fig:strata-subgraph}. \textbf{Revise:} "
                   r"Section~\ref{subsec:discussion-retrieval}: on WebQSP dense retrieval answers more questions as subgraphs grow "
                   r"(67.8, 75.7, 80.7\% answered) while HDQA-strict stays near 80\%, so the gap closes; the hub fan-out explanation "
                   r"is not supported. On CWQ both answer fewer questions and the gap widens."),
}


def main(path: str) -> None:
    text = open(path, encoding="utf-8").read()
    if "\\newif\\ifrvtabs" in text:
        raise SystemExit("already consolidated")
    if "\\newif\\ifrvfigs" not in text:
        raise SystemExit("run insert_figures.py first")

    # hard-coded table numbers become references, so they follow the new numbering (C.19 is hidden: left as it is)
    num = {"1": "tab:rqs", "2": "tab:stages", "3": "tab:datasets", "4": "tab:systems", "5": "tab:metrics", "6": "tab:main",
           "7": "tab:ablation", "8": "tab:source-declaration", "9": "tab:knowledge", "10": "tab:coverage",
           "11": "tab:provenance-detail", "12": "tab:efficiency", "13": "tab:longmemeval-memory", "14": "tab:locomo-memory",
           "15": "tab:fact-consolidation", "A.16": "tab:metric-sensitivity", "B.17": "tab:lasm", "C.18": "tab:hyperparameters",
           "E.20": "tab:cascade"}
    for k in num.values():
        once(text, "\\label{" + k + "}")
    text, n_num = re.subn(r"Table~(A\.16|B\.17|C\.18|E\.20|1[0-5]|[1-9])(?![0-9])", lambda m: "Table~\\ref{" + num[m.group(1)] + "}", text)

    k = once(text, "\\newif\\ifrvfigs \\rvfigstrue\n") + len("\\newif\\ifrvfigs \\rvfigstrue\n")
    text = text[:k] + PREAMBLE + text[k:]

    for old, new in SWAPS:
        text = replace(text, old, "\\rvswap{" + old + "}{" + new + "}")

    for label, body in HIDDEN.items():
        s, e = env_span(text, label, "figure")
        text = text[:s] + "\\ifrvfigs\\else\n" + text[s:e] + "\n\\fi\n" + note(
            r"\textbf{Type:} figure hidden in the revised figure set (" + RESTORE + r"). \textbf{Replaced by:} " + body, "rvfigs") + text[e:]

    s, e = env_span(text, "tab:retrieval-sweep", "table")
    text = text[:s] + "\\ifrvfigs\\else\n" + text[s:e] + "\n\\fi\n" + note(NOTES["c19"], "rvfigs") + text[e:]

    s, e = env_span(text, "fig:outcomes", "figure")
    blk = replace(text[s:e], "\\caption{" + FIG7_OLD + "}", "\\caption{\\rvswap{" + FIG7_OLD + "}{" + FIG7_NEW + "}}")
    text = text[:s] + blk + "\n" + note(NOTES["fig7"], "rvfigs") + text[e:]

    for label, edits in CAPTION_EDITS.items():
        cap = OLD[label]["caption"]
        new = cap
        for a, b in edits:
            new = replace(new, a, b)
        text = replace(text, "\\caption{" + cap + "}", "\\caption{" + new + "}")
    for label, edits in NOTE_EDITS.items():
        old_note = OLD[label]["note"]
        new = old_note
        for a, b in edits:
            new = replace(new, a, b)
        text = replace(text, "\\rvfignote{" + old_note + "}", "\\rvfignote{" + new + "}")

    # revision figures that were not kept give way to tables
    s, e = revision_block(text, "fig:kgqagen-stress")
    text = text[:s] + table_block("tab_kgqagen_stress", NOTES["tab_stress"]).lstrip("\n") + text[e:]
    s, e = revision_block(text, "fig:memory-real-joint")
    text = (text[:s] + table_block("tab_memory_real", NOTES["tab_mem"]).lstrip("\n")
            + table_block("tab_joint_task", NOTES["tab_joint"]).lstrip("\n") + text[e:])

    # new tables next to their discussion
    s, e = env_span(text, "tab:knowledge", "table")
    text = text[:e] + "\n" + table_block("tab_lost_stages", NOTES["tab_lost"]) + text[e:]
    s, e = revision_block(text, "fig:failure-stages")
    text = text[:e] + table_block("tab_knowledge_stages", NOTES["tab_flows"]) + text[e:]
    s, e = env_span(text, "tab:provenance-detail", "table")
    text = text[:e] + "\n" + table_block("tab_provenance_audit", NOTES["tab_prov"]) + text[e:]

    # Fig. D.18: the paired-difference chart in the revised set, the submitted figure otherwise; the strata table after it
    s, e = env_span(text, "fig:strata-subgraph", "figure")
    text = (text[:s] + "\\ifrvfigs\n" + figure("fig_subgraph_strata", STRATA_CAPTION, "fig:strata-subgraph") + "\\else\n"
            + text[s:e] + "\n\\fi\n" + note(NOTES["strata_fig"], "rvfigs") + table_block("tab_strata_levels", NOTES["tab_strata"]) + text[e:])

    # metric-convention chart at the end of Section 8.4
    k = once(text, "\\subsection{Limitations}\\label{subsec:limitations}")
    text = (text[:k] + "\\ifrvfigs\n" + figure("fig_metric_conventions", METRIC_CAPTION, "fig:metric-conventions") + "\\fi\n"
            + note(NOTES["metric_fig"], "rvfigs") + "\n" + text[k:])

    open(path, "w", encoding="utf-8").write(text)
    print(f"consolidated: {len(HIDDEN)} figures and Table C.19 hidden, {len(SWAPS)} references switched, 7 tables added, "
          f"{n_num} hard-coded table numbers turned into references")


if __name__ == "__main__":
    main(sys.argv[1])
