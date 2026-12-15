"""
Insert the revision figures into the manuscript, each with a caption and a temporary editorial note
([REVISION NOTE -- REMOVE BEFORE SUBMISSION]). Existing text, tables and structure are left unchanged.

    python3 -I bench/figures_r1/insert_figures.py <manuscript.tex>      # edits the file in place; refuses to run twice

\\rvfigstrue / \\rvfigsfalse (preamble) shows or hides the new figures; the notes follow \\rvannottrue / \\rvannotfalse.
"""
from __future__ import annotations

import re
import sys

PREAMBLE = r"""
%% ----- revision figures and their temporary notes -----
\newif\ifrvfigs \rvfigstrue
\definecolor{rvNOTE}{RGB}{110,40,150}
\ifrvannot
  \newcommand{\rvfignote}[1]{\par\smallskip\noindent\fcolorbox{rvNOTE}{yellow!30}{\parbox{\dimexpr\linewidth-2\fboxsep-2\fboxrule\relax}{\raggedright\scriptsize\sffamily
    \textbf{[REVISION NOTE --- REMOVE BEFORE SUBMISSION]}\par #1}}\par\smallskip}
\else
  \newcommand{\rvfignote}[1]{}
\fi
"""

FIGS = [
    dict(file="fig_external_comparators", label="fig:external-comparators", where=("after_table", "tab:main"),
         caption=r"Comparison with external KG-RAG systems. (A) Accuracy on identical WebQSP and CWQ test questions ($n = 400$ per dataset), "
                 r"scoring the per-question predictions released for RoG and SubgraphRAG with the same answer parser as HDQA; HDQA-cascade "
                 r"is 7.8--14.2 points below every comparator (Holm-corrected exact McNemar, $p \le 0.002$). (B) HDQA retrieval and "
                 r"SubgraphRAG's trained retriever feeding the same Qwen3.8-27B reader and prompts at HDQA's token budget ($n = 100$ per "
                 r"dataset); diamonds mark the share of questions whose answer is in the reader's context (Holm $p < 0.0001$ and "
                 r"$p = 0.001$). (C) The released RoG checkpoint on graphs outside its training data ($n = 100$ per dataset); RoG's planned "
                 r"relation paths exist in neither graph, and numbers above bars are HDQA's margin in points (Holm $p < 10^{-7}$). "
                 r"(D) Think-on-Graph with the same backbone ($n = 100$ per dataset); numbers above bars are HDQA minus Think-on-Graph in "
                 r"points (Holm $p = 0.57, 0.57, 0.0013, 0.54$); the shaded group is significant. Parsed-answer containment except "
                 r"KGQAGen (strict set EM).",
         note=r"\textbf{Type:} new figure. \textbf{Sources:} \texttt{results/v3/v3\_external\_comparators.json}, "
              r"\texttt{v3\_comparators\_summary.json} and \texttt{cmp\_*.json}; data in \texttt{results/figures\_r1/fig\_r1*.csv}. "
              r"\textbf{Revise:} the subsection title (``SOTA Comparison''), the paragraph after Table~\ref{tab:main} that places "
              r"HDQA-complementary ``alongside'' trained systems, and RQ1 in Table~\ref{tab:rqs}; keep Table~\ref{tab:main} but state that its "
              r"published rows use other splits (or move them to an appendix). \textbf{Message:} trained retrievers are more accurate on "
              r"their own benchmarks because they retrieve the answer more often; they do not transfer (+39 and +75 points over RoG); against "
              r"the training-free method on the same backbone HDQA is level on three sets and 20 points ahead on MetaQA 3-hop."),
    dict(file="fig_efficiency", label="fig:efficiency-tog", where=("after_table", "tab:efficiency"),
         caption=r"Cost of HDQA and Think-on-Graph with the same Qwen3.8-27B backbone ($n = 100$ per dataset), computed from the stored "
                 r"outputs of Fig.~\ref{fig:external-comparators}D. (A) Mean LLM calls per question; the maximum over questions is 3--5 for "
                 r"HDQA and 17--24 for Think-on-Graph. (B) HDQA's cost per correct answer divided by Think-on-Graph's, for LLM calls, total "
                 r"tokens and generated tokens, with 95\% paired-bootstrap intervals; the dashed line marks equal cost. (C) Questions answered "
                 r"incorrectly; HDQA gives fewer wrong answers on CWQ and MetaQA 3-hop (Holm-corrected exact McNemar, $p < 0.0001$ and "
                 r"$p = 0.0002$). HDQA's decomposition call is counted at an upper bound where it was not metered.",
         note=r"\textbf{Type:} new figure. \textbf{Sources:} \texttt{results/v3/v3\_efficiency\_profile.json} "
              r"(\texttt{bench/analyze\_efficiency.py}); data in \texttt{fig\_r2*.csv}. \textbf{Revise:} remove or qualify the p95 latency "
              r"column of Table~\ref{tab:efficiency} (most latencies are cache replays) and add the protocol to Section~\ref{subsec:implementation}; "
              r"keep the token columns. This analysis was not pre-registered: say so in the text. \textbf{Message:} per correct answer HDQA "
              r"needs 0.21--0.35 times the LLM calls and 0.07--0.29 times the generated tokens of Think-on-Graph on every dataset; total "
              r"tokens are lower except on MetaQA 3-hop, where they are 20\% higher."),
    dict(file="fig_policy_backbones", label="fig:policy-backbones", where=("before_heading", "subsec:selective"),
         caption=r"Effect of the source policy across backbones on WebQSP (A) and CWQ (B): no-retrieval baseline, HDQA-strict, the "
                 r"strict-first cascade and HDQA-complementary for gpt-5.4-nano ($n = 1{,}000$), gpt-6-luna ($n = 150$), Qwen3.8-27B "
                 r"($n = 200$) and Qwen3.8-27B on 200 further questions not used in any other analysis. Arrows and numbers give "
                 r"complementary minus strict in points. The red tick marks Qwen's CWQ complementary accuracy when replies without an "
                 r"\texttt{ANSWER:} field are scored as wrong. Parsed-answer containment.",
         note=r"\textbf{Type:} new figure. \textbf{Sources:} Table~\ref{tab:main} and Table~\ref{tab:cascade} (gpt-5.4-nano), "
              r"\texttt{results/gpt6\_luna\_replication.json}, \texttt{results/v2/qwen\_exp1\_5\_cross\_backbone\_cot.json}, "
              r"\texttt{results/v3/v3\_exp9\_policy.json}; data in \texttt{fig\_r3\_backbones.csv}. \textbf{Revise:} the single-backbone "
              r"statements in Sections~\ref{subsec:implementation} and \ref{subsec:limitations}, the abstract and the conclusion; make "
              r"``strict grounding scores below the no-retrieval baseline'' conditional on the backbone. \textbf{Message:} complementary "
              r"beats strict on every backbone (+8.0 to +42.7 points); strict falls below the no-retrieval baseline for the two OpenAI "
              r"models but not for Qwen3.8-27B."),
    dict(file="fig_failure_stages", label="fig:failure-stages", where=("after_table", "tab:knowledge"),
         caption=r"First point of failure per question under the strict and complementary policies (Qwen3.8-27B, $n = 200$ per dataset). "
                 r"A question counts as \emph{not retrieved} when no retrieved triple contains a gold answer string, \emph{pruned out} "
                 r"when a retrieved answer is not kept in the context, and \emph{in context, not given} when the answer string is in the "
                 r"context but the reply is wrong or abstains. String presence does not imply that the context entails the answer.",
         note=r"\textbf{Type:} new figure. \textbf{Sources:} per-question logs in \texttt{results/v2/qwen\_exp1\_5\_cross\_backbone\_cot.json}; "
              r"data in \texttt{fig\_r4\_stages.csv}. \textbf{Revise:} Section~\ref{subsec:knowledge-interaction}, which attributes losses "
              r"to suppression alone; keep Table~\ref{tab:knowledge}. Add the stage counts for the gpt-5.4-nano lost cases from "
              r"\texttt{results/revision\_diagnostics.json} if the Table~\ref{tab:knowledge} sample is kept. \textbf{Message:} pruning is "
              r"the first failure for only 2.5\% of questions; missing retrieval (19.0\% WebQSP, 35.0\% CWQ) and answers withheld with the "
              r"answer in context (6.5\%, 28.5\%) dominate, and the complementary policy recovers part of the latter."),
    dict(file="fig_counterfactual_grounding", label="fig:counterfactual", where=("after_table", "tab:provenance-detail"),
         caption=r"Dependence of answers on the retrieved evidence, 130 held-out CWQ questions whose pruned context contains the answer "
                 r"(Qwen3.8-27B). (A) Accuracy with the original context, after removing as many unrelated triples, after removing every "
                 r"triple that mentions the answer, and after replacing the answer in those triples with another entity. (B) Outcomes after "
                 r"removal and after editing. Removing the answer-bearing triples lowers strict accuracy from 50.8\% to 4.6\% (61 : 1, "
                 r"Holm $p < 10^{-15}$); the strict reader then abstains (60\% versus 16\%), and with an edited graph it never returns "
                 r"the original answer (0\%, complementary 5.4\%).",
         note=r"\textbf{Type:} new figure. \textbf{Sources:} \texttt{results/v3/v3\_counterfactual.json}; data in "
              r"\texttt{fig\_r5\_counterfactual.csv}. \textbf{Revise:} Section~\ref{subsec:provenance-results} and the provenance limitation "
              r"in Section~\ref{subsec:limitations}: present this as controlled evidence that strict answers depend on the retrieved triples, "
              r"alongside the LLM-audited source-label sample; do not claim the strict reader follows edits more than the complementary "
              r"one. \textbf{Message:} strict answers disappear when their evidence is removed, so they are not produced from parametric "
              r"memory."),
    dict(file="fig_kgqagen_stress", label="fig:kgqagen-stress", where=("before_heading", "subsec:knowledge-interaction"),
         caption=r"KGQAGen accuracy with complete proofs (hard or random distractors) and with 75\% or 50\% of proof edges kept, using "
                 r"anchors derived from the question (Qwen3.8-27B, $n = 200$ per regime, 95\% Wilson intervals). The dashed line is the "
                 r"no-retrieval baseline. HDQA-strict exceeds dense retrieval only when the proof is complete (8 : 1, $p = 0.039$; 7 : 1, "
                 r"$p = 0.07$) and does not when edges are missing ($-1.5$ and $-3.0$ points, n.s.).",
         note=r"\textbf{Type:} new figure. \textbf{Sources:} \texttt{results/v2/qwen\_exp4\_kgqagen\_stress\_predicted\_anchors.json}; "
              r"data in \texttt{fig\_r6\_stress.csv}. \textbf{Revise:} the KGQAGen paragraph of Section~\ref{subsec:ablation}, the 15.4-point "
              r"claim in the abstract and Section~\ref{subsec:limitations}: confine the advantage to complete evidence; state that hard "
              r"distractors are other questions' triples, not contradictions about the same entity. \textbf{Message:} the retrieval "
              r"advantage holds with complete evidence and disappears when proof edges are missing."),
    dict(file="fig_decomposition_controls", label="fig:decomposition-controls", where=("after_table", "tab:ablation"),
         caption=r"Controls for decomposition and retrieval (Qwen3.8-27B). (A) CWQ accuracy (bars) and share of questions with the answer in "
                 r"context (diamonds) for HDQA-strict, relation-guided retrieval without decomposition, and dense retrieval at matched "
                 r"context budgets ($n = 200$); decomposition has no detectable effect (Holm $p = 1.0$ at every budget). (B) MetaQA 2-hop "
                 r"and 3-hop with hop depth predicted from the decomposition and equal budgets ($n = 100$ each); on 3-hop, HDQA-strict "
                 r"exceeds dense retrieval by 20 points (26 : 6, $p = 0.0005$). (C) HDQA-strict against chain-of-thought prompting with "
                 r"dense or relation-guided retrieval ($n = 200$ per dataset; versus CoT with relation-guided retrieval $p = 0.031$ and "
                 r"$0.035$, Holm 0.062 and 0.070).",
         note=r"\textbf{Type:} new figure. \textbf{Sources:} \texttt{results/v2/qwen\_exp7\_decomp\_matched.json}, "
              r"\texttt{qwen\_exp6b\_metaqa\_predhops.json}, \texttt{qwen\_exp1\_5\_cross\_backbone\_cot.json}; data in "
              r"\texttt{fig\_r8*.csv}. \textbf{Revise:} the decomposition effect of 5.7 and 4.0 points in Section~\ref{subsec:ablation}, "
              r"the abstract, the highlights and the conclusion (in Table~\ref{tab:ablation} the arm without decomposition also receives a "
              r"smaller budget); keep Table~\ref{tab:ablation}. \textbf{Message:} the gain comes from relation-guided retrieval (more "
              r"answers in context, +20 points on MetaQA 3-hop), not from decomposition; HDQA-strict is comparable to or better than "
              r"chain-of-thought baselines."),
    dict(file="fig_retrieval_bounds", label="fig:retrieval-bounds", where=("after_table", "tab:retrieval-sweep"),
         caption=r"Retrieval bounds. (A, B) Share of questions whose answer appears among the retrieved triples as the per-node relation "
                 r"cap ($n = 1{,}000$ per dataset) and the hop limit ($n = 150$ per dataset) vary, with the other bound at its default; "
                 r"dotted lines mark the defaults (12 relations, 2 hops). The traversal triple cap has no effect between 500 and 2{,}000 "
                 r"triples. (C, D) Four settings end to end ($n = 60$ per dataset, Qwen3.8-27B): answer retrieved, answer kept in the "
                 r"pruned context, and accuracy under both policies; no accuracy difference is significant ($p \ge 0.125$).",
         note=r"\textbf{Type:} replaces Table~\ref{tab:retrieval-sweep} (keep the table until the text is updated, then delete it). "
              r"\textbf{Sources:} \texttt{results/sweep\_retrieval\_\{webqsp,cwq\}.json} ($n = 1{,}000$), \texttt{results/modal\_sweep\_*.json} "
              r"($n = 150$; the values in Table~\ref{tab:retrieval-sweep}), \texttt{results/qwen\_exp2\_retrieval\_bounds.json}; data in "
              r"\texttt{fig\_r7*.csv}. \textbf{Revise:} the relation-cap numbers in Section~\ref{subsec:retrieval} and this appendix come from "
              r"the 150-question sweep (0.753 and 0.620 at 12 relations); the 1{,}000-question sweep gives 79.1 and 59.9\%. Use one sample and "
              r"name it. \textbf{Message:} deeper or wider retrieval raises recall, but the answer-in-context rate stays fixed "
              r"(76.7\% on WebQSP in all four settings): the evidence budget, not traversal, is the binding constraint."),
    dict(file="fig_memory_write_path", label="fig:memory-write-path", where=("after_table", "tab:fact-consolidation"),
         caption=r"Write-path evaluation of DCM. (A) Precision, recall and false-forgetting rate (true facts wrongly superseded) of "
                 r"supersession detectors on a blind benchmark and on an independently authored conflict set. (B) Overall SubEM on the "
                 r"blind consolidation benchmark (720 writes) when one component is removed or changed, at top-3 and top-12 retrieval; "
                 r"dashed lines mark the full system. Removing supersession costs 9.6 points at top-3 (34 : 11, $p = 0.001$); the other "
                 r"changes have no detectable effect. (C) MemoryAgentBench FactConsolidation with Qwen3.8-27B and the benchmark's reader "
                 r"prompt ($n = 100$ per cell); single-hop at 32k facts: 95 versus 87 (Holm $p = 0.043$). (D) Current-state updates, "
                 r"history recovery and retention when superseded entries remain retrievable, against a reranked flat store, without any "
                 r"history flag at query time.",
         note=r"\textbf{Type:} new figure. \textbf{Sources:} \texttt{results/v2/qwen\_dcm\_blind\_learned\_k3.json}, "
              r"\texttt{qwen\_dcm\_luna\_conflict.json}, \texttt{learned\_conflict\_router.json}, \texttt{results/v3/v3\_dcm\_ablation.json}, "
              r"\texttt{results/v2/qwen\_dcm\_factconsolidation\_v3.json}, \texttt{qwen\_dcm\_blind\_overlay\_k\{3,12\}.json}; data in "
              r"\texttt{fig\_r9*.csv}. \textbf{Revise:} keep Table~\ref{tab:fact-consolidation} until its 32K store sizes are reconciled; "
              r"Section~\ref{subsec:memory-forgetting} must report detection quality, not only store size, and describe cylinders, layers "
              r"and link restriction as design choices. \textbf{Message:} supersession is the component that matters; a learned detector "
              r"finds 89\% of conflicts but wrongly supersedes 25.9\% of non-conflicts on the blind benchmark; DCM gains are on "
              r"conflict-heavy streams; history is recovered 85--92.5\% of the time without a flag."),
    dict(file="fig_memory_real_joint", label="fig:memory-real-joint", where=("before_heading", "subsec:memory-limitations"),
         caption=r"(A) Judged accuracy on LoCoMo (307 answerable questions) and a 144-question LongMemEval-S subset with the Qwen3.8-27B "
                 r"reader and judge: flat memory, DCM, flat memory with cross-encoder reranking, and DCM with a reranked read path that "
                 r"keeps superseded entries retrievable; DCM with that read path is level with the reranked flat store (LoCoMo $+0.7$ "
                 r"points, 95\% CI $[-1.5, +2.8]$; LongMemEval-S 4 : 6, $p = 0.75$). (B) Agreement (Cohen's $\kappa$) between the "
                 r"reader-model judge and an independent judge (gpt-6-luna). (C) Share of 120 conversations over an OpenAlex graph in "
                 r"which the user's previous preference is recovered, with no history flag; DCM versus flat memory 12 : 0, $p = 0.0005$.",
         note=r"\textbf{Type:} new figure. \textbf{Sources:} \texttt{results/v2/qwen\_dcm\_locomo.json}, \texttt{qwen\_dcm\_longmemeval.json}, "
              r"\texttt{results/v3/v3\_rawrag\_lite.json}, \texttt{v3\_dcm\_overlay\_real.json}, \texttt{results/v2/dcm\_independent\_judge\_v2.json}, "
              r"\texttt{results/v3/v3\_joint\_eval.json}; data in \texttt{fig\_r10*.csv}. \textbf{Revise:} the ranking statements in "
              r"Section~\ref{subsec:memory-results} (they conflict with Section~\ref{subsec:limitations}); state that the gpt-5.4-nano "
              r"figures in Tables~\ref{tab:longmemeval-memory} and \ref{tab:locomo-memory} are self-judged; add the joint task to "
              r"Section~\ref{sec:memory}. \textbf{Message:} on real conversations DCM matches a reranked flat store but does not beat it; "
              r"the judge agrees with an independent judge ($\kappa$ 0.90--0.96); in the joint task DCM recovers the previous preference "
              r"in 98.3\% of conversations versus 88.3\% for flat memory."),
    dict(file="fig_entity_linking", label="fig:entity-linking", where=("before_section", "app:cascades"),
         caption=r"Sensitivity to topic-entity anchors: benchmark topic entities, 20\% or 40\% of anchors removed at random, and anchors "
                 r"from a linker that sees only the question and finds a gold anchor for 85\% of questions (Qwen3.8-27B, $n = 100$ per "
                 r"dataset, 95\% Wilson intervals). No difference is significant after Holm correction over the 12 comparisons.",
         note=r"\textbf{Type:} new figure (appendix). \textbf{Sources:} \texttt{results/v2/qwen\_exp3\_entity\_linking.json}; data in "
              r"\texttt{fig\_r11\_linking.csv}. \textbf{Revise:} Section~\ref{subsec:limitations} (``would lose accuracy doing so'') and "
              r"Section~\ref{subsec:related-planning} (``We do not measure entity linking''); report that 0 items were excluded by the "
              r"filters of Section~\ref{subsec:datasets}. The linker resolves against the supplied subgraph, so open-domain linking "
              r"remains untested. \textbf{Message:} replacing benchmark anchors with question-derived ones changes accuracy by at most "
              r"5 points, within noise at this sample size."),
]


def find_pos(text: str, where):
    kind, label = where
    i = text.index("\\label{" + label + "}")
    if kind == "after_table":
        e = text.index("\\end{table}", i)
        return text.index("\n", e) + 1
    if kind in ("before_heading", "before_section"):
        return text.rfind("\n", 0, i) + 1
    raise ValueError(kind)


def block(f) -> str:
    return ("\n\\ifrvfigs\n\\begin{figure}[!htbp]\n\\centering\n"
            f"\\includegraphics[width=\\textwidth]{{figures/{f['file']}.pdf}}\n"
            f"\\caption{{{f['caption']}}}\n\\label{{{f['label']}}}\n\\end{{figure}}\n\\fi\n"
            f"\\rvfignote{{{f['note']}}}\n\n")


def main(path):
    text = open(path, encoding="utf-8").read()
    if "\\newif\\ifrvfigs" in text:
        raise SystemExit("figures already inserted")
    edits = sorted(((find_pos(text, f["where"]), block(f)) for f in FIGS), key=lambda t: t[0], reverse=True)
    for pos, b in edits:
        text = text[:pos] + b + text[pos:]
    anchor = "%% ===================================================================== end annotations\n"
    k = text.index(anchor) + len(anchor)
    text = text[:k] + PREAMBLE + text[k:]
    open(path, "w", encoding="utf-8").write(text)
    print(f"inserted {len(FIGS)} figures")


if __name__ == "__main__":
    main(sys.argv[1])
