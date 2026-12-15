# -*- coding: utf-8 -*-
"""Annotation plan for the R1 revision of the HDQA/DCM manuscript.

Each NOTE: key, kind (MOD | INS | CONS | FLAG | GEN), ids (reviewer comment ids), hl (exact manuscript
text to highlight; "context::target" highlights target inside a unique context), at (optional exact anchor
after which the note box is placed; default = end of the paragraph or float holding the last highlight),
req (required modification, LaTeX), ev (supporting response / result / table, LaTeX).
Evidence shorthand: [A] R1_RESPONSE_VALIDATION_AUDIT.md, [P] CONCESSIONS_PLAYBOOK.md, [X] EXTERNAL_COMPARATORS.md,
[M] EVALUATION_MATRIX.md, [V3] V3_PREREGISTRATION.md (all in docs/revision/ of the code repository).
"""

NOTES = []


def N(key, kind, ids, hl=(), req="", ev="", at=None):
    NOTES.append(dict(key=key, kind=kind, ids=list(ids), hl=list(hl), req=req, ev=ev, at=at))


# =============================================================== FRONT MATTER
N("abs-name", "CONS", ["R4-S1", "R4-M2"],
  ["retrieves triples via typed, entity-anchored graph traversal"],
  "Rename ``typed'' retrieval to \\emph{relation-guided entity-anchored retrieval} everywhere (title, abstract, highlights, keywords, \\S4.4 title, Tables 1--2, \\S8.1 title, conclusion); the mechanism is semantic relation ranking (Eq.~2), not typing.",
  "[A] \\S8.2 R4-Maj2/Spec1; code docstring already uses ``relation-guided entity-anchored''.")
N("abs-strict", "MOD", ["R2-1", "R2-5"],
  ["Strict grounding scores 69.3 and 29.1 on WebQSP and ComplexWebQuestions, below the no-retrieval baseline of 71.4 and 45.5, because it suppresses knowledge the model already had"],
  "Make backbone- and convention-conditional: strict $<$ no-retrieval holds for gpt-5.4-nano and gpt-6-luna CWQ, is n.s.\\ on Qwen3.8-27B (73 vs 68, p=.49; 39 vs 35, p=.62) and reverses under exact-match scoring. Attribute losses to all stages (R2-5), not only suppression.",
  "[A] \\S8.1 R2-1 (strict vs IO 35:29, p=.53; 35:35, p=1.0; exact match 70.5 vs 51.0, p=1e-5); \\S8.1 R2-5.")
N("abs-comp", "MOD", ["R2-1", "R5-11"],
  ["a complementary policy recovers this, reaching 85.5 and 58.9, the best results we measure on these datasets"],
  "Add that strict$\\rightarrow$complementary replicates on three backbones; avoid any reading as competitive with trained KG-RAG systems.",
  "[A] \\S6.1: +10 to +43 pp on gpt-5.4-nano, gpt-6-luna, Qwen3.8-27B (p$\\le$.0022; held-out Exp 9 p$\\le$.021). [X] amendment 16: RoG / SubgraphRAG 8--14 pp above HDQA on identical questions.")
N("abs-decomp", "FLAG", ["R5-4", "R4-M2"],
  ["Typed retrieval and decomposition together beat flat dense retrieval at a matched budget by 13.1 and 5.7 points"],
  "Joint effect is reported correctly, but the decomposition share is budget-confounded (B(k) grows with plan size, see N\\ref{rv:m-decomp-budget}). Attribute the gain to relation-guided retrieval; state decomposition has no measurable accuracy effect at matched budget.",
  "Exp 7 (matched budget, n=200): +0.5/0.0/+1.5 pp, Holm p=1.0, MDE 5.7--6.9 pp; MetaQA Exp 6b decomposition vs none 2:2 [A] \\S8.1 R2-10, \\S8.2 R5-4.")
N("abs-kgqagen", "MOD", ["R2-4"],
  ["and by 15.4 points on a constructed retrieval-difficulty regime of KGQAGen-10k"],
  "Confine to the complete-proof condition: the advantage disappears when 25\\% or 50\\% of proof edges are removed.",
  "Exp 4 (n=200, predicted anchors, set-EM): complete 87.0 vs 84.0 (7:1, p=.07) / hard 87.5 vs 84.0 (8:1, p=.039); proof75 76.5 vs 78.0; proof50 62.5 vs 65.5 [A] \\S8.1 R2-4; [P] \\S6.")
N("abs-judge", "MOD", ["R2-8"],
  ["reaches a judged accuracy of 69.2 on LongMemEval-S and 49.4 on LoCoMo"],
  "Label both figures as self-judged (gpt-5.4-nano reader and judge); lead with token-F1; add independent-judge agreement.",
  "Independent judge (gpt-6-luna) on Qwen outputs: $\\kappa$=0.93/0.91 LoCoMo, 0.90/0.96 LongMemEval; the nano headline figures were not re-judged [A] \\S8.1 R2-8; [P] \\S10.")
N("abs-compact", "MOD", ["R2-9", "R4-S2", "R4-M3"],
  ["and compacts stored facts by 35--41\\% through selective forgetting that keeps history inspectable rather than deleting it"],
  "Re-state as an upper bound on a redundancy-rich synthetic stream; report real-conversation compaction and conflict-detection quality; qualify history recovery.",
  "Real data: LoCoMo $-$0.7\\% KB / $-$2.7\\% active entries, LongMemEval $-$8.7\\% active; FactConsolidation (C2) 95.0 vs 87.0 single-hop at 32k (Holm p=.043); history recovery without oracle 92.5/85.0\\% (H11) [A] \\S8.1 R2-9; [P] \\S2, \\S4.")
N("abs-backbone", "CONS", ["R2-1"],
  ["and where the benchmarks, the single backbone, and the memory judge limit what the results support"],
  "Update: KGQA policy results now replicated on three backbones; DCM partially re-evaluated with Qwen3.8-27B reader and an independent judge.",
  "[A] \\S8.1 R2-1, R2-8.")
N("abs-ins", "INS", ["R5-11", "R5-3", "R4-M1"],
  [],
  "Insert 1--2 sentences: external comparators on identical questions (transfer vs RoG; parity-or-better with ToG at 2--4$\\times$ fewer calls; in-distribution gap to trained retrievers conceded) and the joint HDQA+DCM result.",
  "[X] P1--P3; [M] W18--W20; H8 joint task 98.3 vs 88.3\\% history recovery (12:0, p=.0005).",
  at="We report where these gains cost precision, and where the benchmarks, the single backbone, and the memory judge limit what the results support.")

N("hl-strict", "CONS", ["R2-1"],
  ["below the no-retrieval baseline of 71.4 and 45.5, showing what retrieval-only answering costs a model that already knew the answer"],
  "Backbone-conditional wording (see N\\ref{rv:abs-strict}).", "[A] \\S8.1 R2-1.")
N("hl-best", "CONS", ["R5-11"],
  ["the highest accuracy measured in this work"],
  "Keep, but do not imply parity with trained KG-RAG systems.", "[X] amendment 16.")
N("hl-typed", "FLAG", ["R4-S1", "R5-4"],
  ["Typed, entity-anchored retrieval beats flat dense retrieval by up to 13.1 points at a matched budget"],
  "Unsupported as worded: 13.1 is the \\emph{joint} decomposition + retrieval effect; retrieval alone is 7.4 (WebQSP) / 1.7 (CWQ). Rename and correct the attribution.",
  "Table~7 and \\S6.2 of this manuscript; [A] \\S8.2 R4-Maj2.")
N("hl-compact", "MOD", ["R2-9"],
  ["Write-time canonicalization compacts stored memory facts by 35 to 41 percent while keeping edit history inspectable rather than deleting it outright"],
  "Replace with a supported memory highlight (conflict-heavy streams; supersession is the component that matters).",
  "C2 FactConsolidation; H7 (supersession 34:11, p=.001); real chat $-$0.7\\% KB [A] \\S8.1 R2-9.")
N("gen-legend", "GEN", ["ED", "R2-m8", "R2-Gram", "R5-m3", "R4-S7", "R5-m1", "R2-m4", "R4-S1"],
  [],
  "\\textbf{Legend.} Yellow = affected text; [N$k$] tags link text to note $k$. Box colours: MODIFY (orange), INSERT HERE (green), CONSISTENCY (blue), FLAG = ambiguous or unsupported (red). Set \\texttt{\\textbackslash rvannotfalse} in the preamble to compile the unmarked original. \\textbf{Global actions:} (i) Editor: point-by-point letter with an executive summary of major changes (use [A] \\S8.3) and change-highlighting in the revised file. (ii) R2-m8 / R2-Grammar / R5-m3: full copy-edit (contractions such as ``doesn't'', ``can't'', ``That's'' in \\S6.1, \\S6.6). (iii) R4-S7 / R5-m1: harmonise reference style (DOIs, pages) in \\texttt{sn-bibliography.bib}; web sources (e.g.\\ \\texttt{emergentmind2025crossencoder}, \\texttt{trimwise2026how}) need archival replacements. (iv) R2-m4: fix ``Appendix Appendix'' (N tags at each occurrence) and state the matching convention in every cross-system comparison. (v) Title: rename ``Typed Retrieval'' (R4-S1). The comment-to-location matrix is at the end of the document.",
  "Reviewer letter of 2026; [A] \\S8.3 executive summary; [P] \\S11 strings to search.",
  at="\\end{frontmatter}")

N("kw", "CONS", ["R4-S1"],
  ["Typed graph retrieval"],
  "Rename keyword consistently (relation-guided retrieval).", "[A] \\S8.2 R4-Spec1.",
  at="\\end{frontmatter}")

# =============================================================== 1 INTRODUCTION
N("i-refs", "MOD", ["R5-m1"],
  ["Recent work integrates LLMs with KGs for reasoning, but expert-domain\nchallenges such as ambiguous abbreviations and mixed-retrieval confusion remain\nunderexplored."],
  "Add references supporting this statement (e.g.\\ the KG--LLM surveys already in the bibliography).", "Reviewer request; text change only.")
N("i-slag", "MOD", ["R5-m2"],
  ["SLAG uses bidirectional LLM--KG synergy"],
  "Define the acronym SLAG at first use.", "Text change only.")
N("i-frame", "FLAG", ["R5-1", "R5-3"],
  ["Grounding is not free, though."],
  "Framing decision needed: R5-1 argues KGQA requires answers derived from curated triples, while the complementary policy answers from parametric memory. Proposed resolution: frame the strict policy as KGQA proper (answers derived from and dependent on triples, shown by intervention) and the complementary/cascade policy as KG-first open-domain QA with declared source. Authors must choose and apply the framing consistently (title, \\S1, \\S2, \\S8.3).",
  "H9 counterfactual: removing supporting triples drops strict accuracy 50.8$\\rightarrow$4.6\\% (61:1), strict never keeps the original answer under edited graphs (0/130) [A] \\S8.3 item 10.")
N("i-lang", "MOD", ["R5-m3", "R2-m8"],
  ["Keeping the full transcript and re-reading it every turn is expensive, and\npast a certain length it is worse than that:"],
  "Rephrase (example cited by R5 for language polish).", "Text change only.")
N("i-joint", "MOD", ["R4-M1", "R2-m3"],
  ["Recent work\nhas started to describe both under one lifecycle of writing, consolidating,\nand retrieving external state \\citep{du2025rethinking}, and we take that\nframing seriously enough to evaluate both halves of it in one paper."],
  "State the intrinsic link (one external-state lifecycle: write, consolidate, retrieve) and what is shared in the implementation; cite the new joint experiment; avoid implying an integrated system was evaluated end to end unless H8 is reported.",
  "H8 joint task (120 conversations over an OpenAlex KG): 100\\% citation support, no false forgetting, oracle-free history recovery 98.3 vs 88.3\\% (12:0, p=.0005); full transcript equally accurate at equal tokens [A] \\S8.2 R2-m3/R4-Maj1.")
N("i-objective", "INS", ["R5-3"],
  [],
  "Insert a one-paragraph central research objective that connects the KGQA and memory contributions (e.g.\\ ``when should an LLM trust, update, or abstain from external state?'').",
  "[A] \\S8.3 (claimable list); R5-3.",
  at="a system risks answering confidently from a fact that is no longer true.")

# =============================================================== 2 CONTRIBUTIONS
N("c-contrib", "INS", ["R5-3", "R2-10", "R4-M1"],
  ["This paper addresses both gaps with one pipeline and one memory store,\nevaluated separately and on their own terms."],
  "Insert an explicit contribution list, each with its delta to prior work: (1) relation-guided anchored retrieval (coverage gain; transfer to unseen graphs); (2) strict/complementary/cascade source policies and the measured cost of strict grounding; (3) write-time supersession as an empirical study (not a new memory architecture); (4) measurement findings (metric conventions, proof-only benchmarks). Re-scope DCM wording per R2-10.",
  "[A] \\S8.3 items 1--14; H7: only supersession passes the component rule; cylinders, layers, link restriction are engineering choices.")
N("c-typed", "CONS", ["R4-S1"],
  ["retrieves by following typed relations from linked entities rather than by\nflat similarity"],
  "Rename (relation-guided).", "See N\\ref{rv:abs-name}.")
N("c-dcm", "MOD", ["R2-10"],
  ["canonicalizes what it is\ntold as it writes it, merging duplicates and retiring facts a new statement\ncontradicts"],
  "Present as integration of known techniques (write-time conflict handling, versioning) whose measured contribution is supersession; avoid architectural-innovation language.",
  "H7 ablation [V3]; [P] \\S1 (Mem0, APEX-MEM precedents).")
N("t-rqs", "INS", ["R4-S1", "R2-9", "R5-11", "R4-M1"],
  ["Does typed graph retrieval outperform flat dense retrieval under a matched evidence budget?",
   "Does write-time canonicalization with selective retirement improve persistent conversational memory over a flat store?"],
  "Rename RQ1; RQ6 answer changes (no accuracy gain on real conversations; gains on conflict-heavy streams). Add RQ7 (external comparators) and RQ8 (joint HDQA+DCM) or fold them into RQ1/RQ6.",
  "[X]; [A] \\S8.1 R2-9; H8.")

# =============================================================== 3 RELATED WORK
N("rw-kgrag", "INS", ["R5-2"],
  ["HDQA follows the second group: it uses an external graph instead of building one from the question."],
  "Expand: for RoG, Think-on-Graph, GNN-RAG, FiDeLiS, DoG state how each addresses multi-hop retrieval and its limitation (training dependence, call cost, transfer). Drop self-referential positioning.",
  "Measured limitations usable here: RoG plans match no path on unseen graphs (0\\%); ToG 5.6--11.8 calls/question [X] P1, P2.")
N("rw-eval", "MOD", ["R5-2"],
  ["Our ablations follow the same idea. Our two KGQAGen regimes apply it directly:"],
  "Move evaluation-design discussion out of Related Work (to \\S5).", "R5-2 (evaluation material in related work).")
N("rw-decomp", "INS", ["R5-2", "R5-4"],
  [],
  "Insert discussion of multi-hop decomposition approaches (e.g.\\ \\citealt{perez2020unsupervised}; Self-Ask, \\citealt{press2023compositionality}; least-to-most / plan-and-solve style prompting -- new references needed), their contributions and shortcomings.",
  "R5-2 explicit request; new references must be added to the .bib.",
  at="it learns a retrieval plan from the graph before any query runs \\citep{wang2024learningplan}.")
N("rw-3steps", "MOD", ["R5-2", "R2-2"],
  ["It helps to keep three steps separate, since a system can be strong at one and weak at another:",
   "We do not measure entity linking, since the benchmarks supply the topic entities already;"],
  "Move this methodological paragraph to \\S4 (named by R5). Update the entity-linking sentence: a question-only linker was now evaluated.",
  "Exp 3 (n=100/dataset): question-only linker within noise of topic entities (strict 69 vs 73, p=.34; 38 vs 37) [A] \\S8.1 R2-2; [P] \\S6a.")
N("rw-exp", "MOD", ["R5-2"],
  ["Our experiments compare relation-guided traversal against flat similarity search over the same evidence at a matched budget"],
  "Move to \\S5.2 (experimental design).", "R5-2.")
N("rw-results", "MOD", ["R5-2", "R2-6"],
  ["Evidence selection under a budget is where our result runs against the usual advice.",
   "recovers most of that loss without losing per-answer provenance"],
  "Remove results from Related Work (move to \\S6/\\S8). ``Without losing per-answer provenance'' is unsupported: source labels are self-reported (see N\\ref{rv:r-prov}).",
  "Provenance audit: parametric-label validity 34.8\\% (8/23), graph label fully entailed 75.7\\% (LLM-audited, n=88) [A] \\S8.1 R2-6.")
N("rw-mem", "MOD", ["R2-10", "R5-2"],
  ["Our store keeps preference and dispreference in separate structures instead of storing a negation"],
  "Position DCM relative to Mem0/APEX-MEM/H-Mem honestly; move the method description to \\S7; note that the cylinder split has no measured effect.",
  "H7: cylinder split 0:0, layers 4:7, link restriction 4:3 (no effect); supersession 34:11, p=.001.")
N("rw-store", "CONS", ["R2-9", "R4-S2"],
  ["The measurable effect is store size, which falls by roughly 35--41\\% (Table~\\ref{tab:fact-consolidation})",
   "so retrieval sees only the current state while the history stays inspectable"],
  "Qualify compaction (synthetic upper bound) and history (``retained'' is not ``recoverable''; give recovery numbers).",
  "[A] \\S8.1 R2-9; H11: 92.5/85.0\\% oracle-free history vs 100/97.5\\% for a reranked flat store.")
N("rw-nobench", "FLAG", ["R2-9"],
  ["rather than claim a result on a consolidation benchmark that does not yet exist."],
  "Contradiction: Table 15 (FC-SH/FC-MH) is MemoryAgentBench FactConsolidation, a third-party consolidation benchmark. Reconcile, and state its source and construction (R2-9 asks how questions/gold were sourced).",
  "C2 run uses MemoryAgentBench FactConsolidation with the reference prompt [A] \\S6.9 C2.")
N("rw-judge", "CONS", ["R2-8"],
  ["Our LoCoMo judge column was produced by the same model that generated the answers"],
  "Say the same for LongMemEval-S (69.2 is also nano-judged) and report the independent-judge check.",
  "[A] \\S8.1 R2-8.")
N("rw-abst", "MOD", ["R5-2", "R2-8"],
  ["Our system abstains correctly on 67.9\\% of that split"],
  "Result in Related Work; move to \\S7.2. The adversarial split is self-judged only.", "[A] \\S8.1 R2-8 (f).")

# =============================================================== 4 METHOD
N("m-anchor", "INS", ["R2-2"],
  ["A small set of topic-entity\nstrings $M$ is also given with the question."],
  "Add the predicted-anchor variant (question-only linker: surface match against node labels, bi-encoder fallback) and the zero-anchor fallback behaviour.",
  "Exp 3: gold anchor recovered for 85\\% of questions; accuracy within noise; random 20/40\\% anchor loss costs up to 6--8 pp (none Holm-significant) [P] \\S6a.")
N("m-gen", "INS", ["R4-M2", "R5-10"],
  ["Three parts of Eq.~\\eqref{eq:pipeline} are what we study."],
  "Insert a formal statement of generation under policy $\\pi\\in\\{\\text{strict},\\text{comp}\\}$ (definition of $s$, abstention rule, cascade $f_{\\text{casc}}=f_{\\text{strict}}$ if $Y\\neq\\emptyset$ else fallback).",
  "R4-Maj2 (``formulation of the generation process remains unclear'').")
N("m-r59", "MOD", ["R5-9"],
  ["which turns out to matter more than either of the first two on the\nFreebase benchmarks"],
  "Result stated inside the method; move to Results (R5-9 asks to separate method, implementation, results).", "R5-9.")
N("t-stages", "MOD", ["R4-S1", "R5-6"],
  ["Two-hop entity-anchored breadth-first traversal; incident relations are semantically ranked and capped per node.",
   "ms-marco-MiniLM-L-6-v2 reranking"],
  "Rename stage (relation-guided). State that the cross-encoder is used off the shelf (not fine-tuned).",
  "\\texttt{hyperparameter\\_audit.md}: cross-encoder used unmodified [A] \\S8.2 R5-6.")
N("m-decomp", "MOD", ["R5-4"],
  ["The first stage asks the language model to rewrite $q$ as an ordered list of\nminimal sub-questions"],
  "Answer R5-4 directly: decomposition is LLM prompting (give the prompt in an appendix); its methodological value is the plan size / hop-depth signal, not accuracy. Report the chain-of-thought comparator.",
  "Fair CoT comparator (1,024 tokens): HDQA-strict 72.0 vs 67.0 (14:4, p=.031) WebQSP, 34.0 vs 27.5 (23:10, p=.035) CWQ, Holm .062/.070; plan predicts hop depth correctly for 94\\% of MetaQA 3-hop [A] \\S8.2 R5-4.")
N("m-decomp-budget", "FLAG", ["R5-4", "R2-3"],
  ["It is also the\nsignal that sets the evidence budget in Section~\\ref{subsec:pruner}",
   "since the arm without\ndecomposition differs from the full system only in whether $Q$ is used"],
  "Unsupported: because $B(k)$ depends on $k$, the No decomposition arm ($k$=1) also gets a smaller budget, so the 5.7/4.0-point decomposition effect confounds plan and budget. Correct the statement and report the matched-budget control.",
  "Exp 7 (matched budget): +0.5/0.0/+1.5 pp, Holm p=1.0 [A] \\S8.1 R2-10.")
N("m-ret", "INS", ["R4-S1", "R4-M2", "R5-5", "R5-7"],
  ["Retrieval is a breadth-first traversal of at most two hops, started from the\nlinked topic entities $A$ and guided by relation type"],
  "Insert (a) a formal multi-hop traversal (frontier update, per-node top-$m$ relation selection by Eq.~2, stop rules) and the explicit growth bound $|C|\\le\\min(800,\\,|A|\\,m^{h})$ in place of exponential fan-out (R5-5); (b) why this differs from embedding-based traversal: relations, not triples, are ranked once per subgraph (R4-S1); (c) Wikidata handling: label + QID linearisation, relations rendered as readable labels (R5-7).",
  "Exp 2 / stage logs: pruning is the first point of failure for 2.5\\% of questions, retrieval misses for 19.0/35.0\\% [A] \\S8.1 R2-3; MetaQA Exp 6b shows depth-matched retrieval transfers to a non-Freebase KG.")
N("m-bounds", "INS", ["R2-3", "R5-9"],
  ["None of the three retrieval bounds, the hop limit, the per-node relation cap,\nand the traversal triple cap, is justified by the data.",
   "We report both bounds as unresolved limitations rather than as\nvalidated choices"],
  "Add the targeted end-to-end comparison requested (shipped (2,12) vs (2,20), (3,12), (4,12)) with accuracy, evidence size, tokens, latency; move the sweep results to Results/Appendix (R5-9).",
  "Exp 2 (n=60): accuracy differences all p$\\ge$.125; WebQSP pruned-context recall 76.7\\% in all four settings while retrieved recall rises 76.7$\\rightarrow$91.7\\% (the budget binds); planned n=200 re-run not run (compute cap) [A] \\S8.1 R2-3.")
N("m-app1", "MOD", ["R2-m4"],
  ["Appendix~\\ref{app:hyperparameters} sweeps each one"],
  "Renders as ``Appendix Appendix C''; use \\texttt{\\textbackslash ref} alone or drop the word.", "R2-m4.")
N("m-growth", "MOD", ["R5-5"],
  ["Relation ranking is what makes the traversal selective."],
  "Tie this paragraph to the formal growth bound (N\\ref{rv:m-ret}) and state plainly that the contribution is ranking relations under fixed caps.", "R5-5.")
N("m-r59b", "MOD", ["R5-9"],
  ["When the same questions are\nembedded in a pool of about four thousand triples, the two separate clearly,"],
  "Result inside the method; move to Results.", "R5-9.")
N("m-qid", "INS", ["R5-7"],
  ["with the relation in its readable form"],
  "State how Wikidata identifiers are handled (QIDs kept as suffix of labels, stripped before scoring; PIDs rendered as labels).",
  "Token calibration shows QID sub-word inflation (ratio 0.555 on KGQAGen) [A] \\S8.2 R5-7, R4-Spec4.")
N("m-budget", "MOD", ["R4-S4", "R4-M2", "R2-3"],
  ["with base budget $B_0 = 600$ estimated tokens",
   "Token length is estimated as\nword count multiplied by $1.3$."],
  "Explain the rationale of $B_0$, $\\alpha$, $B_{\\max}$ (implementation choices, not tuned) and replace the 1.3$\\times$ heuristic by the measured ratio, discussing its limitation for identifier-heavy text.",
  "tiktoken calibration: words-to-tokens ratio 0.914 / 0.930 / 0.555 (WebQSP / CWQ / KGQAGen, QID sub-words) [A] \\S8.2 R4-Spec4.")
N("m-prune-res", "MOD", ["R5-9", "R2-m5"],
  ["We report this stage as a cost control and not as an accuracy improvement."],
  "Result in method; keep one sentence and move the evidence and the new diagnosis to \\S6.2 (N\\ref{rv:r-prune}).", "R5-9; R2-m5.")
N("m-circ", "INS", ["R5-10"],
  ["If the triples\nare insufficient the model must answer that the answer is unknown"],
  "Discuss the circularity of the sufficiency judgment explicitly and add the intervention evidence that strict answers depend on the retrieved triples.",
  "H9 (130 held-out CWQ): supporting triples removed $\\rightarrow$ 50.8$\\rightarrow$4.6\\% (61:1, Holm p=8e-17), abstains 60\\% vs 16\\% complementary; edited graph: original answer kept 0/130; H6 retrieval-only sufficiency predictor (AUC 0.72) no gain [A] \\S8.2 R5-10.")
N("m-source", "MOD", ["R5-8", "R2-6"],
  ["The model is also required to state, on a separate line, whether it answered using the graph, its own knowledge, or both."],
  "Acknowledge that the source line is model-dependent self-report; report its reliability.",
  "Qwen omits \\texttt{SOURCE:} on 34\\% of complementary CWQ outputs (0\\% for OpenAI models); label validity 34.8\\% parametric / 75.7\\% graph (LLM-audited, n=88) [A] \\S8.2 R5-8.")
N("m-r59c", "FLAG", ["R5-9", "R2-6", "R5-8"],
  ["Under strict grounding, the same backbone loses knowledge it could otherwise answer correctly with no retrieval at all, 185 such cases on WebQSP and 267 on CWQ.",
   "The declaration is what keeps this from weakening\nthe provenance claim"],
  "Results inside method (move). The provenance claim is unsupported as worded: the declaration is unverified self-report.",
  "[P] \\S5; [A] \\S8.1 R2-6.")
N("m-abst", "FLAG", ["R2-5", "R5-10"],
  ["which under the strict policy happens\nwhenever the retrieved context does not contain the answer"],
  "Overstated: strict also abstains or errs when the answer is in context, and does not always abstain when it is absent.",
  "Stage logs (Qwen, n=200): in context but wrong/abstained 6.5\\% WebQSP, 28.5\\% CWQ (42 abstentions with answer in context); H9: abstains 60\\% after removal [A] \\S8.1 R2-3, R2-5.")
N("m-cascade", "FLAG", ["R2-1", "R5-1"],
  ["We treat it as secondary to the complementary policy, which reaches higher accuracy on both Freebase datasets without requiring a fallback call on abstentions."],
  "Decide which policy is ``the system'': on gpt-5.4-nano complementary $>$ cascade, but on Qwen3.8-27B complementary suffers format non-compliance and the cascade is the confirmed, provenance-preserving policy used in all external comparisons. Make \\S4.7, \\S6.1, App.~E consistent.",
  "Held-out Exp 9: cascade vs IO 75.5 vs 65.5 (p=.021), 47.5 vs 33.0 (p=.0002); MetaQA complementary 28\\% (77\\% non-compliance) [A] \\S8.3 item 1; [P] \\S7.")
N("m-app2", "MOD", ["R2-m4"],
  ["reported in Appendix~\\ref{app:cascades}"],
  "``Appendix Appendix E'' duplication.", "R2-m4.")

# =============================================================== 5 EXPERIMENTAL DESIGN
N("e-filter", "MOD", ["R2-2"],
  ["From each split we draw a random sample of 1,000 questions\nwith a fixed seed, keeping only questions that have a non-empty subgraph, a\nnon-empty gold answer, and at least one topic entity."],
  "Report the number excluded by each criterion and state the estimand.",
  "Exclusion audit: 0 of 1,628 (WebQSP), 3,531 (CWQ) and 1,079 (KGQAGen) excluded by any criterion; estimand = random 1,000-item sample (seed 13) of the full, unfiltered test split [A] \\S8.1 R2-2.")
N("e-stress", "INS", ["R2-4"],
  ["The distractors come\nonly from the dataset itself, so no external evidence is introduced and the\ngold proof is always present."],
  "Add the stress-test regimes (proof completeness 100/75/50\\%, hard vs random distractors) and state what the distractors do not test (same-entity contradictions).",
  "Exp 4 table (n=200) [A] \\S8.1 R2-4; hard distractors are other questions' triples, disconnected from anchors.")
N("t-datasets", "INS", ["R2-1", "R5-11", "R2-4"],
  ["Dataset or regime & KB & $n$::Dataset or regime"],
  "Add rows for the new evaluation sets: MetaQA 2/3-hop (n=100, fresh items), held-out WebQSP/CWQ items 200--399 (Exp 9), KGQAGen stress regimes (n=200), comparator subsets (n=100/set), blind consolidation benchmark, FactConsolidation, joint OpenAlex task.",
  "[A] \\S6.9; [X].")
N("e-systems", "INS", ["R5-11", "R5-4", "R5-6"],
  ["Two baselines frame the results."],
  "Add external comparators (ToG on the same backbone, RoG released checkpoint, SubgraphRAG released retriever with our reader, published per-question RoG/SubgraphRAG predictions) and the CoT + retrieval comparator; add rows to Table~4.",
  "[X] amendments 16, 17; [M] W18--W20.")
N("e-nodecomp", "FLAG", ["R5-4", "R2-3"],
  ["The No decomposition arm in Table~\\ref{tab:systems} holds decomposition off while keeping typed traversal on, which is the matched control for isolating the typed-retrieval component."],
  "Not budget-matched to HDQA-strict (see N\\ref{rv:m-decomp-budget}); it is matched to Dense RAG only.", "Exp 7.")
N("e-lat", "INS", ["R4-S5"],
  ["Efficiency is\nreported as average input tokens, generator calls, and latency"],
  "Describe the latency protocol (API overhead, cache replay, parallel shards) and which latencies are comparable.",
  "94.3\\% of KGQAGen-SP dense and 99.2\\% of KGQAGen-ret IO latencies are cache replays [A] \\S8.2 R4-Spec5.")
N("e-var", "MOD", ["R2-m1", "R4-M3"],
  ["We measured the\nrun-to-run variation separately by repeating configurations on smaller samples,\nand it is on the order of one percentage point at this sample size"],
  "Give the repeat-run design and separate sampling uncertainty (Wilson/McNemar) from run-to-run variability.",
  "3 repeat runs + 3 seeds, n=150 CWQ: SD 0.38--0.77 pp, per-item flip rates 8.7--14.7\\% [A] \\S8.2 R2-m1.")
N("e-mcnemar", "CONS", ["R2-m4"],
  ["We therefore\nuse the continuity-corrected McNemar test on the discordant pairs"],
  "Revision analyses use exact McNemar, Holm and paired bootstrap CIs (seed 16); state both tests and where each is used.",
  "[V3] analysis plan; \\texttt{bench/analyze\\_comparators.py}.")
N("e-backbone", "INS", ["R2-1", "R5-6"],
  ["The same backbone (gpt-5.4-nano)",
   "cross-encoder (ms-marco-MiniLM-L-6-v2)"],
  "Add the replication backbones (gpt-6-luna; Qwen3.8-27B, Q4\\_K\\_M, thinking off, llama.cpp) and state the cross-encoder is pretrained and not fine-tuned.",
  "[A] \\S8.1 R2-1 (d); \\S8.2 R5-6.")
N("e-cache", "MOD", ["R4-S5"],
  ["the cache\nalso replays recorded token counts and latency"],
  "Latency replay makes p95 latency incomparable across configurations (see Table~12 flag).",
  "[A] \\S8.2 R4-Spec5.")
N("e-api", "MOD", ["R2-m2", "R2-1"],
  ["so for those two datasets we cannot rule out a small number of failures being\ncounted as abstentions",
   "Second, all results use one backbone."],
  "Bound the failure magnitude from logs; update the backbone sentence.",
  "0 empty predictions with \\texttt{output\\_tokens == 0} across all runs; empty with tokens $>$0 treated as genuine abstention [A] \\S8.2 R2-m2; three backbones [A] \\S8.1 R2-1.")

# =============================================================== 6 RESULTS
N("r-sota", "MOD", ["R5-11"],
  ["Table~\\ref{tab:main} and Fig.~\\ref{fig:main} give the end-to-end results"],
  "Rename the subsection ``SOTA Comparison by End-to-End Accuracy'' (no SOTA claim is supported): e.g.\\ ``End-to-End Accuracy''.",
  "Amendment 16: trained systems 8--14 pp higher on identical questions (Holm p$\\le$.002).")
N("r-worse", "MOD", ["R2-1"],
  ["So retrieval, applied under a policy that forbids the model from using anything else, actually makes the system worse than not retrieving at all."],
  "Backbone- and convention-conditional (see N\\ref{rv:abs-strict}).", "[A] \\S8.1 R2-1.")
N("r-data", "FLAG", ["R2-5", "R2-m8"],
  ["Since the pipeline itself doesn't change between these settings, the difference must come from the data, not the system."],
  "Overclaim (metric, proof format and graph completeness also differ) and informal register; link the Gained discrepancy to evidence quality and pretraining coverage as R2-5 asks.", "R2-5; R2-m8.")
N("r-policy", "FLAG", ["R2-1", "R5-1"],
  ["This is why we propose the complementary policy as our system."],
  "Policy choice must be reconciled with the revision evidence (see N\\ref{rv:m-cascade}) and with the KGQA framing (N\\ref{rv:i-frame}).", "[A] \\S8.3 item 1.")
N("t-main", "INS", ["R5-11", "R2-2"],
  ["RoG (LLaMA-2-7B, fine-tuned) & 85.7$^{H}$::RoG (LLaMA-2-7B, fine-tuned)"],
  "Add the identical-question comparison (published per-question predictions scored with our scorer) and the controlled comparisons P1--P3, with a note that the published rows are non-equivalent splits.",
  "Amendment 16 (n=400/dataset): WebQSP RoG 88.8, SubgraphRAG 90.8/89.0 vs HDQA cascade 77.8; CWQ 63.5, 59.2/57.0 vs 49.2. Amendment 17 (n=100): P3 SubgraphRAG retrieval 94/59 vs 75/45; P2 vs RoG 71 vs 32 (MetaQA), 86 vs 11 (KGQAGen); P1 vs ToG 75/80, 45/39, 71/51 (Holm p=.0013), 86/81 [X].")
N("r-along", "FLAG", ["R5-11"],
  ["HDQA-complementary's\n85.5 on WebQSP sits alongside fine-tuned and GPT-4-scale systems despite a\nsmaller, training-free backbone"],
  "Unsupported once compared on identical questions: concede the in-distribution gap and attribute it to retrieval recall; claim transfer and cost instead.",
  "P3: same reader, SubgraphRAG gold-in-context 97/74 vs 79/64\\%; P2 transfer; W20: per correct answer 0.21--0.35$\\times$ ToG's calls [X]; [M] W18--W20.")
N("r-decomp", "FLAG", ["R5-4", "R4-M2"],
  ["Decomposition contributes 5.7 and 4.0 points on the same datasets, as measured by the No decomposition arm."],
  "Budget-confounded (N\\ref{rv:m-decomp-budget}); report the matched-budget result alongside.", "Exp 7: Holm p=1.0, MDE 5.7--6.9 pp.")
N("r-kgqagen", "MOD", ["R2-4"],
  ["When the same questions are placed in a pool of about four\nthousand triples, the same substitution costs 15.4 points"],
  "Confine the generalisation claim to the complete-proof condition and add the proof-completeness stress test.",
  "Exp 4 n=200 (see N\\ref{rv:abs-kgqagen}).")
N("r-prune", "INS", ["R2-m5", "R2-3"],
  ["Pruning is the exception, and it is negative."],
  "Add the requested diagnosis in \\S6.2: both mechanisms occur (gold evidence discarded, and low-score triples fill the budget), plus coverage/selective accuracy from Table~10.",
  "When pruning hurts, gold dropped on 41.2\\% (WebQSP) / 10.3\\% (CWQ); 78\\% / 81\\% of kept triples have cross-encoder score $<$0 [A] \\S8.2 R2-m5. Table~10: No pruning 83.5/88.5 vs strict 81.2/85.3 (WebQSP), 43.5/74.3 vs 40.2/72.4 (CWQ). PPAP structure-preserving pruner null (0/9 Holm-significant).")
N("t-ablation", "INS", ["R5-4", "R2-3"],
  ["Flat dense retrieval & 56.2 & $+13.1$::$+13.1$"],
  "Add matched-budget decomposition rows (Exp 7) and the CoT comparator; footnote the test (continuity-corrected vs exact McNemar).",
  "Exp 7; [A] \\S8.2 R5-4.")
N("r-lost", "INS", ["R2-5"],
  ["For each dataset it takes the questions the backbone answers correctly\nwith no retrieval and counts how many the grounded pipeline then gets wrong."],
  "Add the stage $\\times$ outcome decomposition of Lost cases: (i) gold absent from subgraph, (ii) missed by traversal, (iii) dropped by recall/pruning, (iv) in context but abstained, (v) wrong retrieved triples override correct knowledge.",
  "Lost counts verified (185/714, 267/455); override sub-stages in \\texttt{revision\\_diagnostics.json} (e.g.\\ 28/63 WebQSP overrides had gold in context). Stage (iv) is gold-string presence, not entailment [A] \\S1 R2-5.")
N("r-supp", "FLAG", ["R2-5"],
  ["Strict grounding is not failing to\nretrieve. It is suppressing knowledge the model already had",
   "forces an abstention whenever the\nretrieved subgraph is thin"],
  "Unsupported as sole cause: losses also come from retrieval misses (i--iii) and wrong-answer overrides (v). Rewrite after the stage breakdown.",
  "Stage logs (Qwen, n=200): gold not retrieved 19.0\\% WebQSP / 35.0\\% CWQ; pruned out 2.5\\%; in context but wrong/abstained 6.5/28.5\\% [A] \\S8.1 R2-3.")
N("r-mitig", "INS", ["R2-5", "R2-m7", "R2-6"],
  ["The complementary policy reduces the losses to 47 and 89 while raising the gains\nto 188 and 223, turning both datasets net positive.",
   "The declared source\nconfirms it (Table~\\ref{tab:source-declaration})."],
  "State explicitly that the complementary policy mitigates rather than eliminates suppression (net gain because Gained outweighs residual Lost); add the transition sentence from Table~9 to Table~8 (R2-m7); ``confirms'' is too strong for self-reported labels.",
  "Residual losses 47/89 with declared sources [A] \\S1 R2-5; label validity [A] \\S8.1 R2-6.")
N("t-source", "MOD", ["R2-m6", "R2-m7"],
  ["& Mixed & 37 & 3.4\\% & 54.1\\% \\\\::Mixed", "& Mixed & 41 & 3.8\\% & 53.7\\% \\\\::Mixed"],
  "Unify source-row order to Graph, Parametric, Mixed for the KGQAGen rows (swap the highlighted rows). Add an interpretive note on the Mixed category in the text.",
  "R2-m6, R2-m7.")
N("r-gained", "INS", ["R2-5"],
  ["The strict pipeline\nloses only 11 of 381 questions and gains 556, and the complementary policy\nchanges little."],
  "Discuss the cross-dataset Gained discrepancy (556 vs 164/103): low parametric coverage of a recent Wikidata benchmark (IO 35.3) and an always-present, verified proof.",
  "Table~6/9 of this manuscript; R2-5 request.")
N("t-knowledge", "INS", ["R2-5"],
  ["Dataset & Policy & Backbone-correct & Lost & Gained & Net::Lost"],
  "Add stage-breakdown columns or a companion table, and cross-reference Table~10 (coverage/selective accuracy).", "R2-5.")
N("r-xref", "INS", ["R2-5"],
  ["Strict grounding therefore does buy reliability."],
  "Insert the explicit link between Table~9 Lost/Gained and Table~10 coverage/selective accuracy (e.g.\\ CWQ strict coverage 40.2\\% mirrors 267 lost of 455).", "R2-5 (third observation).")
N("r-prov", "INS", ["R2-6", "R5-8", "R5-10"],
  ["This\nconfirms the citation mechanism works as intended, but the result is a weak one."],
  "Add the audited sample (answer--evidence support and source-label correctness incl.\\ mixed) and the H9 intervention; restrict claims to citation-index resolution and self-reported source; say the human annotation sheet exists but was not annotated.",
  "LLM audit n=88 (gpt-6-luna): graph label fully entailed 75.7\\% (CWQ 60\\%), parametric label valid 34.8\\% (8/23); H9 [A] \\S8.1 R2-6; [P] \\S5.")
N("r-ground", "CONS", ["R2-6"],
  ["Groundedness is the more informative measure, because it checks the answer rather\nthan the citation."],
  "Keep the surface-form caveat next to every groundedness number.", "R2-6.")
N("r-eff", "INS", ["R5-11", "R4-S5"],
  ["Table~\\ref{tab:efficiency} and Fig.~\\ref{fig:cost} report what this accuracy costs."],
  "Add the efficiency comparison against ToG (same backbone) and drop or qualify latency (cache replay).",
  "Post hoc (stored outputs): per correct answer 0.21--0.35$\\times$ ToG's LLM calls and 0.07--0.29$\\times$ its generated tokens on all four sets; max 3--5 calls vs 17--24; total tokens 2.6--4.1$\\times$ lower except MetaQA (+20\\%) [X] post-hoc profile; [M] W20.")
N("r-lang", "MOD", ["R2-m8"],
  ["That's a real trade-off, and we're not claiming the pruner comes for free."],
  "Informal register (contractions) in this paragraph.", "R2-m8.")
N("t-eff", "FLAG", ["R4-S5"],
  ["& Dense RAG & 481 & 1.00 & 0.5::0.5", "& IO & 82 & 1.00 & 0.3::0.3", "& IO & 82 & 1.00 & 18.5::18.5"],
  "Latency cells are not comparable: identical IO calls show 18.5\\,s (KGQAGen-SP) and 0.3\\,s (KGQAGen-ret), a cache-replay artefact. Describe the protocol or drop p95 latency.",
  "94.3\\% / 99.2\\% of these latencies are cache replays [A] \\S8.2 R4-Spec5.")

# =============================================================== 7 MEMORY
N("mem-intro", "INS", ["R4-M1", "R2-m3", "R2-m4"],
  ["It is reported separately from\nSections~\\ref{sec:results} because it is a distinct subsystem measured on\ndistinct data"],
  "State the shared implementation explicitly and add the joint HDQA+DCM experiment as a subsection (or appendix). ``Sections'' with a single reference: fix.",
  "H8 joint task [A] \\S8.2 R2-m3/R4-Maj1; [P] \\S2.")
N("mem-polarity", "MOD", ["R2-7", "R4-S3"],
  ["Polarity is assigned at write time from negation and\nrejection cues in the utterance."],
  "Specify the extraction/classification procedure (regex router: 8 attribute slots, polarity$\\rightarrow$cylinder, cue regex$\\rightarrow$layer; learned NLI alternative) and where neutral facts reside (preference cylinder by default).",
  "[A] \\S1 R2-7 (\\texttt{classify\\_utterance}); [P] \\S1.")
N("mem-cite", "FLAG", ["R4-S7", "R5-m1"],
  ["this mirrors a\nfinding from negative-preference modeling in recommendation"],
  "Claim without a citation; add the reference.", "Text check.")
N("mem-layers", "MOD", ["R2-10", "R2-7"],
  ["Each cylinder holds three layers of abstraction",
   "but only between entries on the same\nlayer, so a link always relates two statements at comparable generality"],
  "Explain how the layer is assigned; describe cylinders, layers and the intra-layer link restriction as engineering choices (no measured effect).",
  "H7: layers 4:7, link restriction 4:3, cylinder split 0:0 (no effect) [V3] H7.")
N("mem-dedup", "MOD", ["R2-7", "R4-S3", "R2-9"],
  ["A statement that is semantically the same as an existing\nentry is merged into it rather than appended",
   "A statement that contradicts an existing entry does not\nmerge."],
  "Give operational tests: duplicate (similarity threshold + number/ordinal guard), contradiction (same slot, or opposite polarity with subject-token overlap $\\ge$0.60), supersession, treatment of temporally valid history and of contextual/temporary statements. Insert one worked example of a non-preference fact written and updated.",
  "Dedup precision 18.2\\% before the guard, 100\\% after [P] \\S3; conflict rule from code [A] \\S8.2 R4-Spec3.")
N("mem-mem0", "MOD", ["R2-10"],
  ["matching\nMem0's write-time conflict resolution"],
  "Make the precedent explicit in the contribution statement (integration, not a new algorithm).", "R2-10.")
N("mem-size", "INS", ["R4-S2", "R4-M3", "R2-9"],
  ["This selective forgetting is measurable as store size",
   "from 455 raw facts to 290 canonical entries in the small\nsetting and from 2,310 to approximately 1,400 in the large one"],
  "Compression alone does not show correct identification: add conflict-detection precision/recall, correct and incorrect update rates (false forgetting), and history recovery. Clarify the unit (active retrievable entries vs all stored) and report footprint and context-token savings.",
  "Detectors: regex P/R 55.8/24.2 (blind), 0/0 (luna, FF 1.5\\%); fine-tuned NLI R 80--92.5, FF 0\\% (luna) but 25.9\\% (blind); H11 history 92.5/85.0\\% oracle-free; synthetic $-$54.6\\% KB, $-$71.7\\% active tokens [A] \\S8.1 R2-7, R2-9; [P] \\S1, \\S4.")
N("mem-alg", "FLAG", ["R2-7", "R4-S3"],
  ["$x$ is a duplicate of $e$", "$x$ conflicts with $e$"],
  "Algorithm~2 takes cylinder $c$ and layer $\\ell$ as inputs but computes polarity $p$ without using it: state how a raw utterance obtains $c$ and $\\ell$, and define the duplicate and conflict predicates.",
  "[A] \\S1 R2-7.")
N("mem-read", "FLAG", ["R4-S2", "R2-9"],
  ["with no reranking\nstage of the kind used in Section~\\ref{subsec:pruner}"],
  "If the revised history-preserving read path (superseded entries retrievable, capped, cross-encoder rerank) is adopted, this description changes. Authors must decide.",
  "H11/H12: overlay read path matches a reranked flat store on real chat (LoCoMo 37.8 vs 37.1; LongMemEval 61.8 vs 63.2) [P] \\S2, \\S4.")
N("mem-judge", "INS", ["R2-8", "R2-1"],
  ["the reader and judge are gpt-5.4-nano throughout"],
  "State for both benchmarks that the judge equals the reader; add the independent re-judgment (stratified) with agreement, emphasise token-F1/EM, and add the partial-scope Qwen reader evaluation.",
  "gpt-6-luna re-judge: $\\kappa$=0.93/0.91 (LoCoMo), 0.90/0.96 (LongMemEval); preference $\\kappa$=0.39 (n=20); DCM vs flat unchanged [A] \\S8.1 R2-8.")
N("t-lme", "FLAG", ["R2-8", "R2-7"],
  ["Single-session preference & 30 & 6.10::6.10", "\\textbf{DCM (ours)} & gpt-5.4-nano & \\textbf{69.2}::\\textbf{69.2}"],
  "69.2 is self-judged and the positioning panel mixes readers and judges: label it non-ranking. The 6.10 preference result must be discussed as the gap between intended and demonstrated mechanism.",
  "[A] \\S8.1 R2-7, R2-8.")
N("t-locomo", "CONS", ["R2-8", "R2-m4"],
  ["Temporal & 43.0 & 48.9$^{\\dagger}$::48.9$^{\\dagger}$"],
  "Mixed metric (F1 inside a $J$ panel): keep conventions separate in every cross-system comparison.", "R2-m4.")
N("mem-rank", "FLAG", ["R2-8", "R2-9"],
  ["above Mem0,\nZep/Graphiti, and full-context GPT-4o",
   "and above the reported best-retrieval\nceiling of 71.4 only on the knowledge-update subset"],
  "Ranking claim contradicts \\S8.5 (``we do not draw ranking claims''); the knowledge-update comparison with the 71.4 ceiling is unsupported (no knowledge-update value is listed for it). Add the real-conversation DCM-vs-flat results.",
  "Qwen reader: LoCoMo DCM$-$flat $-$0.3 pp (CI [$-$2.1, +1.7]); LongMemEval 52.8 vs 56.9 (p=.18); reranked flat store (H10) 37.1/63.2 [A] \\S8.1 R2-9; [P] \\S2.")
N("mem-o4", "FLAG", ["R2-m8", "R2-9"],
  ["The comparison against o4-mini is informative in both directions"],
  "Refers to Table~15, which appears later (\\S7.4): reorder. The o4-mini column comes from a different reader/source and needs a citation and a non-equivalence note.",
  "[P] \\S1 (do not compare with MemoryAgentBench paper scores).")
N("mem-lim", "FLAG", ["R2-8", "R2-m8"],
  ["Four limitations constrain what these results support.",
   "The LoCoMo judge is our own model."],
  "Only two limitations appear here; the other two sit in \\S7.4 after Table~15 -- restructure. Extend the judge limitation to LongMemEval-S.", "Structure check; R2-8.")
N("mem-fc", "INS", ["R2-9", "R4-S2", "R2-10"],
  ["the mechanism gains 16 and 12 points on single-hop fact\nconsolidation",
   "while\nthe store compacts by 36--41\\%"],
  "State the source and construction of the FC questions and gold answers (MemoryAgentBench FactConsolidation), add the ablation separating duplicate merging from supersession with accuracy and storage statistics, and add the independent C2 replication. ``36--41'' conflicts with ``35--41'' elsewhere (290/455 = 36.3\\%, 1,496/2,310 = 35.2\\%).",
  "C2 (Qwen, reference prompt): SH 95.0 vs 87.0 at 32k (9:1, Holm p=.043), 99 vs 96 at 6k; MH 35.0 vs 5.0, 18.0 vs 6.0; H7 supersession 34:11, p=.001 [A] \\S8.1 R2-9.")
N("t-fc", "FLAG", ["R4-S6", "R2-9"],
  ["FC-SH & 32K & 94 & 82 & 61 & 2,310 $\\rightarrow$ 1,370::1,370", "FC-MH & 32K & 25 & 15 & 14 & 2,310 $\\rightarrow$ 1,496::1,496"],
  "Same 32K stream gives two canonical sizes (1,370 vs 1,496; text says ``approximately 1,400''): explain or correct. Widen spacing between the o4-mini and Store columns (R4-S6). Define the store unit and cite the o4-mini column.",
  "R4-S6; R2-9 (units).")
N("mem-pref", "MOD", ["R2-7"],
  ["Neither has been tested directly."],
  "Report what was tested; keep the intended-vs-demonstrated distinction explicit.",
  "Preference split still weak on Qwen (F1 11.65) [A] \\S1 R2-7.")
N("mem-backbone", "MOD", ["R2-m8"],
  ["Backbone comparisons are not matched."],
  "Belongs to \\S7.3 (limitations); move.", "Structure.")

# =============================================================== 8 DISCUSSION
N("d-typed", "INS", ["R4-S1", "R5-11", "R2-m4"],
  ["The evidence for typed retrieval is stronger than a single positive effect"],
  "Rename; add MetaQA (non-Freebase KG) and the coverage result; fix ``Appendix Appendix D'' in this paragraph.",
  "Exp 6b: 3-hop 62.0 vs 42.0 (26:6, p=.0005); Exp 7 gold-in-context +9/+11 pp (p=.013/.003), accuracy n.s. [A] \\S8.3 items 2, 11.")
N("d-attr", "FLAG", ["R5-4"],
  ["The gap between the two is therefore attributable\nto graph structure, and not to evidence volume or to the language model."],
  "The 13.1/5.7 gap also includes decomposition (and its budget); attribute only the No-decomposition-vs-Dense difference to structure.", "Table~7.")
N("d-why", "MOD", ["R4-S1", "R4-M2", "R5-5"],
  ["We think the reason structure helps is that ranking relations is a better use of\na weak similarity signal than ranking triples."],
  "Label as hypothesis and connect to the formal comparison with embedding-based traversal (R4-S1).", "R4-S1.")
N("d-closest", "INS", ["R5-11", "R5-3"],
  ["HDQA's contribution in Table~\\ref{tab:main} is less any single mechanism than\nkeeping decomposition, retrieval, and pruning as three stages that are measured\nseparately"],
  "Replace the conceptual comparison with the measured one (ToG, RoG, SubgraphRAG) and state the contribution relative to them.",
  "ToG answered by its no-evidence fallback on 29\\% (WebQSP) / 59\\% (CWQ); P1--P3; W20 [X].")
N("d-prune", "INS", ["R2-3", "R2-m5"],
  ["so for the settings measured here the honest recommendation is to\nprune less aggressively than our default."],
  "Add the end-to-end bound comparison, stage logs and the structure-preserving pruner null.",
  "Pruning first failure 2.5\\%; PPAP 4/9 favourable, 0 Holm-significant [A] \\S8.1 R2-3; [P] \\S8.")
N("d-distr", "MOD", ["R2-m5"],
  ["and the triples added at the end are distractors"],
  "Now measured: move this explanation into \\S6.2 with the numbers.", "78\\%/81\\% of kept triples have CE score $<$0.")
N("d-largest", "CONS", ["R2-1"],
  ["which is more than every structural component combined"],
  "Backbone-conditional; Qwen effect +14/+14 pp (format-strict +8.5 on CWQ).", "[A] \\S8.1 R2-1.")
N("d-185", "CONS", ["R2-5"],
  ["It removes knowledge the model already had, on 185 of\n714 WebQSP questions and 267 of 455 CWQ questions."],
  "Align with the stage breakdown.", "N\\ref{rv:r-lost}.")
N("d-prov", "FLAG", ["R2-6", "R5-8"],
  ["With it, provenance is\npreserved at the level of the individual answer"],
  "Unsupported: provenance is self-reported (label validity 34.8\\% parametric). Narrow to ``self-reported source, LLM-audited''.", "[P] \\S5.")
N("d-frame", "CONS", ["R5-1"],
  ["A system operating over a complete and trusted graph loses little by\ngrounding strictly."],
  "Connect to the KGQA framing decision (N\\ref{rv:i-frame}).", "R5-1.")
N("d-950", "FLAG", ["R2-m4"],
  ["The same predictions score 95.0\nunder output containment and 85.8 under strict set equality on KGQAGen-SP"],
  "Inconsistent with Table~A.16 (HDQA-strict output containment 95.3).", "Appendix A table.")
N("d-lim-backbone", "CONS", ["R2-1", "R4-M3"],
  ["The evaluation uses one backbone."],
  "Update: three backbones for the policy result; DCM partially re-run with Qwen; remains one run per DCM arm (greedy).",
  "[A] \\S8.1 R2-1; \\S8.2 R4-Maj3.")
N("d-lim-var", "CONS", ["R2-m1", "R2-m2"],
  ["Repeated runs on smaller samples put\nthe run-to-run variation at about one percentage point"],
  "Insert the concrete variance and API-failure numbers.", "N\\ref{rv:e-var}, N\\ref{rv:e-api}.")
N("d-lim-filter", "FLAG", ["R2-2"],
  ["and only questions answerable from the supplied subgraph are retained",
   "would lose accuracy doing so"],
  "Inaccurate: the filters retain questions with non-empty subgraph/answer/topic entity (0 excluded), not questions answerable from the subgraph. Update the linking sentence with Exp 3.",
  "[A] \\S8.1 R2-2.")
N("d-lim-stress", "CONS", ["R2-4"],
  ["The KGQAGen retrieval regime is constructed rather than natural."],
  "Add the stress-test result and its limit (no same-entity contradictions).", "N\\ref{rv:e-stress}.")
N("d-lim-rank", "CONS", ["R2-8"],
  ["we do not draw ranking claims from them"],
  "Make \\S7.2 consistent with this statement.", "N\\ref{rv:mem-rank}.")
N("d-lim-params", "CONS", ["R2-3", "R4-S4"],
  ["Several implementation values were fixed rather than swept, including the\ncandidate cap, the base budget, and the per-node budget increment"],
  "Consistent with this, Table~C.18 must not list ``Sensitivity curve'' for these values (N\\ref{rv:t-hyper}).", "Consistency.")
N("d-lim-prov", "CONS", ["R2-6"],
  ["Neither verifies that the\nevidence entails the answer"],
  "Add the LLM-audited sample and H9.", "N\\ref{rv:r-prov}.")
N("d-lim-judge", "CONS", ["R2-8"],
  ["the LoCoMo judge is the same\nmodel that produced the answers"],
  "Extend to LongMemEval-S; add independent-judge result.", "N\\ref{rv:mem-judge}.")
N("d-lim-new", "INS", ["R5-11", "R2-9", "R4-M3", "R5-4"],
  [],
  "Insert new limitations: in-distribution gap to trained retrievers (P3), decomposition has no measurable accuracy effect, DCM has no accuracy gain on real conversations, learned detector false forgetting off-distribution (25.9\\%), DCM single run per arm, LLM (not human) audits.",
  "[A] \\S8.3 ``cannot be claimed''.",
  at="model that produced the answers (Section~\\ref{subsec:memory-limitations}).")

# =============================================================== 9 CONCLUSION
N("c9-typed", "FLAG", ["R4-S1", "R5-4"],
  ["Typed retrieval and decomposition\ntogether beat flat dense retrieval at a\nmatched evidence budget",
   "Decomposition adds\n5.7 and 4.0 points on the same two datasets."],
  "Rename; correct the decomposition claim (budget-confounded; null at matched budget).", "N\\ref{rv:m-decomp-budget}.")
N("c9-comp", "INS", ["R5-11", "R5-3"],
  ["most clearly on the KGQAGen retrieval regime, where the joint gap is 15.4\npoints."],
  "Insert the external-comparator conclusion (transfer, parity-or-better with ToG at lower cost, conceded in-distribution gap).", "[X]; [M] W18--W20.")
N("c9-src", "FLAG", ["R2-6", "R5-8", "R2-1"],
  ["Requiring the model to declare its source is what makes it safe to recover\nthis loss, since a reader can still tell which answers the graph actually\nsupports.",
   "worth 16.2 points on WebQSP and 29.8 on\nCWQ. The reason is knowledge suppression"],
  "Unsupported (self-reported source); backbone-conditional effect size.", "[P] \\S5; [A] \\S8.1 R2-1.")
N("c9-dcm", "FLAG", ["R2-9", "R2-10", "R4-M3"],
  ["write-time canonicalization beats a flat store on\nfact consolidation at every budget we measured",
   "It also compacts the store by 36 to 41\\%, which is what\nkeeps a long conversation inside a bounded context at all."],
  "Restate as conflict-heavy-stream result; compaction on real conversations is small ($-$0.7\\% KB), so the bounded-context claim is unsupported; rephrase the DCM contribution (R2-10).",
  "[P] \\S2; [A] \\S8.1 R2-9.")
N("c9-lim", "CONS", ["R2-1", "R2-8"],
  ["the main ones are a single backbone, small run-to-run variation, and a\nLoCoMo judge that also produced the answers being judged"],
  "Update with the new evidence and remaining limits.", "[A] \\S8.3.")

# =============================================================== APPENDICES
N("t-hyper", "FLAG", ["R2-3", "R4-S4"],
  ["Token budget & 600 & Sensitivity curve::Sensitivity curve",
   "Budget per plan node & 0.6 & Sensitivity curve::Sensitivity curve",
   "Candidate cap & 600 & Sensitivity curve::Sensitivity curve",
   "Maximum budget & 2,400 & Report bind rate::Report bind rate"],
  "No sensitivity curve or bind rate is reported for these values, and \\S8.5 says they were not swept. Correct the Treatment column (``implementation choice'') or add the analyses.",
  "Consistency with \\S8.5.")
N("a-sweep", "INS", ["R2-3"],
  ["Validating a higher value would\nrequire re-running every benchmark with real generator calls"],
  "Add the targeted end-to-end table (accuracy, evidence size, tokens, latency) and state its power limit.",
  "Exp 2 n=60, p$\\ge$.125; budget binds [A] \\S8.1 R2-3.")
N("a-cascade", "FLAG", ["R2-1"],
  ["It nevertheless\nremains secondary to the complementary policy"],
  "Reconcile with the policy decision (N\\ref{rv:m-cascade}).", "Exp 9.")
N("a-new", "INS", ["R2-4", "R2-5", "R2-6", "R2-7", "R2-8", "R2-9", "R5-4", "R5-11", "R4-M1"],
  [],
  "Insert new appendices: KGQAGen stress test; Lost-case stage matrix; provenance audit and H9; DCM detector table (templated/blind/luna) and H7 ablation; independent judge; joint HDQA+DCM (H8); external comparators (P1--P3) and post-hoc efficiency; decomposition prompt and CoT comparator; variance study; latency protocol.",
  "[A] \\S6.9; [X]; [M].",
  at="of questions and the two policies are within two points of each other.")
