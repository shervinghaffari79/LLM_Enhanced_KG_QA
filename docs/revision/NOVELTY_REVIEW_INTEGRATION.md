# External novelty / methodology review: what it changes in the revision

Source: `IPM_KGQA_Memory_Novelty_Review.docx` ("Benchmark, Novelty, and Methodological Review for the IP&M Revision of
LLM_Enhanced_KG_QA", a deep-research report supplied with the task; it contained no instructions, so it was read as input to the
revision plan). This file records (1) which of its claims were checked, (2) what the repository already satisfies, (3) what was
added at zero GPU cost, (4) what is queued, and (5) what cannot be done in this revision and should be stated as a limitation.
Nothing in the report is cited in the manuscript until the cited paper itself has been opened.

## 1. Citation check (web search of the arXiv listing / abstract; full texts not read)

| Report claim | Checked | Result |
|---|---|---|
| *Fidelity Before Structure* (arXiv 2601.00821): verbatim chunks beat extracted artifacts by +15.9 (LoCoMo) / +22.0 (LongMemEval-S); v5 notes "structured memory should augment verbatim text rather than replace it" | yes | exists; numbers match |
| *What Moves a LoCoMo Score?* (arXiv 2611.19199): judge swings up to 7.2 pp, prompt up to 9.3 pp | yes | exists; numbers match |
| *Is Complex Agentic Memory Always Needed? Naive RAG Is Stronger Than We Thought* (arXiv 2610.30755): raw-history RAG first in 6 of 7 settings | yes | exists; numbers match |
| KGQA audit (arXiv 2505.23495, NeurIPS 2025 D&B): WebQSP 52 % / CWQ 49.3 % factually correct, KGQAGen-10k about 96 % on 300 samples | yes | exists; numbers match |
| "Less but Sufficient" (arXiv 2611.01733) | partly | exists; the report's "91.3 % EM on 19.0 %" differs slightly from the abstract (about 90 % on 18 %): verify before citing |
| MemFit, MemEval, COUNTERMEM, GRAB-RAG, SABER, MGPrompt, U-RAG, A-MEM staleness audit (30.4 % / 47.0 %), SAPIENT / COMPASS, ELQ drops (-6.2 / -15.7 F1), RoG-Joint > 50 % leakage, decomposition prompt-ceiling statistics, every vendor-claim row | **no** | treat as unverified leads |

## 2. Recommendation-by-recommendation status

| # | Report recommendation | Status in the repository | Evidence / next action |
|---|---|---|---|
| P1 | HDQA novelty must be *complexity-gated, budget-bounded* decomposition that beats flat retrieval at matched budget | **Not shown for accuracy; shown for coverage** | Exp 7: decomposition vs no-decomposition at the same budget 34.0 vs 33.5 (Holm p = 1.0; MDE 5.7-6.9 pp); relation-guided retrieval beats dense on gold-in-context (+9 pp, p = 0.013 / 0.003). Reframe the HDQA contribution as relation-guided, entity-anchored retrieval with budgeted pruning and provenance; keep decomposition as structure. PPAP (H5) and the cascade (H6) are the only remaining selector-level novelty tests |
| P2 | DCM must show gains where raw retrieval falters (updates, stale facts, dual-time) rather than headline accuracy | **Partly shown (synthetic), not on public data** | Blind benchmark, k = 3 (about 215 reader tokens): flat 68.8 %, shipped DCM 74.2 %, learned-classifier DCM 82.5 %; stale-answer rate on current-state questions flat 20.0 %, DCM 11.2 %, learned 2.5 %. At k = 12 (about 500 tokens) flat 87.9 % vs DCM 89.2 % (regex + guard 87.1 %, learned 91.2 %) and stale-answer rate 1.2 % vs 0 %: the advantage is a **small-context-budget** advantage. LoCoMo/LongMemEval: no difference (§3). Say "preserves accuracy, adds supersession semantics and provenance, helps at small k" and not "improves QA" |
| P3 | Integration (HDQA + DCM) is the genuinely novel part; none of the public benchmarks covers it | **Queued (exploratory)** | v3 joint benchmark (120 luna-authored conversations over a real OpenAlex KG, H8). It is far smaller than the report's proposed 384-400 independent users and has no public KG-dialogue bridge (OpenDialKG, ReDial); call it a pilot |
| C1 | Dual-backbone matched execution | **Partly** | Qwen3.8-27B (local GGUF) and gpt-6-luna (API alias, not a dated snapshot) on WebQSP/CWQ Exp 1 only; Exp 4/7/v3 are single-backbone. State the alias caveat |
| C2 | Equal-budget and negative controls for HDQA (matched dense, matched no-decomposition, random-relation, gold vs predicted anchors) | **Mostly done** | matched dense and matched decomposition (Exp 1, Exp 7), predicted anchors (Exp 4: 87.0 vs 86.2 oracle), noisy linker (Exp 3, queued). **Random-relation / no-answer control not run** (about 0.5 GPU-h if wanted) |
| C3 | Single-pipeline DCM ablations (verbatim / append-only / extracted / dual-layer; destructive vs bi-temporal; ER gate on/off) | **Queued** | v3 DCM ablation (H7, 8 configurations incl. dedup guard on/off). **RAW-RAG-lite** (flat store + cross-encoder rerank) **not run**: it is the baseline the report says ranks first; about 2 CU on LoCoMo. "Destructive overwrite" needs no run: history recovery is 0 by construction |
| C4 | Judge pinning, cross-family judge, blind human audit | **Cross-family done, human audit not** | gpt-6-luna re-judged both arms of the v2 DCM-vs-flat contrast (902 calls): kappa 0.90-0.96 against the self-judge, contrast unchanged (audit §6.8). Provenance sheet annotation and any n >= 150 human audit remain open |
| C5 | Dual-metric reporting for knowledge-update / temporal questions on LongMemEval-S | **Not applicable as stated** | we use a 144-question subset with our own judge: class C relative to published numbers, never compared with them |
| D0 | Strict canonical parser (mandatory `ANSWER:` field, word-boundary payload containment) | **Done offline** | `bench/strict_rescore.py`, audit §6.8: zero verdict flips on Exp 1/7 under the strict parser; absolute numbers fall 3-6 pp for IO and complementary; exact-match conventions favour the KG arms |
| D1 | Complete-path retention | **Partial** | gold-in-context (and PPAP's connected-chain feature) rather than the full-path definition |
| D2 | Evidence-removal effect + COUNTERMEM-style interventions (delete / swap) | **Queued** | v3 counterfactual grounding (H9): delete supporting triples, delete length-matched random triples, swap the gold entity for a distractor; strict vs complementary |
| D3 | Harmful-merge fraction + duplicate recall | **Done** | dedup precision 18.2 % (HMF 81.8 %, 180 false merges) before the guard; 0 false merges and 35 % duplicate recall with the guard (audit §7) |
| D4 | Stale exposure / stale answer rate | **Done offline (answer level)** | see P2; context-level exposure is not stored for the stored runs |
| D5 | Dual-time success | **Done, with a caveat** | historical recovery 82.5-85 % **uses a read-time `historical` flag**; oracle-free history-aware retrieval 62.5 % at k = 3 and **50.0 % at k = 12** (0:13 vs the oracle-flag arm; the flat store recovers 92.5 / 97.5 %); audit §6.5b |
| D6 | Joint supported success + risk-coverage (AURC) | **Pending** | computed offline from the v3 joint output when it lands |
| S1 | Exact McNemar, Holm, cluster-aware inference, MDE | **Done** | pre-registered families (V3_PREREGISTRATION.md); LoCoMo cluster bootstrap and exact-McNemar power table (audit §6.8). Non-inferiority margins were not pre-registered; any such statement is post hoc |

## 3. What the stored results now say about the report's three crises

1. **Benchmark validity.** The strict parser does not overturn any Exp 1/7 conclusion; the containment convention is the *most generous
   to the no-KG baseline* (label-style mismatches such as "Persian" vs "Persian Language" are credited), so it is conservative for
   HDQA. WebQSP/CWQ label noise (about 50 % factual correctness in the KGQA audit checked in §1) is a ceiling on every absolute number there:
   report KGQAGen (about 96 % correct) as the clean benchmark and treat WebQSP/CWQ as legacy comparability tables.
2. **Verbatim-first memory.** Our DCM-vs-flat result is a null on LoCoMo (cluster CI of the self-judge difference [-2.1, +1.7] pp;
   independent judge [-1.3, +0.8] pp) and an underpowered, mostly negative direction on a 144-question LongMemEval subset (50.7 vs
   56.2 %, p = 0.077, MDE 7.9 pp; knowledge-update 80 vs 70 %, n = 20). That is the pattern the report predicts for compacted memories;
   the DCM contribution has to be framed as *augmenting* verbatim text with a supersession/provenance layer, with its benefit
   demonstrated where updates matter and the context is small.
3. **Judge / prompt drift.** The self-judge was not inflating DCM or flat (kappa 0.90-0.96 against an independent judge, same
   contrast); prompt-format sensitivity is real for the readers (up to 33 % of complementary replies on CWQ lack the `ANSWER:` field; the strict parse lowers complementary by 3-6 pp)
   and is why the opt-in format retry exists.

## 4. Minimum manuscript changes (text only; no new numbers needed beyond the tables above)

* Replace "decomposition improves accuracy" by "relation-guided retrieval improves evidence coverage; decomposition has no measurable
  accuracy effect at matched budget (MDE 6-7 pp)"; keep decomposition as a structuring device.
* Present WebQSP/CWQ numbers with both conventions (alias-tolerant containment and strict parser) and say which baseline each
  convention favours; do not compare to published containment numbers in a bolded row (comparability class B at best).
* State DCM's claim as: preserves QA accuracy on LoCoMo (CI +-2 pp), adds non-destructive supersession, and improves update accuracy
  and stale-answer rate at small context budgets on a controlled benchmark; **do not** claim zero false forgetting (25.9 % for the
  learned detector on the blind benchmark) or oracle-free historical recovery above 62.5 % (k = 3; 50.0 % at k = 12, against 92.5-97.5 % for the flat store).
* Report the learned detector's trade-off (recall 24 -> 89 %, precision 56 -> 43 %) and that all evidence for it comes from a
  synthetic benchmark plus a luna-authored set.
* Add a comparability-class column (A: same data, backbone, budget, scorer inside this repository; B: published numbers with a
  different backbone or call budget, shown for orientation only; C: mixed or lenient conventions; D: vendor-reported, prose only).
* Add the limitations the data cannot fix: no re-run of RoG / SubgraphRAG / G-Retriever / COSMOS (R5-11), no GrailQA / QALD-10 / BEAM /
  HaluMem, one local backbone for most experiments, synthetic memory and integration benchmarks authored by LLMs, self-judge only
  for most DCM numbers, no human audit.

## 5. Not done, and why

External-system reproduction (needs their checkpoints and GPU-days), a 400-user integration benchmark and public KG-dialogue bridges
(would need roughly 8 CU and a new data pipeline), a RAW-RAG-lite baseline and a random-relation control (cheap, but outside the
remaining compute plan unless the cap is raised), and any human annotation.
