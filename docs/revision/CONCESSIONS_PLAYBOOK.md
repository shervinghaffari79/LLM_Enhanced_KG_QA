# How to address what must be reworded or conceded

Companion to `R1_RESPONSE_VALIDATION_AUDIT.md` §8. For each concession: what the reviewer will check, a draft paragraph for the response letter, the replacement sentence for the manuscript, the smallest edit, and the evidence file. All numbers are copied from `results/v2/`, `results/v3/` and the audit sections cited. Stages that have not finished are marked **[pending]**; wording that depends on them is marked **[fill]** and must not be sent until the result exists. The repo holds no `.tex` or response letter, so section and table pointers are descriptive; locate each old claim by searching the manuscript for the strings listed in §11.

## 0. Rules applied to every concession

1. **Concede in the first sentence.** Reviewer #2 already wrote that unresolved memory concerns make a second rejection possible (`revision_plan.md`); defending a claim the numbers contradict is the larger risk.
2. **Turn the defect into a measured finding.** Each reviewer asked for a check (blind set, independent judge, manual sample, matched control). Say what was run, what it showed, with the number.
3. **Shrink the claim to what the numbers hold; keep the mechanism and the code.** No redesign is needed; the new claim is smaller and defensible.
4. **Edit budget.** One new table per concession, one sentence in the abstract or conclusion, one bullet in Limitations. Do not rewrite sections.
5. **Label what a number is:** `*` read-time oracle, "synthetic upper bound", "LLM-audited", "exploratory, uncorrected", n and minimum detectable effect (MDE). A null is "no effect larger than about X pp could have been detected", never "no effect".

## 1. "100 % conflict resolution, 0 % false forgetting" (R2-7, R2-9, R4 Maj 3, R4 Spec 2-3)

*What the reviewer will check:* whether the new evidence is independent of the router's own templates, and whether any zero-false-forgetting claim survives.

*Letter.* We agree. The original consolidation benchmark was hand-templated and the router's slot patterns matched its templates; removing the gold attribute label changes nothing (60/60 conflicts detected, 0 false positives either way), so the 100/100 figure reflects template alignment, not label leakage, and it does not transfer. We built (i) a blind benchmark (40 entities, five paraphrases per event, no slot labels, 200 hard negatives) and (ii) a conflict set authored by a different model (40 entities, 240 writes, with a disjoint training set). The shipped regex router obtains precision/recall 55.8/24.2 on the first and 0/0 on the second. A fine-tuned NLI pair classifier trained only on the disjoint set reaches recall 80.0-92.5 % with 0 % false forgetting on the second; on the blind benchmark it raises recall to 89.2 % (single-slot update accuracy 92.5 vs 81.2 %, 9:0, p = 0.004 at k = 3; multi-hop updates 82.5 vs 57.5 %, 13:3, p = 0.021 at k = 12) but supersedes 25.9 % (145/560) of the hard negatives (regex 4.1 %). We no longer claim zero false forgetting for any detector. Table N reports every detector on every set where it was run, and the text states that superseded entries are retained as inactive, not deleted.

*Revised sentence (abstract/conclusion).* "On a blind benchmark and an independently authored conflict set, a learned write-path classifier raises update recall from 24 % to 89 %, at a false-forgetting rate that depends on the distribution (0 % in-distribution, 25.9 % on the blind benchmark); the shipped regex router is a template-bound baseline."

*Edits.* (i) Relabel the old result "templated benchmark (upper bound)". (ii) Add Table N: detector x set with precision, recall, false forgetting, only for the cells that were run (templated: regex; blind: regex, fine-tuned NLI, closed-schema LLM; independent luna set: regex, zero-shot NLI, fine-tuned NLI, fine-tuned BERT, closed-schema LLM, open-schema LLM); leave the other cells empty and say so. (iii) Limitations bullet: the closed-schema extractor names the same eight slots as the benchmark and is an upper bound; no detector has been tested on a third author or on real conversations with gold conflicts.

*Evidence.* Audit §6.2, §6.5, §6.5b; `results/v2/qwen_dcm_blind_*`, `qwen_dcm_luna_conflict.json`, `luna_conflict_set.json`. **Done, third-party benchmark (C2, audit §6.9; `qwen_dcm_factconsolidation_v3.json`):** add to the letter after the detector sentences: "On MemoryAgentBench FactConsolidation, a third-party benchmark of conflicting fact updates, the full DCM with LLM-extracted slots answers 95.0 % of single-hop questions against 87.0 % for the same flat store at 32k facts (9 : 1 discordant, Holm p = 0.043; at 6k both are near ceiling, 99 vs 96 %), and 35.0 vs 5.0 % (6k) and 18.0 vs 6.0 % (32k) of multi-hop questions (30 : 0 and 13 : 1), using the benchmark's reference reader prompt." Do not compare with the scores in the MemoryAgentBench paper (different readers). **Done, H7 (`v3_dcm_ablation.json`, audit §6.9):** add to the letter: "A pre-registered eight-way ablation (a component keeps its claim only if removing it costs at least 3 points with p < 0.05) shows that write-time supersession is the component that matters (removing it costs 9.6 points at k = 3, 34 : 11, p = 0.001), whereas the dual-cylinder split (0 : 0), the abstraction layers (4 : 7) and the restriction of semantic links (4 : 3) have no detectable effect on QA; we now describe them as organisational choices, not contributions." Edit the contribution list accordingly.

## 2. DCM accuracy and compaction on real conversations (R2-9, R2-10, R4 Maj 3)

*Letter.* We agree that the evidence does not support an accuracy gain. On LoCoMo (307 answerable questions in 10 conversations) DCM minus flat is -0.3 pp (cluster-bootstrap 95 % CI [-2.1, +1.7]); with an independent gpt-6-luna judge it is 34.2 vs 34.5 (5:6; CI of the difference [-1.3, +0.8] pp). On a 144-question LongMemEval-S subset it is 52.8 vs 56.9 (4:10, p = 0.18; luna 50.7 vs 56.2, 4:12, p = 0.077; minimum detectable effect 7.4-7.9 pp). Compaction on real conversations is small (LoCoMo -2.7 % active entries and -0.7 % serialized size, 104 of 5,882 entries superseded; LongMemEval -8.7 % active), compared with 35-41 % in the former Table 15, which came from a stream with injected redundancy. We therefore present DCM as write-time canonicalization whose benefit scales with redundancy and conflict density, report Table 15 as an upper bound, and state that on real conversations DCM matches flat memory within about 2 pp on LoCoMo and cannot be shown better or worse on LongMemEval at this sample size.

*Revised sentence.* "On real conversations DCM is statistically indistinguishable from flat retrieval (LoCoMo -0.3 pp, 95 % CI [-2.1, +1.7]); with its history-preserving, re-ranked read path it matches a cross-encoder-reranked flat store (LoCoMo 37.8 vs 37.1 %, CI [-1.5, +2.8]; LongMemEval-S 61.8 vs 63.2 %, n.s.) and is 9 points above the original read path on LongMemEval (20 : 7, p = 0.019). Its accuracy gains are on conflict-heavy streams (MemoryAgentBench FactConsolidation; blind benchmark at tight budgets), and the 35-41 % compaction of Table 15 is an upper bound on a redundancy-rich synthetic stream."

*Edits.* Add the real-data table (LoCoMo, LongMemEval; self-judge and luna; CI and MDE); relabel Table 15; remove "improves" wording from the DCM contribution.

*Evidence.* Audit §6.3, §6.8; `qwen_dcm_locomo.json`, `qwen_dcm_longmemeval.json`, `dcm_independent_judge_v2.json`. **Done, H12 (`v3_dcm_overlay_real.json`):** with the overlay read path DCM is "matched" to RAW-RAG-lite on both benchmarks (pre-registered reading): LoCoMo 37.8 vs 37.1 (+0.7 pp [-1.5, +2.8]), LongMemEval 61.8 vs 63.2 (4 : 6, p = 0.75); vs the stored DCM arm on LongMemEval 61.8 vs 52.8 (20 : 7, p = 0.019, uncorrected). Use the revised sentence above; keep the H10 numbers below as the diagnosis that motivated the fix. **Done, H10 (RAW-RAG-lite: the flat store with a cross-encoder rerank of 60 dense candidates, matched reader tokens; exploratory):** it is above DCM on both benchmarks, 37.1 vs 34.2 on LoCoMo (21:30, p = 0.262) and 63.2 vs 52.8 on LongMemEval (6:21, p = 0.006, uncorrected); vs flat 37.1 vs 34.5 (19:27, p = 0.302) and 63.2 vs 56.9 (7:16, p = 0.093). Pre-registered reading: write-time compaction is not what carries accuracy on these benchmarks. No "DCM + rerank" arm exists, so say "a cheap read-time reranker adds more than write-time consolidation did", not "consolidation hurts". Add one sentence to the letter and one baseline row to the real-data table: "A cross-encoder-reranked flat store at matched reader tokens scores 37.1 % vs 34.2 % (LoCoMo, n.s.) and 63.2 % vs 52.8 % (LongMemEval-S, 6:21, p = 0.006, exploratory) against DCM; we therefore do not claim an accuracy benefit of DCM on real conversations." **Done, H8 (joint HDQA + DCM, 120 conversations over an OpenAlex KG):** primary not met at ceiling (flat memory violates a stale preference in 1.7 % of conversations; 1 : 2 discordant), so do not claim fewer stale recommendations. Usable: "In a joint task (120 conversations over a real OpenAlex graph) HDQA with DCM keeps 100 % citation support, loses nothing on the coexist (false-forgetting) control, and recovers the user's previous preference without an oracle flag in 98.3 % of conversations vs 88.3 % for flat memory (12 : 0, p = 0.0005), because the superseded entry stays linked to its successor. On conversations of this length the full transcript is equally accurate at the same reader tokens; DCM's role is bounded memory as conversations grow, not higher accuracy."

## 3. Dedup precision (R2-9; reader-reported discrepancy 2)

*Letter.* Replaying the consolidation benchmark showed that 220 merges were made, 40 on labelled duplicates and 180 on template-similar "background" facts that differ only in a number or ordinal; dedup recall was 100 % and precision 18.2 %. Raising the similarity threshold does not fix this (precision 69 % at 0.97). We added a guard that refuses to merge facts that differ in numbers, ordinals or counters; it yields 40 merges, precision 100 %, recall 100 % at every threshold from 0.85 to 0.97. The guard is a heuristic written after we saw the failure; on LoCoMo it blocks 7 of 55 merges and prevents at least one real information loss ("my fourth ..." merged into "my first ...").

*Revised sentence.* "Similarity-only dedup merged distinct facts (18.2 % precision on the synthetic benchmark); a number/ordinal guard removes these merges. The reported -54.6 % storage is an upper bound on a synthetic benchmark and was largely lossy collapse before the guard."

*Edits.* Add dedup precision and recall columns to the consolidation table; add the guard to the method description; state that QA never asks about the collapsed background facts, so the loss was unmeasured.

*Evidence.* Audit §7 item 2; `results/v2/dedup_audit.json`.

## 4. Historical recovery (R4 Spec 2)

*Letter.* The 85.0 % historical-recovery figure relied on a read-time flag that switches superseded entries on for history questions. Every such number now carries an asterisk. We implemented an oracle-free variant (superseded entries are retrieved for history-seeking questions without the flag): 62.5 % at k = 3 and 50.0 % at k = 12 for the learned write path, against 92.5 % and 97.5 % for flat memory; every one of the 13 questions lost at k = 12 was answered "I don't know". Consolidation therefore trades historical recall for current-state accuracy, and the trade is recovered only with an oracle. We do not present history-aware retrieval as a remedy.

*Revised sentence.* "Consolidation improves current-state answers but loses history unless the reader is told that the question is historical; our oracle-free variant does not close the gap."

*Edits.* Asterisk on every oracle number; one Limitations bullet; remove "preserves history" wording. The retrieved context was not stored, so do not explain the mechanism.

*Evidence.* Audit §6.5b; `qwen_dcm_blind_learned_k3.json`, `qwen_dcm_blind_learned_k12.json`. **Done, H11 (`qwen_dcm_blind_overlay_k3.json`, `_k12.json`; replaces `blindhist`):** a read-path fix (superseded entries kept retrievable and tagged, at most max(1, k/4) per context, plus a cross-encoder re-rank), no oracle. It changes the paragraph above: replace its last two sentences with "We therefore changed the read path: superseded entries remain retrievable, tagged as historical and capped at a quarter of the context, and candidates are re-ranked by a cross-encoder. Without any oracle this recovers 92.5 % (k = 3) and 85.0 % (k = 12) of historical questions, against 100 % and 97.5 % for a flat store with the same re-ranker, and at k = 3 it raises current-state update accuracy over that store (15 : 1 discordant, Holm p = 0.001; overall 82.9 vs 74.2 %). At k = 12 the update gain is not significant (14 : 7) and history is 12.5 points lower, so we present the benefit as specific to tight context budgets." Revised sentence: "Consolidation with a history-preserving read path improves current-state answers when the context budget is tight and keeps most of the history without an oracle; with a generous budget a re-ranked flat store is as accurate and recovers more history." Also H8 (joint task): oracle-free history 98.3 vs 88.3 % for flat memory (12 : 0).

## 5. Provenance (R2-6, R5-8, R5-10)

*Letter.* We corrected the provenance table. The 95.7 % previously shown for parametric-labelled answers was one minus the share fully entailed by the graph, not label validity; label validity is 34.8 % (8/23), and 75.7 % of graph-labelled answers are fully entailed (CWQ 60 %). The audit covers 88 items and was performed by a language model (gpt-6-luna, the same vendor as the generator) without human verification. The reviewer allowed either a manual sample or narrower claims; we narrow the claim to "citation-index resolution and self-reported source, LLM-audited". We also report that Qwen omits the SOURCE field on 34 % of complementary CWQ outputs (0 % on the OpenAI models) and that, for the Qwen complementary answers, accuracy when `graph` was declared is 88.8 % (WebQSP) / 86.4 % (CWQ) against 75.0 % / 26.7 % when `parametric` was declared.

*Revised sentence.* "Source labels are self-reported and were audited by a language model on 88 items; they are not a validated measure of grounding."

*Edits.* Replace 95.7 % by 34.8 % (n = 88) and describe 95.7 % as "not fully entailed by the graph"; add the audit-method caveat; say that the blind human annotation sheet exists and has not been annotated.

*Evidence.* Audit §0 F3, §7 item 1; `results/provenance_audit_90.json`; `REVISION_RESULTS_SUMMARY.md` Table 3. **[pending, fill]** H6 (`v3exp9`: sufficiency predicted from retrieval-only features, no self-report) and H9 (`v3cf`: delete supporting triples, delete irrelevant triples, swap the gold string; exploratory). Present both as controlled alternatives to self-report, not as proof of faithfulness.

## 6. KGQAGen stress test (R2-4)

*Letter.* We re-ran the stress test with question-derived anchors (n = 200, set-EM). With a complete proof, HDQA-strict beats dense retrieval (87.0 vs 84.0, 7:1, p = 0.07 with random distractors; 87.5 vs 84.0, 8:1, p = 0.039 with hard distractors, uncorrected). With 25 % and 50 % of proof edges removed the advantage disappears (76.5 vs 78.0, p = 0.63; 62.5 vs 65.5, p = 0.31), and the complementary policy never beats strict or dense. Predicted anchors (87.0) match oracle anchors (86.2, n = 80). The "hard" distractors are triples of other questions, so they test topical confusability but not contradictory facts about the same entity; we state that and make no claim about contradictory evidence.

*Revised sentence.* "The advantage of strict, relation-guided answering over dense retrieval holds when the evidence is complete and is not robust to missing proof edges."

*Edits.* Replace any robustness-to-incompleteness claim; add the four-regime table (n = 200) to the appendix; do not quote containment numbers for this experiment (under containment the complementary arm looks up to 11 pp better than strict, only because 8-28 % of its replies lack an `ANSWER:` field and the prose contains the gold string).

*Evidence.* Audit §6.4, §6.8; `qwen_exp4_kgqagen_stress_predicted_anchors.json`.

## 7. Decomposition and strict-versus-no-retrieval (R5-4, R2-1, R2-10)

*Letter.* We agree that decomposition cannot be separated from retrieval and generation without a matched control. At matched budgets (Exp 7, n = 200) decomposition changes accuracy by +0.5 / 0.0 / +1.5 pp (Holm p = 1.0 at all three budgets; MDE 5.7-6.9 pp), whereas relation-guided anchored retrieval raises gold-in-context over dense retrieval by 9.0 and 11.0 pp (33:15, p = 0.013; 36:14, p = 0.003). Against a fair chain-of-thought comparator with relation-guided retrieval (1,024-token budget, non-compliance 0.5-5 %), HDQA-strict is higher by 5.0 and 6.5 pp (14:4, p = 0.031; 23:10, p = 0.035; Holm over the two datasets 0.062 and 0.070). We therefore describe HDQA as comparable to or better than chain-of-thought, attribute the gain to relation-guided retrieval and the two-call strict generator, and present decomposition as a structuring device whose accuracy value is unproven. Strict generation does not beat the no-retrieval backbone on accuracy under containment scoring (35:29, p = 0.53; 35:35, p = 1.0); under exact-match scoring it does (WebQSP 70.5 vs 51.0, 58:19, p = 1e-5; CWQ 34.0 vs 21.0, 50:24, p = 0.003) because the parametric reader answers "Persian" where the label is "Persian Language". Strict generation's selling point is provenance, and the complementary policy is the accuracy policy (+8.5 to +43 pp over strict on three backbones; the low end is Qwen CWQ under format-strict scoring).

*Edits.* Replace "outperforms" by "comparable to or better than"; state the convention dependence; give the CWQ complementary figure under both scorings (48.5 containment, 42.5 format-strict).

*Evidence.* Audit §6.1, §6.6, §6.8; `qwen_exp1_5_cross_backbone_cot.json`, `qwen_exp7_decomp_matched.json`, `strict_rescore.json`. **Done, held-out replication (Exp 9, items 200-399, never used before; `v3_exp9_policy.json`):** add to the letter: "On 400 held-out questions (WebQSP and CWQ items 200-399) the complementary policy beats the no-retrieval backbone (77.5 vs 65.5 %, 43 : 19, p = 0.003; 47.0 vs 33.0 %, 42 : 14, p = 0.0002), and the strict-first cascade, which we had selected after seeing the first sample, is confirmed (75.5 vs 65.5 %, p = 0.021; 47.5 vs 33.0 %, p = 0.0002). Strict alone is again not significantly better than the backbone (52.5 vs 49.2 % pooled)." A retrieval-only sufficiency predictor (H6) did not beat the cascade; do not present it as a contribution.

*Done, MetaQA (Exp 6b, pre-registered amendment 15, fresh items, `qwen_exp6b_metaqa_predhops.json`):* add to the letter: "On MetaQA, a movie knowledge graph outside Freebase and Wikidata, relation-guided retrieval with the hop depth predicted from the decomposer's plan (correct for 94 % of 3-hop questions) beats dense retrieval at the same context budget: 62.0 vs 42.0 % on 3-hop (26 : 6, exact p = 0.0005) and 98.0 vs 91.0 % on 2-hop (7 : 0, p = 0.016); the strict-first cascade reaches 71.0 %. Removing decomposition while keeping the predicted depth and budget changes nothing (62 vs 62, 2 : 2), so we attribute the gain to depth-matched relation-guided retrieval." Disclose that an earlier run with the dataset's hop label (an oracle) gave 75 vs 33 and that the non-oracle rule was fixed after seeing it, which is why it was re-tested on fresh items. Do not cite the 75 % figure as the result. The complementary policy is not the accuracy policy on 3-hop MetaQA (28 %, 77 % format non-compliance); say so next to the cross-backbone policy claim.

## 8. Pruning (R2-3, R5-5, R2 Minor 5)

*Letter.* To test whether the pruning loss is a path-breaking effect, we implemented a structure-preserving selector (anchor connectivity, sub-question coverage, bridge credit, fan-out penalty) and pre-registered its test. It did not improve gold-in-context over cross-encoder top-k at matched budgets (CWQ n = 200, structure-preserving vs top-k at the adaptive, 600 and 1000 budgets: 67.0 vs 65.5, 60.5 vs 60.5, 67.5 vs 66.5; MetaQA cells at the 96-100 % ceiling; 4 of 9 cells favourable, 0 Holm-significant). We report it as a negative result and keep the cross-encoder pruner. In the shipped pipeline, pruning is the first point of failure for 2.5 % of the questions on both datasets (about 9 % of the WebQSP failures and 4 % of the CWQ failures); the dominant first failures are retrieval misses (19.0 % of questions on WebQSP, 35.0 % on CWQ) and strict abstentions or wrong answers with the answer in context (6.5 %, 28.5 %). The bounds `hops` and `max_rel` are therefore a recall/budget trade-off, not a validated optimum.

*Edits.* One appendix table; no change to the method. Do not call `(hops, max_rel) = (2, 12)` optimal.

*Evidence.* Audit §6.9, §7 item 5, §1 R2-3; `v3_exp8_ppap.json`, `v3_exp8_dev_grid.json`. **[pending]** exp2 re-run (n = 60) will add retrieval statistics but cannot fix the power problem.

## 9. External comparators (R5-11)

*Letter.* We did not re-implement RoG, SubgraphRAG, G-Retriever or COSMOS; their trained components and graph preprocessing differ from our setting, and no equivalent comparison on our backbone and splits was possible in the revision window. We added the matched controls that can be run exactly: chain-of-thought with relation-guided or dense retrieval, dense retrieval at a matched token budget, replication on three backbones, and a strict-first cascade. Published ToG, StructGPT and RoG numbers are listed only as context with their non-equivalence stated. We name the missing comparators as a limitation.

*Edits.* Limitations bullet; label the leaderboard table "not equivalent".

*Option that needs a decision and compute:* re-implement one comparator on the same subgraphs and backbone (not run; no estimate exists).

## 10. Independent-judge coverage (R2-8)

*Letter.* The independent judge (gpt-6-luna) re-graded the Qwen3.8-27B outputs; agreement with the self-judge is kappa 0.90-0.96 and the DCM-versus-flat conclusion is unchanged. The headline figures from the original gpt-5.4-nano reader and judge were not re-judged, and no human annotation was performed. The preference category (kappa 0.39, n = 20) is the weakest and is flagged.

*Edits.* One sentence in the evaluation protocol; no change in the tables.

*Evidence.* Audit §6.8; `dcm_independent_judge_v2.json`.

## 11. Strings to search for in the manuscript

`100%`, `100 %`, `0% false`, `zero false`, `35`, `41` (Table 15), `54.6`, `67.5`, `95.7`, `superior`, `outperform`, `robust`, `preserves history`, `historical` (every recovery number needs `*`), `typed retrieval`, `Exp 4` containment figures, `Table 9` / `Table 8`.

## 12. Wording to avoid

"No false forgetting" for any detector; "superior" for HDQA against chain-of-thought; "robust to incomplete evidence"; "validated provenance"; recovery numbers without `*`; containment figures for the KGQAGen stress test; "no effect" for a null; "history-aware retrieval fixes history".

## 13. Order of work

1. Now: sections 1, 3-10 can be written as above; the **[fill]** parts of sections 1, 2, 4, 5 wait for their stages.
2. Done: section 1 (H7, C2), section 2 (H8, H10, H12), section 4 (H11), section 7 (held-out replication).
3. After `v3exp9` and `v3cf`: fill section 5.
4. Before sending: re-read every number against the audit and the result file; state the compute and judge-spend ledger from audit §6.7.
