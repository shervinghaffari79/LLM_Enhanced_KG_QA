# v3 experiments: pre-registration (written before any v3 result exists)

Separate implementation under `bench/v3/` (reuses the audited v2 harness only as a library). Backbone Qwen3.8-27B (UD-Q4_K_M,
llama.cpp, thinking off), one Colab L4 per session. Exact McNemar for paired binary outcomes, Wilson CIs for rates, paired
bootstrap (2,000 resamples) for mean differences, Holm correction inside each primary family. Parameters are fitted on DEV items
that never appear in TEST and frozen in a JSON file before the test run starts. Nulls and losses are reported.

## H5. Path-Preserving Adaptive Pruning (PPAP) vs cross-encoder top-k (Exp 8)
Selector: greedy marginal utility per token with relevance, anchor-connectivity, sub-question coverage, bridge credit and a
fan-out penalty (`bench/v3/ppap.py`). Weights: 36-point grid chosen on DEV (CWQ items 400..520; MetaQA 2-/3-hop seed 29, disjoint
from test) by gold-in-context only (no answer model); chosen config frozen.
* TEST: CWQ items 200..400, MetaQA 2-hop and 3-hop (seed 13, n = 100 each); strict policy; budgets {adaptive, 600, 1000}.
* **Primary family (Holm over 9 tests):** gold-in-context, PPAP vs CE-topk at the same budget, 3 test sets x 3 budgets.
  Success = Holm p < 0.05 with more PPAP-only than CE-only discordant pairs in at least 6 of 9 cells.
* Secondary: accuracy (same pairs), plan >= 2 subgroup on CWQ, tokens actually used.
* If the primary fails the paper says "structure-preserving selection is budget-neutral on these benchmarks".

## H6. Evidence-aware source selection (Exp 9)
Sufficiency predictor = logistic regression on retrieval-only features (top CE score, margin, sub-question coverage, anchor
connectivity, connected-chain availability, conflict, anchor linking). No answer-model signal. DEV = WebQSP + CWQ items 400..500,
TEST = items 200..400 of each (disjoint from Exp 1 items 0..200). Two thresholds fitted on DEV: objective = accuracy
(low -> parametric answer) or accuracy - 0.5 x wrong-answer-rate (low -> abstain). Compared with strict, complementary,
parametric-only, strict->parametric fallback, strict->complementary cascade.
* **Primary:** evidence-aware (low -> parametric) accuracy vs the strict->complementary cascade and vs complementary alone, exact
  McNemar, pooled TEST (Holm over 2). Success = significantly higher accuracy, OR equal accuracy (non-inferior within 2 points)
  with a lower non-graph-answer rate.
* Secondary: wrong-answer rate / selective accuracy of the abstain variant; AUC of the predictor on TEST.

## H7. DCM component ablation (blind consolidation benchmark, 720 writes / 240 QA)
Write path = learned pair classifier (trained on the slot-/entity-disjoint luna set; never on this benchmark). Eight configurations
(flat, dedup no guard, dedup + guard, supersession only, single cylinder, no layers, unrestricted semantic links, full).
* Report dedup P/R/F1, false-merge rate, conflict P/R/F1, false forgetting, correct-update rate, historical recovery, active/total
  entries, serialized KB, embedding-index KB, reader input tokens, at k = 3 and 12.
* **Rule:** a component (cylinder separation, layers, link restriction) keeps its novelty claim only if removing it lowers the
  primary metric (conflict F1 or SH-update/History accuracy at k = 3) by >= 3 points with a paired McNemar p < 0.05; otherwise it is
  described as an engineering choice.

## H8. Joint HDQA + DCM (120 luna-authored conversations over a real OpenAlex KG)
Types: switch (S, 60), coexist (C, 30), temporary (T, 30). Systems: HDQA only, + flat memory, + DCM without supersession,
+ full DCM, + full transcript (reference), + PPAP variant if H5 passes.
* **Primary:** stale-preference violation rate (conversation level), HDQA + full DCM vs HDQA + flat memory and vs + DCM without
  supersession, exact McNemar on the 90 S+T conversations, Holm over 2. Success = fewer violations at p < 0.05.
* Secondary: recommendation relevance (current area AND year >= preferred; paired bootstrap), history recovery, citation support,
  tokens; type-C conversations are the false-forgetting control (full DCM must not lose the second interest).
* Reference: if the full transcript in the prompt matches full DCM, the paper states that memory machinery is justified only by
  token cost / scale, not accuracy, on short conversations.

## H9. Counterfactual grounding of the strict vs complementary readers (exploratory; `bench/v3/counterfactual_eval.py`)
Added 2026-12-14 ~11:05 UTC, before any counterfactual result exists; motivated by the external methodology review (controlled
evidence-removal / evidence-edit interventions instead of observational faithfulness scores). Held-out CWQ items 200..399; eligible =
the cross-encoder-pruned adaptive-budget context contains a gold answer inside at least one triple (word-boundary match on the SQuAD
normalisation) and at least one non-supporting triple. Per eligible item and per reader policy (strict, complementary), four contexts:
`full`; `del_supp` (every triple that mentions a gold answer removed); `del_irr` (the same number of non-supporting triples removed at
random, seeded); `swap` (the gold string in the supporting triples replaced by a distractor entity taken from the same context,
preferring a tail of the same relation; items whose gold string cannot be fully replaced are dropped from the swap analysis).
* Outcomes: accuracy, abstention (empty ANSWER), unparsed rate (no `ANSWER:` field; such outputs are excluded from follow/persist),
  evidence-removal effect ERE = acc(`del_irr`) - acc(`del_supp`), swap follow rate (the ANSWER names the planted entity),
  **edit-induced** follow rate (names it AND did not already name it with the unedited graph, because a context neighbour can be a
  plausible answer on its own), persistence of the original gold answer, parametric-only accuracy on the same items.
* **Family (Holm over 3, exact two-sided McNemar on paired items):** H9a strict: acc(`del_irr`) vs acc(`del_supp`) (a manipulation
  check: it should be large for a graph-faithful reader; it is not evidence of an advantage); H9b abstention on `del_supp`, strict vs
  complementary (strict should abstain more; complementary should rescue part of the questions from parametric memory); H9c
  edit-induced follow rate on `swap`, strict vs complementary (strict should follow the graph it is given more often).
* Reading: a strict reader that abstains when its evidence is removed and follows an edited graph is *graph-faithful*, which is also
  what makes it wrong when the graph is wrong; the complementary reader trades faithfulness for coverage. Both are reported; neither is
  claimed to be better in general. No claim about hallucination rates in deployed systems is made from this synthetic intervention.
* **Outcome (recorded ~00:15 UTC 2026-12-15; file finished 23:57):** 130 eligible of 200. H9a 61 : 1 (Holm p = 8e-17), H9b 58 : 1
  (Holm p = 4e-16), H9c 15 : 3 (Holm p = 0.0075): all pass as specified. Post-hoc sensitivity (not part of the family): restricted to
  items where both readers produced an `ANSWER:` line, H9c is 7 : 3 (p = 0.34, follow rates 39.0 vs 39.1 %), so H9c reflects
  complementary format non-compliance; H9a 54 : 1 and H9b 31 : 1 hold under the same restriction.

## H10. RAW-RAG-lite vs flat memory and DCM on real conversations (exploratory; `bench/v3/rawrag_lite.py`)
Added 2026-12-14 ~11:20 UTC, before any RAW-RAG-lite result exists; motivated by the external review's claim that raw history + dense
retrieval + cross-encoder rerank is the baseline that compacted memories fail to beat. The arm is the stored flat arm with ONE change:
60 dense candidates are re-ranked by `cross-encoder/ms-marco-MiniLM-L-6-v2` and the top 20 are kept (same encoder, reader prompt, top_k,
self-judge, items and order as `results/v2/qwen_dcm_locomo.json` n = 407 incl. 100 adversarial, and `qwen_dcm_longmemeval.json` n = 144).
* Outcomes: self-judge accuracy and token-F1 on answerable items, adversarial abstention, per category / question type.
* Tests (no confirmatory claim, uncorrected): exact McNemar RAW-RAG-lite vs flat and vs DCM; conversation-level cluster bootstrap on LoCoMo.
* Reading: if RAW-RAG-lite > DCM the paper must say that write-time compaction is not what carries LoCoMo/LongMemEval accuracy; if
  RAW-RAG-lite <= DCM the baseline is reported as matched, not as a win (the stored comparison is already a null).

## H11. Lossless DCM overlay + re-ranking on the blind consolidation benchmark (added 2026-12-14 ~13:10 UTC, before any H11 result)
Motivation (stated before the run): H10 showed that a cross-encoder re-rank of the flat store adds more accuracy than write-time
consolidation, and audit §6.5b showed that hiding superseded entries loses history without a read-time oracle. Fix = two read-path
changes, no write-path change: (a) superseded entries stay retrievable and are shown tagged `[HISTORICAL/SUPERSEDED]` instead of being
hidden, at most `max(1, k // 4)` of them per context ("capped"); (b) 60 dense candidates are re-ranked by the same cross-encoder as
RAW-RAG-lite. No oracle `historical` flag in any arm. Code: `FastDCMStore.retrieve_overlay`, `--only-blind-overlay`.
* Arms (k = 3 and 12, same 720 writes / 240 questions): Flat-RAG + rerank (baseline); overlay-capped (learned classifier + guard)
  = **primary DCM arm**; overlay-capped (regex router + guard); overlay-uncapped (learned + guard).
* **Primary (Holm over the two k):** current-state update accuracy (SH-update 80 + MH-update 40 = 120 questions), overlay-capped
  learned vs Flat + rerank, exact McNemar. Success at a k = Holm p < 0.05 with more DCM-only discordant pairs.
* Safety (descriptive, n = 40 each): historical recovery and retention of the primary arm within 10 points of Flat + rerank.
* Secondary: the other two DCM arms, overall accuracy (240), polarity, reader tokens; the stored oracle-flag numbers are shown only for
  reference and are not compared statistically.

## H12. DCM overlay on real conversations (exploratory; added 2026-12-14 ~13:10 UTC, before any H12 result)
The SHIPPED write path (dedup + regex-router supersession) plus the dedup guard, read through the capped overlay with the same re-ranking
(`rawrag_lite.py --store dcm_overlay`; k = 20, at most 5 superseded entries), on exactly the RAW-RAG-lite items (LoCoMo 407 incl. 100
adversarial; LongMemEval-S 144), same reader prompt and Qwen self-judge.
* Read as "matched" to RAW-RAG-lite if the CI of the difference covers 0 (cluster bootstrap on LoCoMo, exact McNemar on LongMemEval) and
  the point estimate is >= -2 points; vs the stored DCM arm: exact McNemar (uncorrected). Knowledge-update and temporal subgroups descriptive.

## Amendments and deviations (chronological; each written before the affected results were seen)
1. **One GPU, not two.** A second L4 could not be allocated; every stage runs serially on the single L4 `kgqa` (llama.cpp reader
   holds ~17 GB; the encoders and the classifier fine-tune share the remaining ~5 GB). Order is by value per CU because the cap will
   cut the tail: blindlearned -> v3 exp8 -> v3 joint -> v3 counterfactual (H9) -> v3 exp9 -> v3 DCM ablation -> MetaQA -> FactConsolidation
   -> exp3 -> blindhist -> exp2.
2. **Exp 8 restarted with the reader format retry.** The first exp8 run (started 10:34 UTC) was killed at 10:49 during its DEV stage
   (60 of 200 dev items), after the MetaQA 3-hop finding that the strict reader writes step-by-step reasoning and is cut off at 96
   tokens before `ANSWER:` (0% format-compliant on a 6-item probe). The restart sets `KGQA_FORMAT_RETRY=1` for exp8 and MetaQA only: a
   reply without an `ANSWER:` line is re-asked once with a format-forcing instruction, the retry is charged to tokens, latency and
   calls, and `hit_first_pass` (containment on the unrepaired first reply) is stored so the no-retry number stays recoverable. PPAP and
   CE top-k are scored under the same retry, so H5 is unaffected in direction. All earlier stages ran without it.
3. **Learned conflict classifier.** `cross-encoder/nli-deberta-v3-base` fine-tuned once (4 epochs, seed 0) on the slot-/entity-disjoint
   luna training set, cached at `/content/learned_pair_scorer`, and reused by blindlearned, v3 DCM ablation and v3 joint (identical
   weights in every stage). The first training ran on CPU because the GPU had ~370 MB free; a CUDA class-weight device bug that the
   CPU fallback had hidden was fixed before the stage was re-run (the stage had printed `END rc=0` with no output files: stage exit
   codes are not evidence that a stage produced results, output files are checked instead).
4. **PPAP.** In the killed run and in the tiny smoke runs, the DEV grid selected alpha = 1 and beta = gamma = delta = 0, i.e. the
   CE-like point; on the 60 dev items scored before the kill, CE top-k reached 83.8% gold-in-context against 83.6% for the chosen
   configuration. H5 is therefore expected to be null; it is run as pre-registered and reported either way.

5. **RAW-RAG-lite added (queue 10).** At 11:20 UTC queue 9 (waiting inside its first stage, blindlearned) was replaced by queue 10, which
   waits for the running blindlearned process and then runs the same stage order with the RAW-RAG-lite stage inserted after the
   counterfactual stage. Queue 9's bash parent was killed; the stage process it had started was left running and finished normally.
   The stored LoCoMo / LongMemEval result files were uploaded to the VM (`/content/stored`) so the new arm is paired with the stored arms.

6. **Exp 8 DEV finished (~11:33 UTC, restart with format retry); TEST not yet seen.** n_dev = 200 (CWQ 120, MetaQA 2-hop 40, 3-hop 40),
   gold-in-context at the two dev budgets: cross-encoder top-k 84.2 %; best of the 36 grid points 83.9 % (alpha = 1, beta = gamma = delta = 0,
   lambda = 0.5, max_same = 3; per stratum CWQ 59.2, MetaQA-2 97.5, MetaQA-3 95.0); no grid point beats top-k, and the only points that
   change the selection materially (delta > 0, bridge credit) trade CWQ up (60.4) for MetaQA-3 down (88.8). The frozen configuration is
   therefore the cross-encoder-like point and H5 is **expected to be null** (it is still run and reported as pre-registered).
7. **Power note (computed ~11:36 UTC, before any H6-H10 result exists; `bench/v3/power_table.py`).** Exact two-sided McNemar, 80 % power,
   minimum detectable net difference in percentage points for discordance rates 10 / 20 / 30 % (alpha = 0.05 / m for the first step of a
   Holm family of size m; n/a = even a one-sided split of all discordant pairs does not reach 80 % power):

   | test | n | m | MDE at psi = 10 / 20 / 30 % |
   |---|---:|---:|---|
   | H5 gold-in-context, CWQ | 200 | 9 | 7.9 / 11.4 / 14.1 |
   | H5 gold-in-context, MetaQA 2-hop or 3-hop | 100 | 9 | n/a / 15.7 / 19.6 |
   | H6 evidence-aware vs cascade, pooled TEST | 400 | 2 | 5.7 / 8.2 / 9.3 |
   | H7 overall QA (one benchmark) | 240 | 1 | 7.3 / 10.4 / 12.9 |
   | H7 SH-update task | 80 | 1 | n/a / 17.4 / 21.8 |
   | H7 other tasks | 40 | 1 | n/a / n/a / 28.9 |
   | H8 stale-preference violation, S + T conversations | 90 | 2 | n/a / 16.5 / 20.6 |
   | H9 counterfactual, 150 eligible items | 150 | 3 | 8.9 / 13.1 / 16.1 |
   | H9 if only 100 items are eligible | 100 | 3 | n/a / 15.7 / 19.6 |
   | H10 LoCoMo answerable | 307 | 1 | 6.5 / 9.3 / 11.4 |
   | H10 LongMemEval subset | 144 | 1 | 9.1 / 13.4 / 16.5 |

   Consequences stated in advance: (i) the H7 rule "a component keeps its novelty claim only if removing it lowers the metric by >= 3
   points with p < 0.05" cannot be met on a per-task basis at n = 40-80 (a 3-point difference is 1-2 questions); a component that fails
   the rule is therefore described as "no detectable effect at this sample size", **not** as "no effect"; (ii) per-MetaQA-hop H5 cells
   (n = 100) can only detect differences of 15 points or more, so a null there is uninformative and the pooled direction count (>= 6 of 9
   cells) is the only pre-registered way to read them; (iii) H8 (n = 90) cannot detect a stale-violation difference below ~16 points at
   psi = 20 %, so a non-significant H8 result must not be read as "memory does not help".

8. **Queue 11 (12:07 UTC): exp8 TEST retrieval-only, new stage order, cap guard.** Measured cost drove this change, not any result: the exp8
   accuracy TEST ran at 16.5-19 s per CWQ item (six strict reader calls per item at the calibrated 2.7 s per call; 100 of 200 CWQ items were
   done after 28 min), i.e. about 1.5 h more for the CWQ and MetaQA test sets (about 4-5 CU), while the whole remaining queue needs about
   32 CU against about 19 CU available under the 54 CU cap (balance 137.18 at 12:06, floor 117.93, 2.73-2.77 CU/h). The pre-registered primary
   family of H5 is gold-in-context and needs no reader, so the TEST is run **retrieval-only**: same items, same three budgets, the frozen DEV
   configuration re-used from `v3_exp8_dev_grid.json` (DEV not re-run), no reader calls, about 15 min. The secondary accuracy comparison and the
   plan >= 2 accuracy subgroup are therefore **not run** and are reported as such. The accuracy run was stopped before it wrote any file; none of
   its results was seen. Queue 11 also orders the remaining stages by value per CU (RAW-RAG-lite, joint H8, DCM ablation H7, exp9 H6,
   counterfactual H9, blindhist, then MetaQA, FactConsolidation, exp3, exp2) and **skips** a stage whose conservative duration estimate does not
   fit before the cap deadline instead of starting a stage that would be cut (estimates in seconds: exp8 1500, RAW-RAG 2700, joint 5400, DCM
   ablation 4800, exp9 5400, counterfactual 4800, blindhist 1200, MetaQA 3600, FactConsolidation 4800, exp3 3000, exp2 3600; they are guesses
   from the measured 2.7 s per reader call, not measurements). Expected: the first six stages fit; MetaQA, FactConsolidation, exp3 and exp2
   (the v2 scale-ups, about 4 h) do not, and are reported as not run unless the cap is raised.

9. **Queue 12 (12:14 UTC): exit-code fix, no change of design.** The stage lines `END rc=0` printed by queues 1-11 were always 0 (`$?` was read
   after a command substitution in the same `echo`); queue 12 reads the status first and also prints it for skipped stages. The hand-over
   (queue 11 bash parent stopped, its exp8 python left running, queue 12 waits for it and continues at RAW-RAG-lite) changes neither stage
   commands nor the cap deadline (18:57 UTC at the 54 CU cap). Success of every stage is judged from its output file and log, not from rc.

10. **Queue 13 (12:32 UTC): overall compute cap raised from 54 to 66 CU (user-approved, message of 12:28:49 UTC); no change of design.** The user answered
   the question asked after amendment 8 ("raise the cap to about 66 CU?") with "yes, raise the cap to 66 CU" (verbatim). Consequences: the global balance floor moves
   from 117.93 to 105.93 (= 171.13 - 66 + 0.8 safety margin; balance at the approval 136.27 at 12:29, 34.9 CU used so far, about 30.3 CU = 10.9 h available at
   2.77 CU/h), the queue's cap deadline from about 18:57 to about 23:19 UTC (38,800 s counted from 12:32:30), and the four v2 scale-up stages that
   amendment 8 expected to be skipped (MetaQA, FactConsolidation, exp3, exp2) are expected to fit and are **not** cut in advance. The guard keeps its
   rule (a stage whose conservative estimate does not fit before the deadline is skipped and reported as not run); `/content/cap_extra_seconds`
   can only extend the deadline and is used only if the user grants more. Stage commands, sample sizes, hypotheses and the order of amendment 8 are
   unchanged (RAW-RAG-lite is the stage in flight at the hand-over and finishes under queue 12's command line; queue 13 starts at the joint stage).
   The estimates of the stages after RAW-RAG-lite (joint ... exp2) sum to 36,600 s, and RAW-RAG-lite still had about 1,900 s of its own estimate to run, against
   38,800 s available: the schedule is tight and the last stage (exp2) is the most likely to be skipped, although the estimates are conservative
   (exp8 was estimated at 1,500 s and took about 720 s). Housekeeping
   found while preparing queue 13: a stage's redirect (`stage ... > log`) truncates the log of a skipped stage as well; the RAW-RAG log is therefore
   mirrored by a `tail -F` follower into `v3_rawrag.keep.log` and the result files are the evidence (the exp8 result JSON was unaffected).

11. **Queue 14 (written ~13:10 UTC, before any of the affected results): fixes and re-ordering after the H10 result, at the
   user's request to test small code fixes and the regimes where the system is expected to win.** (i) New H11 and H12 (above).
   (ii) FactConsolidation (C2 of `WINNING_REGIMES_PREREGISTRATION.md`) runs with `FC_PLAN=v3`: only the pre-registered primary sizes and k
   (6k and 32k, k = 20; 64k and k = 5 dropped for compute), arms Flat-RAG, DCM-Full + LLM slots (the primary pair, test unchanged), plus
   Flat-RAG + rerank and DCM-Full + LLM slots + rerank (secondary, same test); the regex-slot and supersession-only arms are dropped.
   Output `qwen_dcm_factconsolidation_v3.json`. (iii) exp9 (H6) runs with `KGQA_FORMAT_RETRY=1`: a strict/complementary reply without an
   `ANSWER:` field is retried once with a format-forcing instruction; both calls are charged and the first-pass score is stored, so the
   no-retry number stays recoverable; H6's decision rules are unchanged. (iv) `_format_mem_context` now shows the timestamp of the
   newest write merged into an entry (it showed the first write's time next to the newest text); this affects only stages run from queue 14
   on. (v) Dropped: `blindhist` (superseded by H11) and the `exp2` re-run (n = 60 cannot change Exp 2's power; the stored Exp 2 stands).
   (vi) Order: joint (running) -> FactConsolidation v3 -> H11 -> H12 -> exp9 -> MetaQA -> DCM ablation (H7) -> counterfactual (H9) ->
   exp3; the cap guard (66 CU, deadline 23:19 UTC) skips what does not fit, from the end. All earlier results stay reported.

12. **Cap 66 -> 72 CU (user message of 2026-12-14 ~13:20 UTC, before any queue-14 result).** No hypothesis, arm, metric, stage
   or order changes. The queue's guard reads `/content/cap_extra_seconds` = 7,800 s (6 CU at the measured ~2.77 CU/h), so the cap
   deadline moves from about 23:19 to about 01:29 UTC; the watcher's balance floor moves to 99.93 (= 171.13 - 72 + 0.8). Purpose: let
   the stages at the end of the queue (counterfactual H9, exp3) run instead of being skipped.

13. **Execution fault, FactConsolidation v3 restarted (~14:30 UTC VM time; no design change).** The first fcv3 start (14:18) inherited
   `FC_MAXQ=2` from a VM smoke test (the Colab exec kernel keeps environment variables between calls), so it answered 2 of the
   100 + 100 questions per size and arm. Its output is kept as `results/v2/qwen_dcm_factconsolidation_v3.INVALID_maxq2.json` and is not
   evidence. The queue script now unsets `FC_MAXQ` and `BLIND_ARMS_ONLY`; the restarted run's process environment was checked (only
   `FC_PLAN=v3`). `FC_MAXQ` is read only by FactConsolidation, so the joint (H8) and RAW-RAG-lite (H10) results are unaffected. Cost about
   0.5 CU; expected end of the queue moves by about 25 minutes, still inside the 72 CU cap.

14. **FactConsolidation reader prompt replaced by the benchmark's reference prompt; FC moved after H11 (queue 15; written ~15:10 UTC,
   before any 6k/32k result under the new prompt).** The restarted fcv3 run (amendment 13) finished 6k under our own reader prompt:
   sub-EM 8-12 % single-hop and 0-1 % multi-hop in all four arms, with 87-91 % "I don't know" replies. Diagnosis (no test answers used
   to choose anything): the gold fact was in the top-20 context for 40 / 40 single-hop questions checked, so retrieval was not the
   cause; our prompt allowed an "I don't know" escape and did not say that the pool overrides real-world knowledge, which the
   counterfactual facts require. Fix: the reader now uses the MemoryAgentBench reference RAG template verbatim (`utils/templates.py`,
   `BASE_TEMPLATES['factconsolidation']['query']['rag_agent']`, with its system message) and shows facts as `<serial>. <text>`, as in the
   benchmark context. It is adopted because it is the benchmark's own protocol, not because of a score; a sanity check on the 64k split
   with questions disjoint from the 6k/32k test sets (flat store, k = 20; 30 single-hop, 15 multi-hop) gave single-hop 6.7 -> 83.3 %
   ("I don't know" 93 -> 0 %) and multi-hop 0 -> 20 % (`results/v3/fc_dev64k_promptcheck.json`). Arms, sizes, k, primary test (C2:
   DCM-Full + LLM slots vs Flat-RAG, single-hop, 6k and 32k, exact McNemar, Holm over 2) and secondary arms are unchanged. The 6k-only
   run under the old prompt is kept as `qwen_dcm_factconsolidation_v3.PROMPTv1_6k_only.json` and reported as a protocol finding, not as
   a C2 test. Expectation stated in advance: with the reference prompt the flat store already resolves conflicts when both versions are
   retrieved, so DCM's room to win at 6k is small; a null C2 is reported as such. Order: H11 (running) -> FactConsolidation -> H12 -> exp9
   -> MetaQA -> H7 -> H9 -> exp3, same cap guard (deadline about 01:29 UTC with `cap_extra_seconds`).

15. **Exp 6b: MetaQA with a non-oracle hop depth and budget-matched baselines (written ~20:40 UTC, before any Exp 6b result;
   queue 16).** Finding in the stored Exp 6 (MetaQA, seed 13): the winning arms used `hops` = the dataset's hop label, an oracle a
   deployed system does not have, and the decomposed arm's pruning budget grows with plan size (2.1x the dense arm's context on
   3-hop). With a fixed default of 2 hops, 3-hop accuracy is 29 % (dense 33 %). Fix (small, non-oracle): hops = 3 if the decomposer's
   plan has >= 3 sub-questions, else 2; dense retrieval and relation-guided retrieval without decomposition receive the SAME pruning
   budget as the HDQA arm for each question. Post hoc on the stored items this rule gives 73 % on 3-hop (93 / 100 plans have 3
   sub-questions); because the rule was derived after seeing those items, it is tested on a **fresh sample** (seed 31, n = 100 per hop,
   excluding by question text the 400 items of Exp 6 and the exp8 DEV sample). Arms: Dense RAG (budget = HDQA), No decomposition
   (hops = pred, budget = HDQA), HDQA-strict / complementary / cascade (hops = pred); `KGQA_FORMAT_RETRY=1`. **Primary:** HDQA-strict
   vs budget-matched dense, 3-hop, exact McNemar (single test). Secondary: the same on 2-hop; HDQA-strict vs no decomposition (both
   with predicted depth and equal budget) as the decomposition test on multi-hop MetaQA; depth-prediction accuracy. Output
   `qwen_exp6b_metaqa_predhops.json`. Order (queue 16): H7 (running) -> Exp 6b -> H9 -> exp3; the cap guard skips from the end (exp3
   is the most likely to be cut).
   **Outcome (recorded 23:10 UTC, file finished 22:57):** primary met: 3-hop HDQA-strict 62.0 vs budget-matched dense 42.0 %
   (26 : 6, exact p = 0.0005). Secondary: 2-hop 98.0 vs 91.0 (7 : 0, p = 0.016); strict vs no decomposition 2 : 2 (3-hop), 0 : 0 (2-hop);
   depth predicted correctly for 94 % (3-hop) / 99 % (2-hop). Exploratory: cascade 71.0, complementary 28.0 (77 % format non-compliance).

16. **External comparators on identical questions (R5-11; written 2026-12-15 ~07:15 UTC, after downloading the released files and
   before computing any accuracy or paired statistic from them).** The SubgraphRAG authors' Hugging Face release (`siqim311/SubgraphRAG`)
   contains per-question predictions on the full RoG-preprocessed WebQSP (1,628) and CWQ (3,531) test splits, the same splits and
   question ids our harness samples (`bench/data.py`): **RoG** (fine-tuned LLaMA2-7B planner + reader, `predictions_3_False`) and
   **SubgraphRAG** (trained triple retriever, top-100 triples, readers Llama-3.1-8B-Instruct and gpt-4o-mini, `scored_100`).
   *Items:* our 400 WebQSP and 400 CWQ questions (Exp 1 items 0-199 and Exp 9 held-out items 200-399, seed 13). *HDQA arms:* the
   stored Qwen3.8-27B (Q4) outputs: cascade strict -> complementary (the policy we recommend), complementary, strict.
   *Scoring:* the same `metric_defs.containment_answer` on a parsed answer list for every system (RoG: one answer per line;
   SubgraphRAG: its `ans:` lines, the format its prompt requests; HDQA: the `ANSWER:` field); secondary: gold anywhere in the raw
   output (the comparators' own "Hit" convention). Sanity check: our parse must reproduce the comparators' published full-split
   numbers within ~2 pp, otherwise the parse is fixed before any paired number is read.
   *Primary family (Holm over 6):* HDQA-cascade vs each of {RoG, SubgraphRAG + gpt-4o-mini, SubgraphRAG + Llama-3.1-8B} on each
   dataset (n = 400), exact two-sided McNemar. *Reading fixed now:* Holm p < 0.05 -> "better" / "worse"; otherwise, if the 95 %
   paired-difference CI lies inside +-5 pp -> "comparable", else "not distinguishable at n = 400". The comparison crosses readers,
   backbones and training regimes (RoG and SubgraphRAG are trained on these datasets' training splits; HDQA is training-free) and
   context sizes (SubgraphRAG gives the reader 100 triples); it is reported as "published systems as released, scored on the same
   questions with the same scorer", not as a controlled comparison.
   *Secondary (pre-specified):* evidence-supported accuracy = correct AND a gold string (SQuAD-normalised, word boundary) occurs in the
   evidence text the reader was given (RoG: its reasoning paths; SubgraphRAG: its retrieved triples in `user_query`; HDQA: the
   pruned context, `gold_in_context`); evidence size in characters. 
   *Controlled follow-up, only if compute is approved:* SubgraphRAG's released triple scores (`scored_triples/*_test.pth`) as the
   retriever with our Qwen reader and strict/complementary/cascade policies at HDQA's token budget, vs HDQA retrieval, same items;
   primary = HDQA vs SubgraphRAG retrieval under the cascade, exact McNemar, Holm over the two datasets.
   **Outcome (recorded ~07:40 UTC):** parse sanity check passed (RoG full split 86.9 / 62.8 vs published 85.7 / 62.6; SubgraphRAG +
   Llama-3.1-8B 87.1 / 57.0, its published Hit). All six primary tests read **"worse"**: HDQA-cascade vs RoG −11.0 pp WebQSP
   (26 : 70) and −14.2 pp CWQ (46 : 103); vs SubgraphRAG + gpt-4o-mini −13.0 / −10.0 pp; vs SubgraphRAG + Llama-3.1-8B −11.2 / −7.8 pp;
   Holm p <= 0.002 for all. Evidence-supported accuracy is also lower (WebQSP 72.0 vs 83.8-87.8; CWQ 42.8 vs 53.5-55.2). Deviation:
   gold-in-evidence uses the same substring definition as HDQA's stored `gold_in_context` (not a word-boundary match as written), so
   the two sides are scored identically. The controlled follow-up was not run (needs compute and a new Colab sign-in).

17. **Comprehensive comparator evaluation (written 2026-12-15 ~07:30 UTC, before any code for it ran; user approval the same morning:
   GitHub read access, new Colab sign-in, compute cap raised from 72 to 80 CU).** Official code read from the public repositories at
   pinned commits: ToG `IDEA-FinAI/ToG@7ccbb92`, RoG `RManLuo/reasoning-on-graphs@ccf8ec8`, SubgraphRAG `Graph-COM/SubgraphRAG@48eb05e`.
   **Items (n = 100 each):** WebQSP and CWQ held-out items 200-299 (seed 13; disjoint from every tuning set); MetaQA 3-hop = the
   Exp 6b items (seed 31); KGQAGen-10k = the first 100 Exp 4 items, `complete_random` regime (proof + 4,000 random distractor
   triples), question-only predicted anchors. HDQA numbers are the stored ones for exactly these items (Exp 9, Exp 6b, Exp 4
   predicted-anchor run); no HDQA arm is re-run. Scoring: `containment_answer` (WebQSP, CWQ, MetaQA), `em_set_strict` (KGQAGen), as in
   the stored HDQA runs. Every comparator sees the same subgraph and the same anchors as HDQA.
   * **C-ToG (training-free, same backbone):** ToG's algorithm (width 3, depth 3, LLM pruning of relations and entities, sufficiency
     check, answer generation; ToG's own prompts and parsing, temperatures 0.4 exploration / 0 reasoning, max 256 output tokens) with
     the Freebase SPARQL calls replaced by look-ups in the supplied subgraph, and our Qwen3.8-27B (Q4) as the LLM. Entities without a
     name (Freebase `m.` / `g.` ids) are shown as `UnName_Entity`, as in ToG.
   * **C-RoG (trained, out of distribution):** the released RoG checkpoint (`rmanluo/RoG`, LLaMA2-7B fine-tuned on WebQSP + CWQ
     Freebase paths) with RoG's planning prompt, beam 3, exact relation-path matching from the anchors (RoG's `bfs_with_rule`), and
     RoG's own reasoning prompt and model, on MetaQA 3-hop and KGQAGen (relations it was not trained on). In-distribution RoG is
     already measured (amendment 16). Secondary, our adaptation, labelled as such: each generated relation mapped to the most similar
     relation present in the subgraph (MiniLM cosine) before path matching.
   * **C-SGR (controlled retrieval, in distribution):** SubgraphRAG's released triple scores for the test splits
     (`scored_triples/*_unidir_test.pth`, its trained retriever) select triples for our Qwen reader with HDQA's strict and
     complementary prompts (cascade derived as for HDQA), (a) at HDQA's token budget for that question and (b) top-100 triples (its
     default). Same items as C-ToG for WebQSP / CWQ.
   **Primary tests (exact two-sided McNemar on paired items; reading rule of amendment 16: Holm p < 0.05 -> better / worse, else
   "comparable" if the 95 % paired CI lies within +-5 pp, else "not distinguishable at n = 100"):**
   P1 HDQA-cascade vs C-ToG on each of the four sets (Holm over 4). P2 HDQA-cascade vs C-RoG (as released) on MetaQA 3-hop and
   KGQAGen (Holm over 2). P3 HDQA retrieval vs SubgraphRAG retrieval, same reader, cascade, at HDQA's budget, WebQSP and CWQ (Holm over
   2). Secondary: HDQA-strict vs each; LLM calls and tokens per question (ToG vs HDQA); C-RoG with relation mapping; C-SGR at top-100;
   gold-in-evidence for every system. **Not run (stated now):** SubgraphRAG out of distribution (no released retriever checkpoint;
   training one does not fit the cap). **Stage order and cut rule:** C-SGR -> C-ToG (WebQSP, CWQ, MetaQA, KGQAGen) -> C-RoG; the cap
   guard (80 CU, floor 91.93) skips what does not fit, from the end; skipped parts are reported as not run.

17a. **Comparator run: smoke-test findings, fixes and stage order (written 2026-12-15 08:35 UTC, before any of the 100 test items of
   amendment 17 ran; every smoke test used items after the test items, `--offset 150`, and wrote to a separate directory).** (i) Port
   bug fixed: the parallel ToG workers shared one object whose `index()` held the current item's graph, so items overwrote each other's
   adjacency (smoke runs stopped at depth 1 with no candidates); one ToG instance per item now. ToG's relation pruning was checked on raw
   output (Qwen follows ToG's `{relation (Score: x)}` format; relations match the subgraph exactly). (ii) RoG's tokenizer failed to load
   under the VM's transformers 5.24 (protobuf runtime older than the SentencePiece gencode); upgrading protobuf fixed it, and the token ids
   equal SentencePiece's. RoG weights load from safetensors only. (iii) Server throughput: the Qwen llama-server runs with 8 slots
   sharing the same 32k unified KV pool (was 4 slots x 8k), 8 workers; this changes speed only (greedy reader calls, same prompts).
   (iv) Two behaviours kept because they are the original systems' own: ToG removes the reverse of the relation just traversed (so
   "films that share a director with X" cannot go back along `directed_by`), and RoG's undirected `nx.Graph` keeps one relation per node
   pair (a writer-director loses one of the two edges). Both are reported as properties of the baselines, not fixed. (v) Measured costs
   (smoke, 8 workers): ToG about 31 s of wall time per item (about 45-50 min per set of 100), RoG about 5-30 s per item, C-SGR about
   10 min per set. The remaining budget at 08:33 UTC is 8.91 CU (balance 100.84, floor 91.93), about 3.2 h, which does not cover all
   six stages (about 4 h). **Stage order is therefore set by primary tests per CU, before any test result: C-SGR (P3, two tests) ->
   C-RoG (P2, two tests) -> C-ToG on WebQSP, CWQ, MetaQA 3-hop, KGQAGen (P1, one test per set, pre-registered set order).** Expected:
   C-ToG KGQAGen (and possibly MetaQA 3-hop) does not fit and is reported as not run; P1's Holm family is then the ToG sets that ran
   (stated now, so the family size is not chosen after seeing results). ToG and RoG write a checkpoint every 10 items; a stage cut by the
   cap is reported as partial and is not used for a primary test.

17b. **Compute cap raised from 80 to 87 CU (user approval 2026-12-15 ~09:30 UTC, verbatim "yes, raise the cap to 87 CU"; asked after the
   C-SGR stage, before any ToG or RoG test result).** Global balance floor 84.93 (= 171.13 - 87 + 0.8); the queue's deadline is extended
   by 9,097 s through `/content/cap_extra_seconds` (7 CU at 2.77 CU/h). Expected effect: C-ToG on CWQ, MetaQA 3-hop and KGQAGen now fit
   after C-ToG WebQSP, so P1 is expected to have its pre-registered family of four. Stage order, items, prompts and tests are unchanged.

17c. **C-ToG on KGQAGen was invalid; corrected port written (2026-12-15 ~12:10 UTC, after queue 17 finished).** Queue 17 ran all six stages
   (FINAL DONE 11:57 UTC; VM stopped; 79.6 CU used in total of 87). The C-ToG KGQAGen run stopped at depth 1 with no candidates on
   **all 100 items** (gold in evidence 0 %, accuracy 18 %, every answer from the parametric fallback). Cause, found by inspecting the run:
   KGQAGen relations are Wikidata labels with property ids ("occupation (P106)"), and ToG's relation parser
   `{\s*(?P<relation>[^()]+)\s+\(Score: ...)}` cannot match a relation containing parentheses, so no relation was ever selected. This is
   a fault of our port, not of ToG: ToG has a separate Wikidata mode (`main_wiki.py`, `wiki_func.py`) that shows plain relation labels
   in a numbered list with the `_wiki` prompts and maps the chosen labels back (`transform_relation`), and amendment 17 should have
   specified it for KGQAGen. The run is therefore **not used for any test** and is kept, renamed, as
   `cmp_tog_kgqagen_INVALID_freebase_mode.json`. `ToGWiki` (in `bench/colab_comparators.py`) ports the Wikidata mode: plain labels
   (property ids stripped) in ToG's numbered wiki relation prompt, `transform_relation` mapping back to the subgraph's relations, entity
   labels without QIDs, ToG's wiki entity-scoring, sufficiency and answer prompts, and its all-zero-score fallback; the search loop, width,
   depth, temperatures and parsing are unchanged. P1's Holm family stays the pre-registered four; until a valid KGQAGen run exists it enters
   as p = 1 (conservative). A re-run of C-ToG KGQAGen with `ToGWiki` (same 100 items, about 25-35 min, about 1.5 CU, within the 87 CU cap)
   needs a new Colab sign-in and is done only with the user's approval; if it is not run, P1 on KGQAGen is reported as not run. **Approved
   2026-12-15 ~12:35 UTC (verbatim "yes, re-run ToG on KGQAGen").** Procedure fixed before it runs: a 4-item smoke test on items after the
   test items (`--offset 150`) must show retrieved evidence on at least 2 of 4 items, otherwise the run is aborted and reported; then the
   same 100 KGQAGen items, `em_set_strict`, 8 workers, same server settings as queue 17. The result replaces p = 1 in P1's Holm family of four.
   **Outcome of the re-run (13:28-14:00 UTC, 2.2 CU; total 81.8 of 87 CU; `cmp_tog_kgqagen.json`).** Smoke 4 / 4 with evidence; 100 items,
   0 LLM errors, ToG stopped with an answer at depth 1-2 on 87 items. ToG 81 vs HDQA-cascade 86 (7 : 2, CI [0, +11]), Holm p = .54:
   **not distinguishable at n = 100**; gold in evidence 89 vs 99 %; 5.6 vs 2.0 LLM calls per question. P1 final (Holm over 4): WebQSP .57,
   CWQ .57, KGQAGen .54 not distinguishable; MetaQA 3-hop .0013 better.
   Other sets are unaffected: WebQSP, CWQ (Freebase) and MetaQA (plain relation names) contain no parenthesised relations, and their runs
   parsed relations normally (checked: a depth-1 stop without usable candidates on 4, 3 and 8 of 100 items respectively).
   **Outcome of amendment 17 (recorded 2026-12-15 ~12:30 UTC; `v3_comparators_summary.json`).** P3 (HDQA vs SubgraphRAG retrieval, same
   reader, HDQA budget): **worse** on WebQSP (75 vs 94, 0:19, Holm p < .0001) and CWQ (45 vs 59, 2:16, Holm p = .001). P2 (vs RoG as
   released): **better** on MetaQA 3-hop (71 vs 32, 45:6, Holm p < 1e-7) and KGQAGen (86 vs 11, 75:0, Holm p < 1e-21). P1 (vs ToG, Holm
   over 4 with KGQAGen as p = 1): WebQSP 75 vs 80 and CWQ 45 vs 39 **not distinguishable at n = 100**; MetaQA 3-hop 71 vs 51 **better**
   (25:5, Holm p = .0013); KGQAGen not validly run in queue 17, re-run below (17c): **not distinguishable** (86 vs 81). Secondary: HDQA 2.2-3.4 LLM calls per question vs ToG 6.9-11.8; gold in
   evidence higher than ToG on every set and lower than SubgraphRAG on both; RoG with relation mapping 32 / 33 %; SubgraphRAG top-100
   95 / 54 (cascade).

**Post-hoc analysis after amendment 17 (2026-12-15, no compute; labelled exploratory).** `bench/analyze_efficiency.py` profiles cost (calls, input / output / total tokens, cost per correct answer, worst case) and answer quality (Hits@1, entity-set F1 under strict and lenient matching, wrong-answer rate, grounded accuracy, selective precision) from the stored per-item outputs of queue 17 and the HDQA runs it was compared with. Not pre-registered and outside the P1-P3 families; P1-P3 verdicts unchanged. HDQA's unmetered decomposition call (Exp 9, plan = 1) is imputed at an upper bound. Results and the claims they do and do not support: `EXTERNAL_COMPARATORS.md`, post-hoc profile; matrix W20.

## Ledger / stop rules
Second GPU never allocated. Overall compute cap 72 CU (raised from 54 to 66 and then to 72 on 2026-12-14 at the user's request; amendments 10 and 12), global balance floor 99.93; raised to 80 CU (floor 91.93) on 2026-12-15 at the user's request for amendment 17, then to 87 CU (floor 84.93) the same morning (amendment 17b). Queue 17 used 11.52 CU (balance 103.03 -> 91.51) and the ToG KGQAGen re-run 2.22 CU (-> 89.29); total 81.8 CU of 87. Stage order (queue 15, amendments 11 and 14): exp8 (done) -> RAW-RAG-lite (done) -> joint (done) -> H11 blind overlay -> FactConsolidation v3 (reference prompt) -> H12 real overlay -> exp9 -> MetaQA -> DCM ablation -> Exp 6b (amendment 15) -> counterfactual -> exp3 (stages that do not fit before the cap deadline are skipped by the queue itself).
Cut stages are reported as not run.

**Final ledger (2026-12-15 ~01:05 UTC).** Queue 16 printed FINAL DONE at 00:58:50 VM time; the watcher stopped the VM (`colab usage`: 0 active assignments, rate 0.00/h). Compute: balance 171.13 -> 103.03 CU, i.e. **68.1 of the 72 CU cap** (floor 99.93 never reached). Every queued stage ran (exp8, RAW-RAG-lite, joint H8, H11, FactConsolidation C2, H12, exp9 H6, MetaQA Exp 6, H7, Exp 6b, H9, exp3); **not run:** exp2 re-run and blindhist (blindhist replaced by H11, amendment 11; exp2 never fit the cap). OpenAI: used only for the gpt-6-luna judge, the luna-authored sets and the joint-task conversations under the $4 cap; the key is injected by the proxy, so spend is not metered here (the dashboard has the exact figure).
Deviations from the original plan, all recorded before the affected results: amendments 10-15 (cap 54 -> 66 -> 72 CU at the user's request; read-path fix H11/H12 and format repair; FactConsolidation reference prompt after a protocol defect found on disjoint dev items; queue order; Exp 6b non-oracle MetaQA re-test). Incident: a smoke-test environment variable (`FC_MAXQ=2`) leaked into the first FactConsolidation v3 run through the persistent Colab kernel; the run was killed, kept as `..._INVALID_maxq2.json`, and re-run with the variable unset (amendment 13). Post-hoc analyses added after a result are labelled as such (H9 parsed-only sensitivity; MetaQA depth rule, re-tested on fresh items in Exp 6b).
