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

## H10. RAW-RAG-lite vs flat memory and DCM on real conversations (exploratory; `bench/v3/rawrag_lite.py`)
Added 2026-12-14 ~11:20 UTC, before any RAW-RAG-lite result exists; motivated by the external review's claim that raw history + dense
retrieval + cross-encoder rerank is the baseline that compacted memories fail to beat. The arm is the stored flat arm with ONE change:
60 dense candidates are re-ranked by `cross-encoder/ms-marco-MiniLM-L-6-v2` and the top 20 are kept (same encoder, reader prompt, top_k,
self-judge, items and order as `results/v2/qwen_dcm_locomo.json` n = 407 incl. 100 adversarial, and `qwen_dcm_longmemeval.json` n = 144).
* Outcomes: self-judge accuracy and token-F1 on answerable items, adversarial abstention, per category / question type.
* Tests (no confirmatory claim, uncorrected): exact McNemar RAW-RAG-lite vs flat and vs DCM; conversation-level cluster bootstrap on LoCoMo.
* Reading: if RAW-RAG-lite > DCM the paper must say that write-time compaction is not what carries LoCoMo/LongMemEval accuracy; if
  RAW-RAG-lite <= DCM the baseline is reported as matched, not as a win (the stored comparison is already a null).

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

## Ledger / stop rules
Second GPU capped at 14 CU extra (overall cap 54 CU, global balance floor 117.93). Stage order (queue 10): blindlearned -> exp8 -> joint -> counterfactual -> RAW-RAG-lite -> exp9 -> DCM ablation -> MetaQA -> FactConsolidation -> exp3 -> blindhist -> exp2.
Cut stages are reported as not run.
