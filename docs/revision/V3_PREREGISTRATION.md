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

## Ledger / stop rules
Second GPU capped at 14 CU extra (overall cap 54 CU, global balance floor 117.9). Stage order exp8 -> joint -> exp9 -> DCM ablation.
Cut stages are reported as not run.
