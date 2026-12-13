# R1 Response-Sufficiency Audit (IP&M Major Revision)

**Scope.** For every Reviewer #2 / #4 / #5 comment: is the planned response *supported by what is actually in this repo* (code, raw per-question results, evaluation breadth)? Numbers below were **re-derived from the raw per-question JSONs** by `bench/audit_revision_claims.py` (stdlib only, zero API cost), not copied from `REVISION_RESULTS_SUMMARY.md`.

**Legend.** ✅ supported · 🟡 partly supported / needs a fix before it can be cited · 🔴 not supported as run, or at risk of being attacked in round 2 · ⚪ manuscript/response-letter text — cannot be verified (**no `.tex`, `.bib` or response letter exists in this repo**; `Overleaf/` holds only thesis PDFs and research notes).

---

## 0. Bottom line

The revision package is **strong on breadth** (3 backbones, 5-stage error decomposition, diagnostics, independent DCM judge) and the headline accuracies recompute exactly. But **five findings would not survive a careful round-2 reading** and two summary-doc claims are not what the raw files say. None needs a redesign; all are fixable with local zero-cost edits plus a few Colab re-runs.

| # | Finding | Severity | Status |
|---|---|---|---|
| F1 | **CoT comparator is invalid as run.** `max_tokens=256` truncated 25–37 % of CoT outputs before the `ANSWER:` line, *and* `parse_answer` falls back to the whole text, so 11–18 CoT "hits" come from rambling output matching the gold string by containment. CoT accuracy is simultaneously handicapped and inflated. | 🔴 | code fixed (`max_tok=1024`, `format_ok`/`hit_fmt` fields); **re-run needed** |
| F2 | **KGQAGen oracle-anchor leakage.** `bench/data.py:91` sets anchors = *subjects of the gold proof* (incl. bridge entities); only the relation-guided arms use anchors, dense RAG gets none. Strict context-recall is 100 % on KGQAGen vs ~77 % on WebQSP with true topic entities. The headline "HDQA 95.2 vs dense 79.4 on KGQAGen-retrieval" (`results/tables.md`) and Exp 4's +7–11 pp are confounded. | 🔴 | control added (`--kgqagen-anchors predicted`); **re-run needed** |
| F3 | **Provenance summary mis-states a metric.** Summary says `parametric` = "95.7 % avoided false graph claim". The audit file's own `source_valid` for `parametric` is **34.8 % (8/23)**; 14/23 had PARTIAL graph entailment. 95.7 % is just `1 − %FULL`. Also n = 88 (file says 90), auditor is gpt-6-luna (same vendor as the gpt-5.4-nano generator), no human check. | 🔴 | doc to be corrected; human sheet generated |
| F4 | **DCM conflict P/R = 100/100 is an artifact of template-matched regexes.** The consolidation benchmark is hand-templated (20 entities × fixed sentences) and the router's slot regexes (`lives in`, `moved to`, `works at`, `joined`) match exactly those templates. *(Correction, verified locally by CPU re-run: the gold `attribute` label is passed to the write path (`colab_qwen_dcm.py:212,717`) but stripping it changes nothing — 60/60 TP, 0 FP either way — so the result is template alignment, not label leakage.)* Coexisting-fact negatives are all affirmative so 0 % false-forgetting is trivial. **On a blind benchmark** (40 entities, 5 paraphrases per event, no labels, 200 hard negatives; `bench/colab_qwen_dcm.py::_build_blind_consolidation_benchmark`) the same write path gets **conflict precision 55.8 %, recall 24.2 %** (29/120 updates caught; 23 hard negatives wrongly retired, all of them "works at X on a short consulting contract"; 0/40 reversals of the form "stopped caring about X"). On real data supersession barely fires (LoCoMo 103/5,882 = 1.8 %; LongMemEval 25/1,829 = 1.4 %), vs the 35–41 % compaction in manuscript Table 15. | 🔴 | **new blind benchmark + real-data runs needed** |
| F5 | **All new Qwen experiments are under-powered** (n = 60–100; plan said 150–200). Of 18 shipped-vs-alternative comparisons in Exp 2/3, **none** is significant (all p ≥ 0.125). They can support "no evidence higher bounds help", not "shipped setting is validated". | 🟡 | scale-up run |

---

## 1. Point-by-point verdicts

### Reviewer #2 — Major

| # | Verdict | Evidence in repo | What is missing / must change |
|---|---|---|---|
| **1** Single backbone | 🟡 | gpt-6-luna n=150 and Qwen3.8-27B n=100 on WebQSP+CWQ. **Strict→Complementary replicates on all three backbones** (luna +15.3 / +42.7 pp; Qwen +14 / +14 pp; paired p ≤ 0.0022). | (a) "Strict < no-retrieval" **does not replicate on Qwen** (strict vs IO: 73 vs 68, p = 0.49 WebQSP; 39 vs 35, p = 0.62 CWQ); it replicates on luna-CWQ only (33.3 vs 61.3, p < 1e-4) → keep that claim explicitly backbone-conditional. (b) Qwen-CWQ complementary 53 % includes 6 hits from outputs with no `ANSWER:` line → **47 % format-strict** (gain over strict is +9, not +14). (c) luna is OpenAI like nano: call it "different tier/generation", reserve "cross-family" for Qwen. (d) Qwen was served Q4_K_M, thinking disabled — disclose. |
| **2** Filtering / entity linking | 🟡 | Exclusion audit: 0 of 1,628 / 3,531 / 1,079 excluded by any criterion; anchors match 100 %. Exp 3 has drop-20/40 % and "predicted open anchors". | **Linker is not open-domain**: it links against nodes of the benchmark-supplied subgraph (built around the gold entities), and had a `nodes[:1500]` truncation (fixed). With zero anchors `typed_retrieve` returns the first 800 edges in insertion order (undocumented fallback → graceful degradation by design). No anchor-drop effect is significant (all p ≥ 0.22, n = 60). Stored Exp 3 lacks retrieval stats (`avg_retrieved = 0`, `gold_recall_retrieved = None`; fixed in code). State the estimand: *random 1,000-item sample (seed 13) of the full, unfiltered test split*. |
| **3** hops / max_rel | 🟡 | Exp 2: accuracy, tokens, latency, evidence size for (2,12) vs (2,20), (3,12), (4,12). | n = 60, all p ≥ 0.125. Useful mechanistic result: WebQSP **pruned-context recall is 76.7 % in all four settings** while retrieved recall rises 76.7 → 91.7 % → the budget/pruner, not traversal, is the binding constraint. Latency is from a local Colab LLM, not comparable to API latency. Needs n ≥ 200. |
| **4** KGQAGen stress | 🔴 | Exp 4: complete / 75 % / 50 % proof and hard distractors, n = 80. | See **F2**. Also: "hard" distractors are other questions' triples → disconnected from the anchors, so anchored traversal ignores them structurally; they do **not** test near-duplicate/contradictory facts about the *same* entity, which the reviewer asked for. Reportable honest finding: at 50 % proof, **complementary is 18.7 pp below strict** (53.8 vs 72.5 set-EM, p = 0.0015). 4 regimes uncorrected at n = 80. |
| **5** Lost-case decomposition | ✅ | Verified 185/714 and 267/455; stage counts, residual complementary losses (47/89 with declared sources), and (v) wrong-answer override with sub-stages all in `revision_diagnostics.json`. | Present as a **stage × outcome matrix** (the data exist in `override_substage_counts`: e.g. 28/63 WebQSP overrides had gold *in context*). Stage (iv) uses gold-string containment in context, i.e. "string present", not "supporting evidence present" — say so. Text items (KGQAGen Gained gap, mitigates-not-eliminates, Table 9↔10) are ⚪. |
| **6** Provenance | 🔴 | 88 LLM-audited items; entailment + source-validity per declared source. | See **F3**. Reviewer asked for a *manually checked* sample or narrowed claims. Blind human sheet generated (`results/provenance_human_annotation_sheet.csv`) but needs the retrieved triples attached (stored file keeps only `n_context_triples`) and 2 annotators. Until then restrict claims to "citation-index resolution + self-reported source, LLM-audited". `graph` label: only 75.7 % fully entailed (CWQ 60 %). |
| **7** DCM write path | 🟡 | `classify_utterance` (regex router: 8 attribute slots, polarity→cylinder, cue-regex→layer) and `Canonicalizer` thresholds are implemented. | Design points a reviewer will probe: neutral facts go to the **"preference" cylinder by default** (cylinder = polarity); slot regexes mirror the benchmark templates; on real conversations the update path is rarely exercised (F4). LongMemEval single-session-preference is still weak (F1 11.65). Worked example + spec text ⚪. |
| **8** Independent judge | 🟡 | Qwen outputs re-judged by gpt-6-luna: LoCoMo κ = 0.932 / 97.2 % agree; LongMemEval κ = 0.889 / 94.4 %. | (a) The **paper's headline figures (gpt-5.4-nano reader+judge, LongMemEval 69.2) were not re-judged** — the audit is on Qwen outputs. (b) No human annotation (plan promised one). (c) `single-session-preference`: Δ = +15 pp, κ = 0.39 (n = 20) — report it. (d) Judge returned `0` (= INCORRECT) on API failure — **fixed** (excluded + logged). (e) Use LongMemEval's official type-specific judge prompts, and lead with token-F1/EM. (f) LoCoMo adversarial (n = 60) is self-judged only. |
| **9** Consolidation measurement | 🔴 | 4-arm ablation (Flat / Dedup / Supersession / Full) reports active vs total entries, KB, tokens, conflict P/R, false-forgetting, historical recovery. Unit clarification (active vs stored vs tokens) is done. | See **F4** (blind benchmark: P 55.8 % / R 24.2 %). Also: Flat-RAG gets 100 % on everything at k = 12; the only accuracy gap is multi-hop at k = 3 (0 → 100 %), a top-3 budget artifact. Honest framing = *efficiency* (−54.6 % KB, −71.7 % active tokens), not accuracy. Per-task n = 20–40 (1 item = 2.5–5 pp). Docstring says 400 writes / 120 QA; code produces 415 / 100. Source of manuscript Table 15 (35–41 %) must be reconciled with 2.7 % (LoCoMo) / 8.7 % (LongMemEval) active reduction. |
| **10** Novelty | ⚪ | Evidence supports re-scoping to "empirical study of write-time canonicalization". | Intro/Conclusion text. |

### Reviewer #2 — Minor

| # | Verdict | Note |
|---|---|---|
| 1 variance | ✅ | 3 repeat runs + 3 seeds, n = 150 CWQ: SD 0.38–0.77 pp (strict/comp), flip rates 8.7–14.7 %. |
| 2 API failures | ✅ | 0 empty predictions with `output_tokens == 0` across all runs. Caveat: "empty with tokens > 0" is treated as genuine abstention (includes malformed output). |
| 3 HDQA↔DCM integration | 🟡 | `hybrid/` wires a KG agent and a memory agent (scholarly domain) but has **no quantitative joint evaluation**; scope statement ⚪. |
| 4, 6, 7, 8 | ⚪ | Cross-refs, Table 8 order, Table 9→8 transition, language — manuscript only. |
| 5 pruning diagnosis | ✅ | When pruning hurts, gold dropped on 41.2 % (WebQSP) / 10.3 % (CWQ); 78 % / 81 % of kept triples have cross-encoder score < 0. Gold-string-based (same caveat as #5). |

### Reviewer #4

| Item | Verdict | Note |
|---|---|---|
| Maj 1 coherence of HDQA+DCM | 🟡 | Only a scope statement is possible today; optional small joint demo (below). |
| Maj 2 novelty / rigor of "typed" retrieval | 🟡 | Code docstring already says "relation-guided entity-anchored"; rename + formal traversal text ⚪. Exp 2 supplies the budget evidence (see R2-3). |
| Maj 3 selective forgetting, single model/run | 🔴 | Rests on F4. |
| Spec 1 rename | ⚪ | |
| Spec 2 conflict accuracy / history recovery | 🔴 | Metrics exist but circular (F4). |
| Spec 3 conflict mechanism detail | 🟡 | Code is explicit (same-slot, or opposite polarity with subject-token overlap ≥ 0.60); needs write-up and a non-circular test. |
| Spec 4 `1.3×` token heuristic | ✅ | `tiktoken` calibration: ratio 0.914 / 0.930 / 0.555 (KGQAGen, QID subwords). |
| Spec 5 latency protocol | ✅ | 94.3 % of KGQAGen-SP dense and 99.2 % of KGQAGen-ret IO latencies are cache replays. |
| Spec 6, 7 | ⚪ | |

### Reviewer #5

| Item | Verdict | Note |
|---|---|---|
| 1–3, 9 framing / related work / contributions / separation | ⚪ | |
| **4** CoT vs decomposition | 🔴 | **F1.** Additionally decomposition is nearly a no-op on WebQSP (97/100 items yield one sub-question; mean 1.03) and on CWQ the CoT arms are not worse than HDQA-strict (41 / 39 vs 39). No pairwise difference vs CoT/dense/no-decomp is significant at n = 100 (p = 0.07–1.0). HDQA also costs 2 LLM calls vs 1. |
| 5 exponential growth | 🟡 | Exp 2 gives retrieved counts (75 → 498 triples) and the pruner-bound finding; complexity argument ⚪. |
| 6 pretrained cross-encoder | ✅ | `hyperparameter_audit.md`: used unmodified. State in §4.5. |
| 7 Wikidata IDs | 🟡 | Only the token-calibration side is evidenced; label+QID linearization needs a documented description and the "normalise trailing IDs" convention (`results/tables.md`). |
| 8 self-reported SOURCE | ✅ | Strong evidence: Qwen-CWQ omits `SOURCE:` on 34 % of complementary outputs (0 % on OpenAI models); LLM-audited label validity in F3. |
| 10 circularity of sufficiency judgment | 🟡 | Empirical hooks exist (stage iv/v, graph- vs parametric-declared accuracy 88.8/86.4 vs 75.0/26.7); needs explicit discussion. |
| **11** external comparators | 🔴 | Only the (invalid) CoT arm and *published* ToG/StructGPT/RoG numbers (`bench/leaderboard.py`, non-equivalent). No re-implemented baseline on the same backbone/subset. |
| 12 | — | Acknowledge. |
| Minor 1–3 | ⚪ | |

---

## 2. Additional validity risks not raised by reviewers (fix before they are)

1. **Metric convention spread.** `results/tables.md`: WebQSP HDQA 69.3 (containment) vs 47.4 (`em_set_strict`); complementary 86.2 vs 49.2. This spread exceeds most reported effects — keep every cross-system table labeled (already R2-Min-4).
2. **`parse_answer` whole-text fallback** affects every arm whenever a model ignores the format (Qwen: IO 14 %, complementary-CWQ 33 %, CoT 20–31 % non-compliant). Report `acc_format_strict` beside `acc` (field now emitted).
3. **Serving provenance inconsistent:** `colab_qwen_kgqa.py` header says vLLM/BF16; summary says `llama-server` Q4_K_M GGUF with `--reasoning-budget 0`; code sets `enable_thinking=False`. Pick one and document it.
4. **Single decoding/seed** for all Qwen runs (greedy). Add a 3-run repeat on a 100-item slice.

---

## 3. Code changes made in this audit (zero-cost; no results altered)

| File | Change |
|---|---|
| `bench/colab_qwen_kgqa.py` | CoT `max_tokens` 256 → 1024; every record now carries `format_ok` + `hit_fmt`; summaries add `acc_format_strict`, `format_noncompliance_pct`; Exp 3 records `n_retrieved`/`gold_in_retrieved`/`context_tokens`; open linker no longer truncated to 1,500 nodes; Exp 4 gains `--kgqagen-anchors {oracle,predicted}` (default `oracle` = shipped behaviour; `predicted` writes `qwen_exp4_kgqagen_stress_predicted_anchors.json`). |
| `bench/judge_dcm_with_luna.py` | API failures return `None`, are logged and excluded (previously silently scored INCORRECT). |
| `bench/audit_revision_claims.py` *(new)* | Reproduces every number in this report; `--sheet` writes the blind provenance annotation CSV + key. |
| `results/provenance_human_annotation_{sheet.csv,key.json}` *(new)* | 88 shuffled items, no declared-source/auditor columns. **Still needs retrieved triples per item.** |

---

## 4. Work still needed, in priority order

Wall-clock figures are scaled from the stored `elapsed_s` of the n = 100 runs (WebQSP/CWQ exp1 ≈ 35–39 min each, exp4 ≈ 27 min at n = 80); actual cost depends on GPU. Check `colab usage` first (172.4 CU available at last check).

| P | Run | Closes | Est. |
|---|---|---|---|
| P0 | **Re-run Exp 1/5 with fixed CoT**, n = 300 per dataset, report strict-format accuracy and paired tests; add token/LLM-call cost columns | R5-4, R5-11, R2-1 | ~2–3 GPU-h |
| P0 | **Exp 4 with `--kgqagen-anchors predicted`**, n = 200; add *anchor-attached* hard distractors (contradicting / near-duplicate facts on the same entity) | R2-4, F2 | ~1.5 GPU-h (+small code) |
| P0 | **DCM on real data:** paired Flat-RAG vs DCM on LoCoMo + LongMemEval-S (same Qwen reader), and a *blind* consolidation set (LLM-paraphrased utterances, **no** `attribute` labels, hard negatives incl. negated coexisting facts, ≥ 100 items/task) | R2-9, R4-Maj3, Spec 2–3 | ~2 GPU-h (+ generator script) |
| P0 | Human annotation of the 88-item provenance sheet (2 annotators, κ vs luna); fix summary table; restrict claims otherwise | R2-6 | manual |
| P1 | Scale Exp 2/3 to n ≥ 200; entity linker over a *larger* label index (all subgraph labels in the benchmark + confusable distractors); report anchor P/R and loss with CIs | R2-2, R2-3 | ~2 GPU-h |
| P1 | Re-judge the *original* gpt-5.4-nano DCM predictions (if still saved) with an independent judge + official LongMemEval prompts | R2-8 | API only |
| P2 | One re-implemented external baseline on the same backbone/subset (ToG-style beam search over the supplied subgraph) | R5-11 | ~half-day code + 1 GPU-h |
| P2 | Optional joint HDQA+DCM demo (memory-conditioned KGQA over a user-preference stream) | R4-Maj1 | design first |

**Method advances the data suggest testing (cheap):**
(i) *Strict-then-fallback cascade* — answer strictly; only when strict abstains, call the complementary prompt and tag provenance accordingly. 65.9 % (WebQSP) / 87.6 % (CWQ) of strict losses are abstentions, so a cascade should recover most while preserving graph provenance where evidence exists.
(ii) *Bridge-preserving pruner* — when pruning hurts, the gold string usually survives (56–88 %) but bridge/CVT triples are displaced and 78–81 % of kept triples score below 0 on the cross-encoder; reserve budget for 1-hop neighbours of kept triples instead of pure score-ranked filling.
(iii) *LLM-based slot extraction* in place of the 8 regexes in the DCM write path, with the blind set above as the test.

---

## 5. Reproduce

```bash
python3 -I bench/audit_revision_claims.py          # all numbers quoted here
python3 -I bench/audit_revision_claims.py --sheet  # + blind provenance annotation sheet
```
