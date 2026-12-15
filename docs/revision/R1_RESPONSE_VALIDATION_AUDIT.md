# R1 Response-Sufficiency Audit (IP&M Major Revision)

**Scope.** For every Reviewer #2 / #4 / #5 comment: is the planned response *supported by what is actually in this repo* (code, raw per-question results, evaluation breadth)? Numbers below were **re-derived from the raw per-question JSONs** by `bench/audit_revision_claims.py` (stdlib only, zero API cost), not copied from `REVISION_RESULTS_SUMMARY.md`.

**Legend.** ✅ supported · 🟡 partly supported / needs a fix before it can be cited · 🔴 not supported as run, or at risk of being attacked in round 2 · ⚪ manuscript/response-letter text — cannot be verified (**no `.tex`, `.bib` or response letter exists in this repo**; `Overleaf/` holds only thesis PDFs and research notes).

---

## 0. Bottom line

The revision package is **strong on breadth** (3 backbones, 5-stage error decomposition, diagnostics, independent DCM judge) and the headline accuracies recompute exactly. But **five findings would not survive a careful round-2 reading** and two summary-doc claims are not what the raw files say. None needs a redesign; all are fixable with local zero-cost edits plus a few Colab re-runs.

| # | Finding | Severity | Status |
|---|---|---|---|
| F1 | **CoT comparator is invalid as run.** `max_tokens=256` truncated 25–37 % of CoT outputs before the `ANSWER:` line, *and* `parse_answer` falls back to the whole text, so 11–18 CoT "hits" come from rambling output matching the gold string by containment. CoT accuracy is simultaneously handicapped and inflated. | 🔴 | code fixed; **re-run done (n = 200, §6.1)** — CoT deficit holds under a fair budget |
| F2 | **KGQAGen oracle-anchor leakage.** `bench/data.py:91` sets anchors = *subjects of the gold proof* (incl. bridge entities); only the relation-guided arms use anchors, dense RAG gets none. Strict context-recall is 100 % on KGQAGen vs ~77 % on WebQSP with true topic entities. The headline "HDQA 95.2 vs dense 79.4 on KGQAGen-retrieval" (`results/tables.md`) and Exp 4's +7–11 pp are confounded. | 🔴 | control added; **re-run in progress (§6.4)** |
| F3 | **Provenance summary mis-states a metric.** Summary says `parametric` = "95.7 % avoided false graph claim". The audit file's own `source_valid` for `parametric` is **34.8 % (8/23)**; 14/23 had PARTIAL graph entailment. 95.7 % is just `1 − %FULL`. Also n = 88 (file says 90), auditor is gpt-6-luna (same vendor as the gpt-5.4-nano generator), no human check. | 🔴 | **summary table corrected** (`REVISION_RESULTS_SUMMARY.md`, Table 3 note); human sheet generated, annotation pending |
| F4 | **DCM conflict P/R = 100/100 is an artifact of template-matched regexes.** The consolidation benchmark is hand-templated (20 entities × fixed sentences) and the router's slot regexes (`lives in`, `moved to`, `works at`, `joined`) match exactly those templates. *(Correction, verified locally by CPU re-run: the gold `attribute` label is passed to the write path (`colab_qwen_dcm.py:212,717`) but stripping it changes nothing — 60/60 TP, 0 FP either way — so the result is template alignment, not label leakage.)* Coexisting-fact negatives are all affirmative so 0 % false-forgetting is trivial. **On a blind benchmark** (40 entities, 5 paraphrases per event, no labels, 200 hard negatives; `bench/colab_qwen_dcm.py::_build_blind_consolidation_benchmark`) the same write path gets **conflict precision 55.8 %, recall 24.2 %** (29/120 updates caught; 23 hard negatives wrongly retired, all of them "works at X on a short consulting contract"; 0/40 reversals of the form "stopped caring about X"). On real data supersession barely fires (LoCoMo 104/5,882 = 1.8 % (`store_stats_aggregate.total_inactive_superseded`; 80 superseding writes); LongMemEval 25/1,829 = 1.4 %), vs the 35–41 % compaction in manuscript Table 15. | 🔴 | **blind benchmark + real-data runs done (§6.2–6.3)**; claim must be rewritten |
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

---

## 6. v2 re-run results (Colab L4, Qwen3.8-27B Q4_K_M via llama.cpp, thinking off, greedy)

Raw files: `results/v2/*.json`; every table below is regenerated by `python3 -I bench/analyze_v2_results.py` (stdlib, exact McNemar). Provenance of the runs: `bench/colab_run_audit_suite.sh` (+ `bench/colab_run_extra_benchmarks.sh`). Scoring: containment = shipped metric; *format-strict* counts outputs without an `ANSWER:` line as misses. All "Qwen self-judge" numbers are **not** independent (same model grades itself); an independent gpt-6-luna re-judge of the DCM outputs is a separate step (see §6.7).

### 6.1 Exp 1/5 with a fair CoT comparator (F1) — n = 200 per dataset

| Arm | WebQSP acc / fmt-strict | CWQ acc / fmt-strict |
|---|---:|---:|
| IO (no-KG) | 69.0 / 66.5 | 34.0 / 31.5 |
| Dense RAG (matched budget) | 61.0 / 61.0 | 32.0 / 32.0 |
| No decomposition | 70.0 / 70.0 | 30.5 / 30.5 |
| **HDQA-strict** | **72.0 / 72.0** | **34.0 / 34.0** |
| HDQA-complementary | 82.0 / 81.5 | 48.5 / **42.5** (32.5 % non-compliant) |
| CoT + Dense RAG (1,024 tok) | 59.5 / 59.0 | 28.5 / 25.0 |
| CoT + Relation-Guided (1,024 tok) | 67.0 / 66.5 | 27.5 / 26.5 |

Paired exact McNemar (a-only / b-only, p):

| Comparison | WebQSP | CWQ |
|---|---|---|
| strict vs CoT + Relation-Guided | 14/4, p = 0.031 | 23/10, p = 0.035 |
| strict vs CoT + Dense | 44/19, p = 0.002 | 23/12, p = 0.090 |
| strict vs Dense RAG | 40/18, p = 0.005 | 19/15, p = 0.61 |
| strict vs No decomposition | 6/2, p = 0.29 | 13/6, p = 0.17 |
| strict vs IO (no-KG) | 35/29, p = 0.53 | 35/35, p = 1.0 |
| complementary vs strict | 22/2, p < 1e-4 | 34/5, p < 1e-4 |
| complementary vs IO | 41/15, p = 0.0007 | 44/15, p = 0.0002 |

**Verdict updates.** (a) F1 is closed: with a 1,024-token budget the CoT arms are *not* a straw man (non-compliance 0.5–5 %), and **HDQA-strict still beats CoT + relation-guided retrieval (p ≈ 0.03 on both datasets, also under format-strict scoring)** — R5-Maj-4 can be answered with this. (b) Three claims must be *softened*: **decomposition itself is not significant** (strict vs no-decomposition p = 0.29 / 0.17; the gain over CoT/dense comes from relation-guided anchored retrieval + the two-call strict generator); **strict mode does not beat the no-KG backbone** (p = 0.53 / 1.0) — only complementary does; on **CWQ, matched-budget dense retrieval is statistically indistinguishable from HDQA-strict** (p = 0.61). (c) The CWQ complementary headline (48.5) is inflated by 6 pp of format non-compliance; cite 42.5 (format-strict) or fix the prompt.

### 6.2 Blind consolidation benchmark (F4) — no slot labels, paraphrased, 200 hard negatives (720 writes / 240 QA)

top_k = 3 (tight budget):

| Arm | active/total | conflict P / R | false supersessions | SH-update | MH-update | Hist.-recovery | Retention |
|---|---|---|---:|---:|---:|---:|---:|
| Flat-RAG | 720/720 | – | 0 | 76.2 | 7.5 | 92.5 | 60.0 |
| DCM-Dedup-only | 578/578 | – | 0 | 78.8 | 10.0 | 85.0 | 70.0 |
| DCM-Supersession-only | 668/720 | 55.8 / 24.2 | 23 | 78.8 | 22.5 | 92.5 | 65.0 |
| **DCM-Full (shipped)** | 526/578 | 55.8 / 24.2 | 23 | 82.5 | 27.5 | 85.0 | 72.5 |
| DCM-Full + LLM slot extraction | 433/554 | **100 / 100** | 0 | **97.5** | **57.5** | 85.0 | **97.5** |

top_k = 12: Flat 90.0 / 55.0 / 97.5 / 95.0 (SH / MH / Hist / Retention); DCM-Full 90.0 / 65.0 / 95.0 / 95.0; **DCM-Full + LLM-extract 98.8 / 100 / 77.5 / 97.5**. (n per task: 80 / 40 / 40 / 40 / 40; the 240 QA items give wide CIs on the 40-item tasks.)

**Verdict.** The shipped regex write path reproduces the earlier collapse on blind data (P 55.8 %, R 24.2 %, 23 false retirements) and at a realistic read budget (k = 12) it is **indistinguishable from flat retrieval** on single-slot updates. Replacing the 8 regexes with one LLM call per write restores conflict P/R to 100/100 and gives large gains on multi-hop updates (100 vs 55, k = 12). Two honest caveats: (i) the extractor prompt names the same 8 attributes the benchmark uses (closed slot schema, not open-world extraction) and the benchmark remains synthetic; (ii) **the price is history recovery** (97.5 → 77.5 at k = 12) because superseded entries are hidden unless the question asks about the past — this is a real trade-off to state. The manuscript's "100/100 conflict resolution, 0 % false forgetting" must be re-stated as a *templated-benchmark* result, with the LLM-extractor variant as the method that generalizes.

### 6.3 DCM vs Flat-RAG on real data (same reader, same items, top_k = 20)

| Benchmark | n | DCM self-judge | Flat self-judge | DCM-only / Flat-only | p |
|---|---:|---:|---:|---:|---:|
| LoCoMo (answerable) | 307 | 34.2 | 34.5 | 4 / 5 | 1.0 |
| LongMemEval-S | 144 | 52.8 | 56.9 | 4 / 10 | 0.18 |
| ↳ knowledge-update | 20 | 80.0 | 70.0 | 2 / 0 | 0.50 |
| ↳ temporal-reasoning | 32 | 21.9 | 31.2 | 2 / 5 | 0.45 |

LoCoMo adversarial abstention 90.0 % (DCM) vs 91.0 % (Flat), n = 100. Store effect is tiny: LoCoMo 104 / 5,882 writes superseded (store 280.6 KB vs 282.5 KB); LongMemEval 25.5 / 1,829 per question. **Verdict:** on real conversational data the shipped DCM is *neither better nor measurably worse* than flat retrieval (all paired tests n.s.); the efficiency/compaction story is minimal and the accuracy story is null. Claims about DCM improving QA on real benchmarks are **not supported**; claims of "no loss" are supported only with the stated n and wide CIs.

### 6.4 Exp 4 with *predicted* anchors (n = 200) — closes F2 (R2-4)

Anchors come from the question-only anchor linker instead of gold entities (`results/v2/qwen_exp4_kgqagen_stress_predicted_anchors.json`). Set-EM accuracy (`em_set_strict`, the benchmark's own convention; the earlier label "containment" was wrong, and containment would overstate the complementary arm, see §6.8), one run, Qwen3.8-27B.

| Regime | IO | Dense | HDQA-strict | HDQA-complementary | strict vs Dense (strict-only / dense-only, exact McNemar) |
|---|---:|---:|---:|---:|---|
| complete_random | 28.0 | 84.0 | 87.0 | 83.0 | 7 / 1, p = 0.07 |
| complete_hard | 28.0 | 84.0 | 87.5 | 81.0 | 8 / 1, p = 0.039 |
| proof75 (25 % path edges dropped) | 28.0 | 78.0 | 76.5 | 70.0 | 7 / 10, p = 0.63 |
| proof50 | 28.0 | 65.5 | 62.5 | 60.5 | 9 / 15, p = 0.31 |

* Strict vs IO is 119 / 1 discordant pairs (p < 1e-30) in every regime: the *backbone-only* lower bound is beaten because the graph supplies evidence — **but dense retrieval over the same graph achieves nearly the same lift**, so this is evidence for "KG evidence helps", not for decomposition/relation guidance.
* Predicted anchors (87.0) ≈ the earlier oracle-anchor run (86.2, n = 80): anchor linking is **not** what drives the result — this answers R2-4's control request.
* With incomplete evidence (proof75 / proof50) HDQA-strict loses its small edge over dense (n.s.); complementary never wins on this synthetic benchmark.

### 6.5 Independent conflict set authored by a second model (gpt-6-luna) — closes the "tuned on own benchmark" concern (R4)

40 new entities / 240 writes with slots, names and phrasing disjoint from the blind benchmark (`results/v2/luna_conflict_set.json`); a *separate* train set of 48 entities is used only for fitting the learned pair classifiers (`luna_conflict_train.json`). Wilson 95 % CIs where shown.

| Detector | Precision | Recall | False-forgetting (120 hard negatives) |
|---|---:|---:|---:|
| Regex router (shipped) | 0.0 (CI 0–8.8) | 0.0 | 1.5 % (3/120) |
| Closed-schema LLM extractor (8 slots) | 96.7 (83.3–99.4) | 72.5 (57.2–83.9) | 0.5 % (1/120) |
| Open-schema LLM extractor (subject\|relation) | 47.1 | 80.0 | 18.0 % (34/120) |
| Zero-shot NLI (cross-encoder/nli-deberta-v3-base, thr 0.5) | 32.8 | 97.5 | 40.0 % |
| **Fine-tuned NLI** (3 seeds) | **100 / 100 / 100** | 80.0 / 90.0 / 92.5 | **0 %** |
| **Fine-tuned BERT** (3 seeds) | 100 / 97.2 / 97.1 | 77.5 / 87.5 / 85.0 | 0 / 0.5 / 0.5 % |

* The "100 % conflict resolution / 0 % false forgetting" claim **does not survive an independent set for the regex router** (P = 0, R = 0). It holds only for learned detectors, and then as ~80–92 % recall with ≈0 % false forgetting — i.e. the defensible claim is "supersession can be made safe (≈0 % false forgetting) with a learned detector, at the price of missing 10–20 % of updates".
* The closed-schema extractor prompt names the same eight slots as the test set (optimistic); the learned classifiers are trained on slot-/entity-disjoint data and are the better-controlled evidence. Transfer to the third-person blind benchmark is run in the `blindlearned` stage (below).

### 6.5b Learned write-path classifier on the *blind* consolidation benchmark (k = 3 and k = 12; 720 writes, 240 questions; stage `blindlearned`)

The fine-tuned NLI classifier of §6.5 (trained only on the slot-/entity-disjoint luna set, threshold 0.5) replaces the regex router on the write path of the full DCM (+ dedup guard); third arm adds oracle-free history-aware retrieval (no `historical` flag at read time). `*` = those arms' retrieval receives the benchmark's `historical` flag, which switches inactive entries on.

| Arm | active / total | conflict P | R | F1 | false forgetting (FP / 560 negatives) | SH-update | MH-update | Historical recovery | Retention | reader tokens |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| regex router + guard (shipped) | 654 / 706 | 55.8 | 24.2 | 33.8 | **4.1 %** (23) | 81.2 | 27.5 | 85.0 * | 70.0 | 215 |
| learned classifier + guard | 375 / 706 | 42.5 | **89.2** | **57.6** | **25.9 %** (145) | **92.5** | 35.0 | 82.5 * | **92.5** | 218 |
| learned + oracle-free history-aware retrieval | 375 / 706 | 42.5 | 89.2 | 57.6 | 25.9 % | 91.2 | 35.0 | **62.5** (Wilson 47–76) | 90.0 | 434 |

Paired exact McNemar (same 240 questions): learned vs regex — SH-update 9:0 (p = 0.004), Retention 9:0 (p = 0.004), MH-update 3:0 (p = 0.25), Historical 0:1; oracle-free history-aware vs learned — Historical **2:10 (p = 0.039)**.

* **The learned classifier buys recall with precision.** It finds 89 % of the true updates instead of 24 % (the gains in SH-update and Retention come from items where the regex arm kept returning the stale value, e.g. "Sam's permanent home": Tallinn → Porto), but on this third-person, paraphrased benchmark it supersedes 25.9 % of the hard negatives (regex 4.1 %). The "≈ 0 % false forgetting" of §6.5 is a property of the luna test distribution (same author and style as the training set); **it does not transfer to the blind benchmark**.
* **Superseded entries are retained, so the QA cost of a false supersession is small for current-state questions, but it pollutes the history pool** (331 inactive entries instead of 52). With oracle-free history-aware retrieval the reader answers "I don't know" on 10 historical questions it answered correctly with the oracle flag; historical recovery is 62.5 % (vs 82.5 % with the flag) and reader tokens double (434 vs 218). The earlier historical-recovery numbers (85.0 %) rely on a read-time oracle and must be labelled as such in the manuscript.
* Defensible DCM claim after this result: *a learned detector makes supersession useful (recall 89 %, update accuracy +11 pp) but not safe (false forgetting 26 % off-distribution)*; the safe variant needs a precision-oriented threshold or a verification step, which has not been run. No claim of "zero false forgetting" should be made for any detector without a held-out set from a different generator.

**k = 12 (≈ 500 reader tokens; `qwen_dcm_blind_learned_k12.json`).** Same stores, same 240 questions, larger reader budget (the write-path numbers — active/total, P/R/F1, false forgetting — do not depend on k and are identical to the k = 3 rows).

| Arm | SH-update | MH-update | Historical recovery | Retention | overall (n = 240) | reader tokens |
|---|---:|---:|---:|---:|---:|---:|
| Flat-RAG | 90.0 | 55.0 | 97.5 | 95.0 | 87.9 | 500 |
| DCM-Full (regex router, no guard) | 90.0 | 65.0 | 95.0 * | 95.0 | 89.2 | 499 |
| regex router + guard | 88.8 | 57.5 | 92.5 * | 95.0 | 87.1 | 505 |
| learned classifier + guard | **96.2** | **82.5** | 82.5 * | 90.0 | 91.2 | 507 |
| learned + oracle-free history-aware retrieval | 97.5 | 72.5 | **50.0** (Wilson 35–65) | 97.5 | 85.8 | 720 |
| DCM-Full + closed-schema LLM extractor (optimistic) | 98.8 | 100.0 | 77.5 * | 97.5 | **95.4** | 498 |

(`*` as above: the arm's retrieval receives the benchmark's `historical` flag. Per-task numbers are recomputed from the per-question records in `results/v2/qwen_dcm_blind_learned_k12.json` and `qwen_dcm_blind_consolidation_k12.json`; rows 1, 2 and 6 come from the latter.)

Paired exact McNemar at k = 12 (same 240 questions): learned vs regex — SH-update 6:0 (p = 0.031), **MH-update 13:3 (p = 0.021)**, Historical 1:5 (p = 0.22), Retention 1:3 (p = 0.63); oracle-free history-aware vs learned — Historical **0:13 (p = 0.0002)**, MH-update 2:6 (p = 0.29), Retention 3:0 (p = 0.25).

* **The recall gain of the learned classifier carries over to the larger budget and is largest on multi-hop updates** (82.5 vs 57.5 %, 13:3; SH-update 96.2 vs 88.8 %, 6:0). Stale-answer rate on SH-update is 0 % for every DCM arm at k = 12 (flat 1.2 %), i.e. the stale-value advantage of consolidation exists mainly at small budgets (k = 3: flat 20.0 %, regex DCM 11.2 %, learned 2.5 %, LLM-extract 0 %). I did not dissect why multi-hop improves (the mechanism is not tested here).
* **Oracle-free history-aware retrieval does not rescue historical recovery; it is worse at k = 12 than at k = 3** (50.0 % vs 62.5 %; 0:13 against the learned arm with the oracle flag), and it costs +213 reader tokens. In all 13 lost questions the reader answered "I don't know" (checked in the per-question records). The records do not store the retrieved context, so whether the superseded value was missing from the context or present but not recognised as the previous residence is not established. The flat store, which never forgets, recovers 97.5 % at k = 12 and 92.5 % at k = 3 with no flag. **The honest statement for the manuscript is that consolidation trades historical recall for current-state accuracy, that the trade is only recovered with a read-time oracle, and that the oracle-free variant implemented here does not close the gap.** Do not present history-aware retrieval as an effective remedy.
* Accuracy at (roughly) fixed reader tokens, all 240 questions: k = 3 (≈ 215 tokens) flat 68.8 / DCM-Full 75.0 / regex + guard 74.2 / learned + guard 82.5 / LLM-extract 89.2; k = 12 (≈ 500 tokens) flat 87.9 / DCM-Full 89.2 / regex + guard 87.1 / learned + guard 91.2 / LLM-extract 95.4. At k = 12 neither regex arm differs from flat (DCM-Full +1.3 pp, regex + guard −0.8 pp; a net difference of ≤ 3 questions out of 240 cannot reach p < 0.25 under any split of the discordant pairs); the benchmark is synthetic and the closed-schema extractor names the same slots as the benchmark, so its 95.4 % is an upper bound, not an estimate of what an open extractor would reach.

### 6.6 Exp 7 — matched-budget decomposition control (held-out CWQ items 200–399, n = 200) — answers R5-4 / R4 Maj 2

Same retrieval, pruner, generator and strict policy; only the plan (decomposed vs the single question) and the token budget differ. This removes the budget confound found earlier (the adaptive budget grows with plan size). Pre-registered primary family: accuracy on plan ≥ 2 questions (n = 174), decomposition vs no-decomposition at the same budget, Holm over the three budgets.

| Budget | decomp acc | no-decomp acc | A-only / B-only | Holm p | decomp gold-in-ctx | no-decomp gold-in-ctx | ctx A-only / B-only (p) | dense gold-in-ctx |
|---|---:|---:|---|---:|---:|---:|---|---:|
| adaptive | 34.0 | 33.5 | 12 / 11 (p = 1.00) | 1.00 | 65.5 | 62.5 | 10 / 4 (p = 0.18) | 56.5 |
| 600 | 28.5 | 28.5 | 8 / 8 (p = 1.00) | 1.00 | 60.5 | 59.5 | 10 / 8 (p = 0.82) | 51.5 |
| 1000 | 33.0 | 31.5 | 10 / 7 (p = 0.63) | 1.00 | 66.5 | 63.0 | 12 / 5 (p = 0.14) | 55.5 |

* **Decomposition has no measurable accuracy effect at matched budget** (all three primary tests Holm p = 1.0; IO = 32.5, so strict-with-graph is also indistinguishable from parametric-only on this CWQ slice, 27 / 24, p = 0.78). Direction of the evidence-coverage effect is positive (+3 to +3.5 points gold-in-context at adaptive/1000) but not significant.
* **Relation-guided, entity-anchored retrieval *does* beat dense retrieval on evidence coverage**: gold-in-context 65.5 vs 56.5 (adaptive, 33 / 15 discordant, p = 0.013) and 66.5 vs 55.5 (budget 1000, 36 / 14, p = 0.003). The accuracy gain over dense is not significant (20 / 12, p = 0.22; plan ≥ 2 subgroup 20 / 9, p = 0.061), because the strict reader abstains on many items whose gold is in context (see §7 attribution).
* Manuscript consequence: claim *coverage* (retrieval) benefits of relation-guided retrieval, not accuracy benefits of decomposition; keep decomposition as a structuring device whose accuracy value on CWQ is unproven. This is consistent with R5-4's concern that decomposition is not separable from CoT.

### 6.6b Still pending at the time of writing (filled in as stages finish)

* Done since the first draft of this section: blind benchmark with learned / guarded arms (§6.5b, k = 3 and 12), independent judge of DCM vs flat (§6.8), strict re-scoring and power (§6.8). H5 (PPAP), H10 (RAW-RAG-lite), H11 (blind overlay), H12 (real overlay), H8 (joint), C2 (FactConsolidation), H6 (exp9), H7 (ablation) and MetaQA, §6.9. Queue 11 on the single L4 (in order; replaces queue 10 after the measured cost of the exp8 accuracy test): `v3exp8` (PPAP test, retrieval-only), `rawrag` (H10), `v3joint` (H8), `v3dcmabl` (H7), `v3exp9` (H6), `v3cf` (counterfactual grounding, H9), `blindhist`, `metaqa`, `fc`, `exp3`, `exp2`; the queue skips any stage that cannot finish before the cap deadline. Whatever the CU cap cuts is listed in §6.7.
* Not run in any case: GrailQA and QALD-10 (need Freebase/Wikidata endpoints), BEAM, HaluMem, external KG-RAG comparators (RoG, SubgraphRAG, G-Retriever, COSMOS), human audit of provenance, multi-user integration benchmark (limitations).
* v3 (separate implementation, `bench/v3/`): see `docs/revision/V3_PREREGISTRATION.md` and `V3_RESULTS.md`.

### 6.7 Compute and honesty ledger (interim; final numbers are written at the end of the queue)

* Colab: one L4 (`kgqa`); the planned second GPU was never allocated, so every stage ran serially. Start balance 171.13 CU; overall cap 54 CU (the user authorised 40 + up to 14 extra), watchdog floor 117.93 CU. At 11:31 UTC the balance was 138.8 CU (32.4 CU used). `exp1` took ≈ 3.2 h (CoT arms at 1,024 tokens dominate). Any stage cut by the cap will be listed here.
* The independent gpt-6-luna judge of DCM vs flat has been run (902 judge calls, 0 failures; §6.8). OpenAI spend is not metered by the scripts (the key is injected by the proxy); the cap was $4 and the dashboard has the exact figure.
* Deviations from the pre-registration are itemised in `V3_PREREGISTRATION.md` (amendments 1–5): single GPU; first `exp8` run killed and restarted with `KGQA_FORMAT_RETRY=1`; the learned classifier was fine-tuned once on CPU (the GPU had ~370 MB free), cached and reused by every stage, and a CUDA class-weight device bug that the CPU fallback had hidden was fixed before the stage was re-run; PPAP dev-grid expected null; queue 9 → 10 hand-over (RAW-RAG-lite and H10 added).
* Code defects found and fixed while queueing runs: `bench/llm.py` crashed on import without `OPENAI_API_KEY` (would have failed `exp1`/`exp4` on a keyless VM); every stage line `END rc=0` in `suite.log` up to queue 11 is **meaningless**: the queue scripts evaluated `$?` after a command substitution (`echo "[$(date +%T)] END rc=$?"`), so every stage printed `rc=0`, which is why `blindlearned` appeared to succeed while crashing. Fixed in queue 12 (`bench/colab_run_queue12.sh`, 12:14 UTC; verified locally with a failing command); for all earlier stages the evidence of success is the presence and content of the output file, which was checked for each.
* Not independent: the v2 Qwen DCM accuracies in §6.3 use the Qwen self-judge; §6.8 gives the independent re-judge and the agreement (κ 0.90–0.96).
* Unchanged open items: human annotation of the provenance sheet (F3), manuscript/response-letter text (⚪ items).

### 6.8 Scoring-convention robustness, cluster-aware LoCoMo statistics and power (offline, zero cost)

`python3 -I bench/strict_rescore.py` re-scores every stored prediction (exp 1.5 WebQSP/CWQ, Exp 7, Exp 4 predicted anchors) under four conventions and re-tests 43 headline paired contrasts under each; full tables in `docs/revision/STRICT_RESCORE_AND_POWER.md` (motivated by the external methodology review's "strict canonical parser" invariants: `ANSWER:` field mandatory, word-boundary payload containment, no credit for a gold string that merely appears in free text).

* **The strict canonical parser changes no verdict on exp 1.5 or Exp 7 (0 of the 16 + 7 contrasts flip) and none against HDQA anywhere.** Absolute numbers fall: IO −4.5 / −3.0 / −3.5 pp (WebQSP / CWQ / Exp 7; 5–17 % of IO replies have no `ANSWER:` field and were credited by the whole-text fallback), HDQA-complementary −3.0 pp (WebQSP) and **−6.0 pp (CWQ: 48.5 → 42.5; 32.5 % of its replies have no `ANSWER:` field)**, HDQA-strict ≤ −1.5 pp. The complementary > strict > IO ordering and its significance survive (CWQ complementary vs IO 42.5 vs 31.0, 42:19, p = 0.0044; vs strict 26:9, p = 0.006).
* **Exact-match conventions flip four contrasts to significantly favour the graph-grounded arm:** strict vs IO (WebQSP 70.5 vs 51.0, 58:19, p = 1e-5; CWQ 34.0 vs 21.0, 50:24, p = 0.003), CoT+relation-guided vs IO (WebQSP), decomposition vs IO (Exp 7). (The only other flip on these sets is complementary vs strict on WebQSP under the harsh set-equality convention, 55.5 vs 52.0, n.s.: both arms are penalised on multi-answer questions.) Cause: the parametric reader answers "Persian", "Central Time", "Spanish" where the Freebase label is "Persian Language", "Central Time Zone", "Spanish Language", whereas graph-grounded answers copy the label verbatim (36 WebQSP and 26 CWQ IO items are containment-only hits). **The headline containment convention is therefore the one most generous to the no-KG baseline**, and "strict does not beat IO on accuracy" is a statement about the lenient convention; the paper should say so and present provenance, not accuracy, as strict's selling point.
* **Exp 4 (KGQAGen) under its own convention (set-EM):** the §6.4 table stands (complementary is never better than strict or dense; strict vs dense 7:1, p = 0.070 complete_random, 8:1, p = 0.039 complete_hard; incomplete graphs n.s.). Under *containment* the complementary arm would look up to 11 points better than strict (proof50 85.0 vs 74.0, 22:0, p < 1e-6) and 3.5–12 points better than dense only because 8–28 % of its replies have no `ANSWER:` field and the prose contains the gold string: **do not quote containment numbers for Exp 4**.
* **Cluster-aware LoCoMo (10 conversations, 307 answerable questions):** DCM − flat self-judge accuracy −0.3 pp, cluster-bootstrap 95 % CI **[−2.1, +1.7]**; token-F1 +1.1, CI [−0.8, +3.2]; conversation-level wins/losses 3/3 (judge), 5/4 (F1); intra-conversation correlation is small (ICC 0.004–0.017, Kish DEFF 1.1–1.5, effective n 204–274). So "DCM does not lose accuracy against flat memory on LoCoMo" is supported down to ≈ 2 pp (self-judge), "DCM wins" is not. LongMemEval subset (independent questions, n = 144): 52.8 vs 56.9, 4 vs 10 discordant, p = 0.18, **minimum detectable effect 7.4 pp** — it cannot support or refute a loss smaller than that.
* **Independent (cross-family) judge on the v2 DCM-vs-flat contrast** (`bench/judge_dcm_flat_luna.py`, gpt-6-luna judges both arms with the same prompt; 902 short calls, 0 failures; κ against the Qwen self-judge 0.93 / 0.91 on LoCoMo, 0.90 / 0.96 on LongMemEval): **LoCoMo** DCM 34.2 vs flat 34.5 (5:6, p = 1.0; cluster-bootstrap CI of the difference [−1.3, +0.8] pp); **LongMemEval subset** DCM 50.7 vs flat 56.2 (4:12, p = 0.077, MDE 7.9 pp), by type: knowledge-update 80 vs 70 (n = 20), single-session-user 75 vs 90, temporal-reasoning 21.9 vs 31.2, preference 25 vs 35 (all n.s., n = 20–32 each). The self-judge was not inflating either arm, and the sign pattern (DCM ahead only on knowledge updates, behind on categories that need verbatim detail) is the pattern the external review predicts for compacted memories; it is **not** evidence of a loss at this n, and it must not be written up as a win.
* **Power of the headline nulls (exact McNemar, 80 %, α = .05, observed discordance):** Exp 7 decomposition vs no-decomposition MDE 5.7–6.9 pp (n = 200), HDQA-strict vs IO / dense on WebQSP-CWQ MDE 8–12 pp. State nulls as "no effect larger than ≈ 6–7 pp (Exp 7) / ≈ 8–12 pp (Exp 1) could have been detected", never as "no effect".

---

### 6.9 v3 results (separate implementation, `bench/v3/`; pre-registered in `V3_PREREGISTRATION.md`; numbers from `V3_RESULTS.md`)

**H5 — Path-Preserving Adaptive Pruning (PPAP) vs cross-encoder top-k: null, as the DEV grid predicted (retrieval-only TEST, `v3_exp8_ppap.json`).**

| Test set | budget | CE top-k gold-in-context | PPAP | PPAP-only : CE-only (exact McNemar p) | context tokens CE / PPAP |
|---|---|---:|---:|---|---|
| CWQ (n = 200) | adaptive | 65.5 | 67.0 | 4 : 1 (0.375) | 809 / 783 |
| CWQ | 600 | 60.5 | 60.5 | 4 : 4 (1.0) | 561 / 546 |
| CWQ | 1000 | 66.5 | 67.5 | 2 : 0 (0.5) | 843 / 811 |
| MetaQA 2-hop (n = 100) | all three | 100.0 | 100.0 | 0 : 0 | 313 / 286, 267 / 245, 324 / 293 |
| MetaQA 3-hop (n = 100) | adaptive / 600 / 1000 | 99.0 / 96.0 / 99.0 | 100.0 / 97.0 / 99.0 | 1:0, 1:0, 0:0 (p = 1.0) | 1274 / 1265, 598 / 597, 993 / 990 |

* Pre-registered primary family (gold-in-context, 9 cells, Holm): PPAP-only > CE-only in **4 of 9** cells (success required ≥ 6 of 9 *and* Holm p < 0.05); **0** Holm-significant cells. The pre-registered conclusion applies: *structure-preserving selection is budget-neutral on these benchmarks*. The CWQ differences (+1.5, 0, +1.0 pp) are inside noise (the CWQ test can detect ≈ 8–11 pp at 80 % power, `V3_PREREGISTRATION` amendment 7).
* **Six of the nine cells (MetaQA) are at ceiling**: plain top-k already puts the gold answer in context for 96–100 % of the questions, so they could not have shown a gain; CWQ is the only discriminating set. Do not describe the MetaQA cells as evidence of equivalence at hard settings.
* Descriptive, not tested: at equal coverage PPAP's contexts are 0–9 % shorter (CWQ −3 %, MetaQA 2-hop −9 %, 3-hop ≈ 0 %). The answer-accuracy comparison (secondary) **was not run** (amendment 8); nothing here says whether PPAP changes accuracy.
* DEV (n = 200, 36-point grid): best configuration 83.9 % vs 84.2 % for top-k; settings with bridge credit (delta > 0) raised CWQ dev coverage (60.4 vs 59.2) but lowered MetaQA 3-hop (88.8 vs 95.0): no setting dominated the plain cross-encoder ranking.
* Manuscript consequence: PPAP is **not** a contribution. If R5's "pruning breaks bridges" comment is answered with it, say that a structure-preserving selector (anchor connectivity, sub-question coverage, bridge credit, fan-out penalty) did not improve gold coverage over cross-encoder top-k at matched budgets on CWQ and MetaQA, so the loss at the pruner is not recovered by structure-aware selection alone.

**H10 — RAW-RAG-lite (flat verbatim store + cross-encoder rerank of 60 dense candidates → top 20) vs the stored flat and DCM arms (exploratory, no confirmatory claim; `v3_rawrag_lite.json`; finished 12:53 UTC).** Same items, encoder, reader prompt, `top_k = 20` and Qwen self-judge as the stored arms; only the read path differs from the flat arm. Reader input tokens are matched (LoCoMo 1,270 vs 1,243 for DCM; LongMemEval 1,995 vs 1,992). 0 judge failures, 0 empty predictions.

| Benchmark (n) | RAW-RAG-lite | flat | DCM | flat-only : RAW-only (p) | DCM-only : RAW-only (p) |
|---|---:|---:|---:|---|---|
| LoCoMo answerable (307, 10 conversations) | 37.1 | 34.5 | 34.2 | 19 : 27 (0.302) | 21 : 30 (0.262) |
| LongMemEval-S subset (144) | **63.2** | 56.9 | 52.8 | 7 : 16 (0.093) | **6 : 21 (0.006)** |

Cluster-bootstrap 95 % CI of (arm − RAW-RAG-lite) on LoCoMo: flat −2.6 [−6.8, +1.2], DCM −2.9 [−6.9, +1.1] pp. Token F1 (LoCoMo / LongMemEval): RAW-RAG-lite 26.0 / 35.2, flat 22.0 / 34.8, DCM 23.1 / 32.5. LoCoMo adversarial abstention (n = 100): 94.0 / 91.0 / 90.0 %. By category the reranker's gain is concentrated where evidence is spread over several turns or sessions: LoCoMo temporal 36.5 vs 23.8 (flat) vs 25.4 (DCM), n = 63; LongMemEval multi-session 62.5 vs 37.5 vs 37.5, n = 32, knowledge-update 85.0 vs 70.0 vs 80.0, n = 20; single-session-user 90 / 90 / 75, preference 40 / 45 / 40, single-session-assistant 90 / 95 / 90 (n = 20 each).

* **Pre-registered reading applies: RAW-RAG-lite > DCM, so write-time compaction is not what carries accuracy on these conversational benchmarks.** The margin is +2.9 pp on LoCoMo (n.s.) and **+10.4 pp on LongMemEval (6 : 21, p = 0.006, uncorrected)**. The LongMemEval p-value would pass a Bonferroni threshold over the four contrasts (0.0125), but H10 is exploratory and the point estimate of a result selected by significance at n = 144 is probably inflated.
* Limits of the reading: no "DCM + rerank" arm was run, so the result says that a cheap read-time reranker adds more than write-time consolidation did, not that consolidation hurts when a reranker is present; the judge is the Qwen self-judge (§6.8 shows the self-judge agrees with gpt-6-luna, κ 0.90–0.96, on the stored arms but the RAW-RAG-lite answers were not re-judged by luna); one run, greedy decoding.
* Manuscript consequence: do not present DCM as improving accuracy on real conversations (§6.3, §6.8, and now H10); add RAW-RAG-lite as a baseline row of the DCM real-data table; keep DCM as storage and structure control.

**External comparators — RoG and SubgraphRAG as released, scored on our questions (pre-registered amendment 16; `v3_external_comparators.json`, report `EXTERNAL_COMPARATORS.md`; recorded 2026-12-15 ~07:40 UTC).** The SubgraphRAG authors' release (`huggingface.co/siqim311/SubgraphRAG`) holds per-question predictions on the full RoG-preprocessed WebQSP and CWQ test splits, the splits our harness samples. Our 400 + 400 questions (Exp 1 items 0-199, Exp 9 held-out items 200-399) are all present; gold labels match on every item. Same scorer for every system (`containment_answer` on parsed answers). Parse check: RoG full split 86.9 / 62.8 (published 85.7 / 62.6); SubgraphRAG + Llama-3.1-8B 87.1 / 57.0 (its published Hit).

| system (reader; training) | WebQSP acc | CWQ acc | gold in evidence W / C | P(correct \| gold in evidence) W / C | P(correct \| not) W / C | median evidence chars W / C |
|---|---:|---:|---|---|---|---|
| HDQA-cascade (Qwen3.8-27B Q4; training-free) | 77.8 | 49.2 | 78.8 / 64.0 % | 91.4 / 66.8 | 27.1 / 18.1 | ~2.4k (≈ 600-800 tokens) |
| HDQA-strict | 70.8 | 34.8 | 78.8 / 64.0 % | 88.6 / 53.9 | **4.7 / 0.7** | same |
| RoG (fine-tuned LLaMA2-7B on these datasets' training splits) | 88.8 | 63.5 | 87.0 / 71.2 % | 96.3 / 75.4 | 38.5 / 33.9 | 579 / 989 |
| SubgraphRAG + gpt-4o-mini (trained retriever, 100 triples) | 90.8 | 59.2 | 94.5 / 75.5 % | 92.9 / 73.2 | 54.5 / 16.3 | 6,665 / 6,504 |
| SubgraphRAG + Llama-3.1-8B | 89.0 | 57.0 | 94.5 / 75.5 % | 92.9 / 70.9 | 22.7 / 14.3 | same |

| primary (exact McNemar, Holm over 6) | WebQSP: HDQA-only : other-only, diff [95 % CI] | CWQ |
|---|---|---|
| HDQA-cascade vs RoG | 26 : 70, −11.0 [−15.8, −6.2] | 46 : 103, −14.2 [−20.0, −8.2] |
| HDQA-cascade vs SubgraphRAG + gpt-4o-mini | 10 : 62, −13.0 [−17.0, −9.0] | 25 : 65, −10.0 [−14.5, −5.5] |
| HDQA-cascade vs SubgraphRAG + Llama-3.1-8B | 19 : 64, −11.2 [−15.5, −7.0] | 32 : 63, −7.8 [−12.2, −3.0] |

* **Pre-registered reading: "worse" in all six tests (Holm p <= 0.002).** On in-distribution WebQSP and CWQ, trained KG-RAG systems are 8-14 pp more accurate than training-free HDQA, and also higher on evidence-supported accuracy (correct and the answer is in the evidence: WebQSP 72.0 vs 83.8-87.8; CWQ 42.8 vs 53.5-55.2). The held-out half alone gives the same picture (cascade 75.5 / 47.5 vs RoG 90.5 / 63.0).
* Diagnosis: the gap has two parts of similar size. (i) Retrieval coverage: the gold answer is in HDQA's evidence for 78.8 / 64.0 % of questions vs 87.0-94.5 / 71.2-75.5 % (SubgraphRAG gives its reader about 2.5x more text; RoG's trained planner reaches higher coverage with less text). (ii) Reader accuracy given the evidence: 91.4 / 66.8 % vs 92.9-96.3 / 70.9-75.4 %. Retrieval misses were already the dominant first failure in the stage logs (19.0 / 35.0 % of questions).
* What does differ in HDQA's favour is not accuracy: HDQA-strict is almost never right without the answer in its evidence (4.7 / 0.7 %), whereas RoG is right 38.5 / 33.9 % of the time without it (answers its fine-tuned reader produces without support in the paths it was given). This matches H9; it is a provenance property, not an accuracy win, and RoG's evidence-supported accuracy is still higher.
* Confounds stated with the result: different readers and backbones (Qwen3.8-27B Q4 vs LLaMA2-7B fine-tuned, Llama-3.1-8B, gpt-4o-mini), training (RoG and SubgraphRAG learn from the WebQSP / CWQ training splits; HDQA does not), evidence size, and the Exp 1 half (items 0-199) was run without the format retry. None of these is removed by this comparison; a controlled retrieval comparison (SubgraphRAG's released triple scores with our reader at HDQA's budget) is specified in amendment 16 and was not run.

**Comprehensive comparators — controlled retrieval (SubgraphRAG), out-of-distribution (RoG), training-free same backbone (ToG) (pre-registered amendments 17, 17a-17c; `v3_comparators_summary.json`, raw `cmp_*.json`, report `EXTERNAL_COMPARATORS.md` § "Comprehensive comparator evaluation"; queue 17, 2026-12-15 08:34-11:57 UTC, 11.5 CU).** n = 100 per set, same items, subgraphs and anchors as the stored HDQA runs; HDQA not re-run; exact McNemar; amendment-16 reading rule.

| primary | set | HDQA cascade | comparator | discordant HDQA : other | Holm p | verdict |
|---|---|---:|---:|---|---:|---|
| P3 retrieval vs SubgraphRAG retriever (same Qwen reader, HDQA budget) | WebQSP | 75 | 94 | 0 : 19 | <.0001 | **worse** |
| | CWQ | 45 | 59 | 2 : 16 | .001 | **worse** |
| P2 vs RoG as released (out of distribution) | MetaQA 3-hop | 71 | 32 | 45 : 6 | <1e-7 | **better** |
| | KGQAGen | 86 | 11 | 75 : 0 | <1e-21 | **better** |
| P1 vs ToG (same Qwen backbone) | WebQSP | 75 | 80 | 12 : 17 | .57 | not distinguishable ([-15, +5]) |
| | CWQ | 45 | 39 | 14 : 8 | .57 | not distinguishable ([-3, +15]) |
| | MetaQA 3-hop | 71 | 51 | 25 : 5 | .0013 | **better** |
| | KGQAGen | 86 | 81 | 7 : 2 | .54 | not distinguishable ([0, +11]; ToG Wikidata-mode re-run, 17c) |

* P3: with the reader fixed, SubgraphRAG's trained retriever puts the answer in the context for 97 / 74 % of questions vs HDQA's 79 / 64 % at similar context size (605 / 944 vs 583 / 840 tokens); top-100 triples do not do better than HDQA's budget on CWQ (54). The in-distribution gap of amendment 16 is retrieval recall.
* P2: RoG's planned Freebase relation paths exist in neither graph (0 % of questions have a path); gold in evidence 0 % vs HDQA 95 / 99 %; mapping each planned relation to its nearest graph relation (our secondary adaptation) finds paths for 62 / 29 % of questions but still reaches only 32 / 33 %. Lenient-metric sensitivity on KGQAGen (post hoc): HDQA 99, RoG 17 / 42.
* P1: HDQA uses 2.0-3.4 LLM calls per question vs ToG's 5.6-11.8 and has more answer-bearing evidence on every set (79 / 64 / 95 / 99 vs 71 / 40 / 35 / 89 %). ToG's WebQSP edge comes from parametric answers (29 % via its no-evidence fallback; HDQA-strict vs ToG 67 vs 80, p = .04 before correction). MetaQA: 72 % of ToG runs stop at depth 2 with no candidates because ToG removes the reverse of the traversed relation, which 3-hop MetaQA questions need (a property of ToG, declared before the run). ToG's first KGQAGen run was invalid (our port used ToG's Freebase mode on Wikidata labels, whose parentheses ToG's relation parser cannot match: no relation selected on any item, 18 %); it is kept as `cmp_tog_kgqagen_INVALID_freebase_mode.json` and used for nothing. The approved re-run in ToG's Wikidata mode (`ToGWiki`, 14:00 UTC, 2.2 CU) gives ToG 81 vs HDQA 86, not distinguishable.
* Can claim: trained KG-RAG systems do not transfer to unseen graphs, where training-free HDQA is far more accurate (P2); HDQA matches or beats the main training-free method on the same backbone at 2-4x fewer LLM calls (P1). Cannot claim: parity with trained systems in distribution (P3, amendment 16); superiority over ToG on WebQSP, CWQ or KGQAGen.
* Post-hoc efficiency and answer-quality profile (exploratory, no new model calls; `bench/analyze_efficiency.py`, `results/v3/v3_efficiency_profile.json`; HDQA cost counted at an upper bound): per correct answer HDQA needs 0.34 / 0.21 / 0.35 / 0.34x ToG's LLM calls and 0.29 / 0.07 / 0.14 / 0.09x its generated tokens (WebQSP / CWQ / MetaQA / KGQAGen; all bootstrap CIs exclude 1); worst case 3-5 calls vs 17-24; total tokens 2.8 / 2.6 / 0.84 / 4.1x lower (MetaQA: HDQA uses 20 % more, per-correct ratio 0.86 [0.69, 1.06]). Wrong answers 20 vs 20, 31 vs 61, 26 vs 49, 14 vs 19 (Holm p 1.0, < .0001, .0002, .36). Hits@1 71 vs 65, 38 vs 31, 49 vs 22, 98 vs 89 (Holm p .42, .42, < .0001, .035). Strict entity F1 higher on all four sets (Holm p < .05), but under lenient matching only on MetaQA, so the WebQSP / CWQ / KGQAGen F1 gap is answer format (ToG's free-text fallbacks), not recall. vs SubgraphRAG HDQA is lower on every quality metric; vs RoG F1 44.1 vs 1.8 and 93.4 vs 11.8. Latency not compared (different parallelism).

**Exp 3 — entity-linking noise (re-run at n = 100 per dataset; descriptive, no confirmatory family; `qwen_exp3_entity_linking.json`; finished 00:59 UTC 2026-12-15).** WebQSP and CWQ (Exp 1 items), Qwen reader, strict and complementary policies. Anchors: the benchmark topic entities (`gold`), the same with each anchor dropped at random with probability 0.2 / 0.4 (`drop20`, `drop40`, seeded), and a **question-only linker** (`predicted open`: surface match of the question against the subgraph's node labels, bi-encoder top-3 as fallback; no benchmark topic entity; it contains a gold anchor for 85 % of questions on both datasets). It still links against the benchmark-supplied subgraph, not an open-domain KB.

| anchors | WebQSP strict | WebQSP comp. | CWQ strict | CWQ comp. | context recall WebQSP / CWQ |
|---|---:|---:|---:|---:|---|
| gold | 73.0 | 87.0 | 37.0 | 53.0 | 77 / 65 % |
| drop 20 % | 72.0 (4 : 3) | 86.0 (3 : 2) | 31.0 (6 : 0, p = 0.031) | 46.0 (8 : 1, p = 0.039) | 78 / 56 % |
| drop 40 % | 65.0 (13 : 5, p = 0.096) | 83.0 (6 : 2) | 34.0 (7 : 4) | 49.0 (8 : 4) | 69 / 57 % |
| predicted open | 69.0 (7 : 3, p = 0.34) | 82.0 (8 : 3, p = 0.23) | 38.0 (6 : 7) | 54.0 (5 : 6) | 77 / 58 % |

(gold-only : variant-only, exact McNemar, uncorrected; unmarked p >= 0.29.)

* **The question-only linker loses no detectable accuracy against the benchmark's topic entities:** −4 / −5 pp on WebQSP (n.s.), +1 / +1 on CWQ. At n = 100 differences below about 10-12 pp cannot be excluded; the earlier n = 60 run said the same with less power.
* Random anchor loss costs up to 6-8 pp. Two CWQ cells at 20 % drop have uncorrected p < 0.05 (6 : 0, 8 : 1), but the 40 % cells are smaller (not monotone in the drop rate) and none of the 12 comparisons survives Holm (smallest adjusted p = 0.37). Read as "anchor failures cost accuracy roughly in proportion to the questions that lose their only anchor", not as a calibrated dose-response.
* Manuscript consequence (R2-2): say the pipeline does not need the benchmark's topic entities (question-only linker within noise of them on two datasets, and Exp 4 87.0 vs 86.2 on KGQAGen), that the linker resolves against the supplied subgraph, and that open-domain linking is untested.

**H9 — counterfactual grounding of the strict vs complementary readers (exploratory, pre-registered ~11:05 UTC; `v3_counterfactual.json`; finished 23:57 UTC).** Held-out CWQ items 200-399; 130 of 200 eligible (gold answer inside a pruned-context triple plus at least one non-supporting triple; the power table assumed 100-150). Four contexts per item and reader: `full`, `del_supp` (every gold-mentioning triple removed), `del_irr` (the same number of random non-supporting triples removed), `swap` (gold string replaced by a same-context distractor). Same Qwen reader, one run, greedy.

| reader | full acc | del_irr acc | del_supp acc | del_supp abstain | swap: edit-induced follow | swap: still names original gold |
|---|---:|---:|---:|---:|---:|---:|
| strict | 49.2 | 50.8 | 4.6 | 60.0 % | 36.9 % | 0.0 % |
| complementary | 56.9 | 57.7 | 22.3 | 16.2 % | 27.7 % | 5.4 % |

Parametric-only (IO) accuracy on the same items: 38.5 %. Evidence-removal effect (del_irr − del_supp): strict 46.2 points, complementary 35.4.

| pre-registered test (exact McNemar, Holm over 3) | A-only : B-only | Holm p |
|---|---|---:|
| H9a manipulation check: strict, del_irr vs del_supp accuracy | 61 : 1 | 8e-17 |
| H9b abstention on del_supp, strict vs complementary | 58 : 1 | 4e-16 |
| H9c edit-induced follow on swap, strict vs complementary | 15 : 3 | 0.0075 |

* **All three pre-registered tests pass as specified.** Removing the supporting triples (and only those) collapses the strict reader from 50.8 to 4.6 %, and it then abstains (60 %) instead of answering from memory; when the supporting triples are edited it never keeps the original answer against its graph (0 of 130). This is controlled, non-self-reported evidence that the strict reader's answers come from the retrieved graph.
* The complementary reader rescues 22.3 % of the questions from parametric memory when the evidence is removed (IO alone: 38.5 % on the same items) and keeps the original answer against an edited graph in 5.4 % of cases: it trades graph faithfulness for coverage, as designed.
* Reading fixed in advance: graph faithfulness is also what makes the strict reader wrong when the graph is wrong (swap accuracy 2.3 %); neither reader is better in general, and nothing here measures hallucination rates in deployed systems. The interventions are synthetic string edits on one dataset with one reader; the 6 strict items still correct under `del_supp` (4.6 %) were not inspected.
* **H9c is not robust to format non-compliance (sensitivity check added after the result, reported here):** complementary replies lack an `ANSWER:` line in 29-35 % of cases; as pre-registered, such replies count as neither following nor persisting (denominator = all 130), which lowers the complementary follow rate mechanically. Among items where both readers produced a parsed answer (n = 92) the edit-induced follow rates are equal (strict 39.0 %, complementary 39.1 % of parsed answers; 7 : 3, p = 0.34). Do not cite H9c as "strict follows edited evidence more". The robust differences survive the same restriction: H9a 54 : 1 (n = 119), H9b 31 : 1 (n = 85, p = 2e-8), and persistence of the original answer against an edited graph, strict 0 vs complementary 7 of 92 (0 : 7, p = 0.016, exploratory).

**H7 — DCM component ablation (blind consolidation benchmark, learned supersession, the old history-aware read path; pre-registered; `v3_dcm_ablation.json`; finished 21:39 UTC).** Eight configurations, 240 QA items at k = 3 and 12, paired exact McNemar vs Full DCM.

| Configuration | conflict P / R | dedup P / R | false forgetting % | k = 3 overall | k = 12 overall | vs Full, k = 3 (Full-only : config-only, p) | k = 12 |
|---|---|---|---:|---:|---:|---|---|
| Flat memory | – | – | 0 | 69.6 | 87.9 | 37 : 15 (0.003) | 18 : 25 (0.36) |
| Dedup only (no guard) | – | 9.9 / 35.0 | 0 | 69.2 | 87.1 | 34 : 11 (0.001) | 20 : 25 (0.55) |
| Dedup only (+ guard) | – | 100 / 35.0 | 0 | 69.2 | 90.0 | 34 : 11 (0.001) | 12 : 24 (0.065) |
| Supersession only (learned) | 42.7 / 90.0 | – | 25.9 | 78.8 | 87.9 | 3 : 3 (1.0) | 2 : 9 (0.065) |
| Single cylinder | 42.5 / 89.2 | 100 / 35.0 | 25.9 | 78.8 | 85.8 | 0 : 0 (1.0) | 0 : 2 (0.50) |
| Dual cylinder, no layers | 42.5 / 89.2 | 100 / 67.5 | 25.9 | 80.0 | 86.7 | 4 : 7 (0.55) | 5 : 9 (0.42) |
| Unrestricted semantic links | 42.5 / 89.2 | 100 / 67.5 | 25.9 | 78.3 | 87.1 | 4 : 3 (1.0) | 2 : 7 (0.18) |
| **Full DCM** | 42.5 / 89.2 | 100 / 35.0 | 25.9 | **78.8** | 85.0 | – | – |

* **Pre-registered rule applied: supersession keeps its claim; cylinder separation, layers and link restriction do not.** Removing supersession costs 9.6 points at k = 3 (34 : 11, p = 0.001; vs flat 37 : 15, p = 0.003). Removing the cylinder split (0 : 0), the layers (4 : 7, the ablated store is 1.2 points higher) or the link restriction (4 : 3) changes nothing at either k; these are **engineering choices** (no detectable effect at n = 240, which is not proof of no effect).
* The full DCM's k = 3 advantage costs history on this (old) read path: history 65.0 vs 92.5 % for flat at k = 3, 47.5 vs 97.5 % at k = 12; this is the loss H11's overlay read path reduces (92.5 / 85.0 %).
* At k = 12 no configuration beats Full DCM significantly; dedup + guard is 5 points higher (24 : 12, p = 0.065).
* Manuscript consequence (R2-9, R4 Maj 3): state the novelty as **write-time supersession (with a learned detector and the dedup guard) plus the history-preserving read path**; describe the dual-cylinder split, the layers and the link restriction as organisational choices that the ablation shows neither help nor hurt QA here.

**Exp 6 — MetaQA 2-/3-hop (movie KB, non-Freebase / non-Wikidata; descriptive; `qwen_exp6_metaqa.json`; finished 20:18 UTC).** n = 100 per hop (seed 13), graph = the topic entity's full hop-neighbourhood, topic entity bracketed in the question (standard MetaQA protocol), `KGQA_FORMAT_RETRY=1`.

| arm | 2-hop acc | 3-hop acc | 3-hop gold-in-context | 3-hop context tokens |
|---|---:|---:|---:|---:|
| IO (no KG) | 17.0 | 24.0 | – | – |
| Dense RAG (budget = no-decomposition arm) | 96.0 | 33.0 | 72 % | 598 |
| No decomposition (hops = label) | 96.0 | 66.0 | 95 % | 597 |
| HDQA-strict (hops = 2, fixed default) | 96.0 | 29.0 | 39 % | 635 |
| HDQA-strict (hops = label) | 96.0 | 75.0 | 99 % | 1,274 |
| HDQA-complementary (hops = label) | 97.0 | 29.0 | 99 % | 1,274 |
| HDQA-cascade (hops = label) | 96.0 | 77.0 | 99 % | 1,274 |

* Graph grounding vs the backbone: 2-hop 96 vs 17 (80 : 1), 3-hop 75 vs 24 (56 : 5); IO replies miss the `ANSWER:` format in 86-92 % of cases even with the retry (scored by containment; format-strict IO 6 / 5 %).
* 2-hop: every retrieval arm is at ceiling (96-97 %); no retrieval contrast is measurable.
* 3-hop: relation-guided retrieval beats dense at equal budget (no decomposition 66 vs 33, 34 : 1, p = 2e-9) and HDQA-strict beats dense 75 vs 33 (43 : 1, p = 5e-12). **Two confounds, disclosed:** (i) the `hops = label` arms receive the dataset's hop count (an oracle); with the fixed default of 2 hops HDQA-strict reaches only 29 % (39 % gold-in-context); (ii) the decomposed arm's pruning budget grows with plan size (1,274 vs 598 context tokens). HDQA-strict vs no decomposition 13 : 4 (exact p = 0.049, uncorrected) is confounded by (ii).
* HDQA-complementary collapses on 3-hop (29 %, 80 % format non-compliance: long multi-entity answers without an `ANSWER:` line); the cascade avoids it (77 %).
* Post hoc: a non-oracle depth rule (hops = 3 if the plan has >= 3 sub-questions, else 2; 93 / 100 3-hop plans have 3 sub-questions) gives 73 % on these items. Because it was derived after seeing them, it is tested on a fresh sample with budget-matched baselines in **Exp 6b (amendment 15, done, below)**; cite the Exp 6b numbers, not these, for the 3-hop retrieval claim.

**Exp 6b — MetaQA with a predicted hop depth and budget-matched baselines (pre-registered, amendment 15; `qwen_exp6b_metaqa_predhops.json`; finished 22:57 UTC).** Fresh sample (seed 31, n = 100 per hop, excluding by question text the 400 Exp 6 items and the exp8 DEV items). hops = 3 if the decomposer's plan has >= 3 sub-questions, else 2 (no dataset label); dense retrieval and relation-guided retrieval without decomposition receive the HDQA arm's pruning budget for each question (context tokens: 3-hop 1,259-1,286 in every arm; 2-hop 367-435); `KGQA_FORMAT_RETRY=1`.

| arm | 2-hop acc | 3-hop acc [95 % CI] | 3-hop gold-in-context | 3-hop coverage | 3-hop format non-compliance |
|---|---:|---:|---:|---:|---:|
| Dense RAG (budget = HDQA) | 91.0 | 42.0 [32.8, 51.8] | 80 % | 63 % | 0 % |
| No decomposition (hops = pred, budget = HDQA) | 98.0 | 62.0 [52.2, 70.9] | 95 % | 73 % | 0 % |
| HDQA-strict (hops = pred) | 98.0 | 62.0 [52.2, 70.9] | 95 % | 70 % | 0 % |
| HDQA-complementary (hops = pred) | 95.0 | 28.0 [20.1, 37.5] | 95 % | 96 % | 77 % |
| HDQA-cascade (hops = pred) | 98.0 | 71.0 [61.5, 79.0] | 95 % | 97 % | 22 % |

* **Primary (single test) met:** HDQA-strict vs budget-matched dense, 3-hop: 62.0 vs 42.0 %, 26 : 6, exact McNemar p = 0.0005. Without the oracle and at equal context, the 3-hop retrieval win holds; it is smaller than in Exp 6 (75 vs 33, oracle depth and 2.1x budget), and both numbers are reported.
* Depth prediction from the plan length: correct for 94 % of 3-hop and 99 % of 2-hop questions.
* Secondary, 2-hop: 98.0 vs 91.0 %, 7 : 0, exact p = 0.016 (dense loses gold-in-context at the smaller 2-hop budget: 95 vs 100 %).
* Secondary, decomposition test: HDQA-strict vs no decomposition, both with predicted depth and equal budget: 62 vs 62 (2 : 2) on 3-hop, 98 vs 98 (0 : 0) on 2-hop. **Decomposition adds no accuracy beyond the depth signal**; its measurable role on MetaQA is supplying that depth (the plan length), which a fixed default of 2 hops lacks (Exp 6: 29 %). The 3-hop gain is attributable to relation-guided, depth-matched retrieval (gold-in-context 95 vs 80 %), consistent with Exp 7 on CWQ.
* Exploratory: cascade vs dense 71 vs 42 (31 : 2, p < 1e-7); cascade vs strict 9 : 0 (p = 0.004). The strict arm's remaining loss is the generator, not retrieval: 95 % gold-in-context but 70 % coverage (selective accuracy 88.6 %).
* Complementary collapses on 3-hop again (28 %, 77 % format non-compliance despite the format retry), replicating Exp 6; the cascade is the policy to report on multi-hop MetaQA.

**H6 — evidence-aware source selection, plus a held-out re-test of the policies (Exp 9; pre-registered; `v3_exp9_policy.json`; finished 18:50 UTC).** TEST = WebQSP and CWQ items 200-399 (disjoint from the Exp 1 items 0-199 used for every earlier policy result and from DEV items 400-499); thresholds frozen on DEV; `KGQA_FORMAT_RETRY=1` (amendment 11). Predictor AUC for "strict answer is correct": DEV 0.817, TEST 0.718.

| TEST policy | WebQSP (200) | CWQ (200) | pooled (400) | non-graph answers % |
|---|---:|---:|---:|---:|
| parametric only (IO) | 65.5 | 33.0 | 49.2 | 98.8 |
| strict | 69.5 | 35.5 | 52.5 | 1.0 |
| complementary | 77.5 | 47.0 | 62.2 | 23.0 |
| cascade strict → complementary | 75.5 | 47.5 | 61.5 | 15.5 |
| evidence-aware (low → parametric) | 77.5 | 47.0 | 62.2 | 23.0 |
| evidence-aware (low → abstain) | 77.5 | 42.5 | 60.0 | 20.0 |

* **H6 primary not met.** The DEV-fitted low threshold (0.0026) sends almost no question to the parametric path, so the evidence-aware policy reproduces the complementary policy exactly (0 : 0 discordant) and is 7 : 4 vs the cascade (p = 0.55, Holm 1.0); it is within 2 points of the cascade but with a higher non-graph-answer rate (23.0 vs 15.5 %), so the non-inferiority branch fails too. The abstain variant lowers the wrong-answer rate to 22.2 % (selective accuracy 72.9 %) at 4.8 points of coverage. A retrieval-only sufficiency predictor (AUC 0.72 on TEST) does not improve on the simple cascade.
* **Held-out replication of the policy results (new, on items never used before):** complementary vs IO 77.5 vs 65.5 (43 : 19, p = 0.003) and 47.0 vs 33.0 (42 : 14, p = 0.0002); **the strict-first cascade, post hoc on Exp 1, is confirmed on held-out items:** 75.5 vs 65.5 (44 : 24, p = 0.021) and 47.5 vs 33.0 (43 : 14, p = 0.0002); complementary vs strict 17 : 1 and 26 : 3 (p < 1e-3). Strict vs IO is again not significant (43 : 35, 29 : 24).
* Format repair: 66 complementary and 10 strict replies were retried; first-pass vs final accuracy CWQ complementary 44.0 → 47.0, strict 33.5 → 35.5; WebQSP 77.0 → 77.5 (complementary), no change (strict). The held-out conclusions hold with first-pass scores.
* Manuscript consequence (R2-6, R5 8/10, R2 Maj 1): report the held-out replication (the cascade is no longer post hoc); do not add the evidence-aware predictor as a contribution; the self-reported SOURCE field stays a limitation.

**H12 — DCM overlay read path on real conversations (exploratory, pre-registered ~13:10 UTC; `v3_dcm_overlay_real.json`; finished 17:17 UTC).** Shipped write path (dedup + regex router) plus the dedup guard, read through the capped overlay (k = 20, at most 5 superseded entries; mean 0.4 in context) with the same cross-encoder re-rank as RAW-RAG-lite; same items, reader prompt and Qwen self-judge.

| Benchmark (n) | DCM-overlay | RAW-RAG-lite | flat (stored) | DCM (stored) | vs RAW-RAG-lite | vs stored DCM |
|---|---:|---:|---:|---:|---|---|
| LoCoMo answerable (307) | **37.8** | 37.1 | 34.5 | 34.2 | 6 : 4; +0.7 pp [−1.5, +2.8] (cluster) | 31 : 20 (p = 0.16) |
| LongMemEval-S (144) | 61.8 | 63.2 | 56.9 | 52.8 | 4 : 6 (p = 0.75); −1.4 pp | **20 : 7 (p = 0.019)** |

* **Pre-registered reading: "matched" to RAW-RAG-lite on both benchmarks** (CI covers 0 on LoCoMo, point estimate +0.7; McNemar n.s. on LongMemEval, point estimate −1.4 ≥ −2). The read-path fix recovers the H10 loss: on LongMemEval the overlay is 9.0 points above the stored DCM arm (20 : 7, p = 0.019, uncorrected).
* Subgroups (descriptive): LoCoMo temporal 38.1 vs 36.5 / 23.8 / 25.4 (overlay / RAW / flat / DCM, n = 63); LongMemEval knowledge-update 85.0 / 85.0 / 70.0 / 80.0 (n = 20), multi-session 53.1 / 62.5 / 37.5 / 37.5 (n = 32), temporal 34.4 / 31.2 / 31.2 / 21.9 (n = 32). Adversarial abstention on LoCoMo 94.0 % (same as RAW-RAG-lite).
* Manuscript consequence: replace "a reranked flat store is at least as accurate as DCM" (H10) with "with a history-preserving, re-ranked read path DCM matches the strongest flat baseline on real conversations (LoCoMo 37.8 vs 37.1; LongMemEval 61.8 vs 63.2), while keeping its conflict-resolution gains on update-heavy streams (C2, H11)". Still no accuracy gain on ordinary conversations; one reader, self-judge (luna re-judging not run for these arms).

**C2 — MemoryAgentBench FactConsolidation (third-party conflict benchmark; pre-registered in `WINNING_REGIMES_PREREGISTRATION.md`, plan and prompt per amendments 11 and 14; `qwen_dcm_factconsolidation_v3.json`; finished 16:42 UTC).** Sizes 6k (455 facts) and 32k (2,310 facts), 100 single-hop + 100 multi-hop counterfactual questions each, k = 20, sub-string EM against the newest value, Qwen reader with the benchmark's reference RAG prompt. DCM uses LLM-extracted open (subject | relation) slots; superseded entries are hidden (this is the shipped read path, not the H11 overlay).

| size | arm | active / inactive | single-hop | multi-hop |
|---|---|---|---:|---:|
| 6k | Flat-RAG | 455 / 0 | 96.0 | 5.0 |
| 6k | Flat-RAG + rerank | 455 / 0 | 90.0 | 12.0 |
| 6k | **DCM-Full + LLM slots** | 307 / 104 | **99.0** | **35.0** |
| 6k | DCM-Full + LLM slots + rerank | 307 / 104 | 98.0 | **51.0** |
| 32k | Flat-RAG | 2,310 / 0 | 87.0 | 6.0 |
| 32k | Flat-RAG + rerank | 2,310 / 0 | 89.0 | 5.0 |
| 32k | **DCM-Full + LLM slots** | 1,533 / 503 | **95.0** | **18.0** |
| 32k | DCM-Full + LLM slots + rerank | 1,533 / 503 | 94.0 | 19.0 |

* **Primary (single-hop, DCM-Full + LLM slots vs Flat-RAG, exact McNemar, Holm over the two sizes): met at 32k (9 : 1, p = 0.021, Holm p = 0.043), not met at 6k (3 : 0, p = 0.25; flat is already at 96 %).**
* Secondary, multi-hop (the two facts of a chain must both be the newest version): DCM 35.0 vs 5.0 at 6k (30 : 0, p = 2e-9) and 18.0 vs 6.0 at 32k (13 : 1, p = 0.002); with re-ranking in both arms 51.0 vs 12.0 (39 : 0) and 19.0 vs 5.0 (15 : 1). Single-hop with re-ranking in both arms: 9 : 1 (p = 0.02) at 6k, 7 : 2 (p = 0.18) at 32k.
* DCM never lost more than one question to flat in any of the eight paired comparisons. The flat store's single-hop accuracy falls from 96 to 87 % as the stream grows from 455 to 2,310 facts; DCM's from 99 to 95 %.
* Protocol finding (amendment 14): with our own reader prompt every arm refused 87-91 % of questions although the gold fact was retrieved (6k: single-hop 8-12 %, multi-hop 0-1 %); the reference prompt was adopted as the benchmark's protocol and checked only on 64k questions disjoint from the test sets (`fc_dev64k_promptcheck.json`). Arms, sizes, k and the test were fixed before the reference-prompt run.
* Limits: one reader (Qwen 27B, 4-bit), greedy decoding, one run; the LLM slot extractor is the same model as the reader; reader tokens per question were not logged for this run (both arms receive k = 20 facts); no comparison with the systems reported in the MemoryAgentBench paper (different readers and protocols), so state our numbers as an internal comparison on a third-party benchmark.
* Manuscript consequence (R2-7, R2-9, R4 Maj 3): this is the external conflict-resolution evidence the reviewers asked for. Claim: on a third-party benchmark built for conflicting updates, write-time consolidation answers more questions than the same flat store, significantly for single-hop at 32k and by a wide margin on multi-hop at both sizes; at 6k single-hop the flat store is already near ceiling.

**H11 — lossless overlay + cross-encoder re-rank on the blind consolidation benchmark (confirmatory, pre-registered ~13:10 UTC before the run; `qwen_dcm_blind_overlay_k3.json`, `_k12.json`; finished 15:35 UTC).** Superseded entries stay retrievable, tagged `[HISTORICAL/SUPERSEDED]`, at most `max(1, k // 4)` per context; 60 dense candidates re-ranked by the same cross-encoder as RAW-RAG-lite; **no oracle `historical` flag in any arm**; the baseline is the flat store with the same re-rank.

| k | arm | SH-update | MH-update | Historical | Retention | overall (240) | reader tokens |
|---|---|---:|---:|---:|---:|---:|---:|
| 3 | Flat-RAG + rerank | 83.8 | 12.5 | 100 | 65.0 | 74.2 | 214 |
| 3 | **overlay-capped (learned + guard)** | **95.0** | **25.0** | 92.5 | **90.0** | **82.9** | 224 |
| 3 | overlay-capped (regex + guard) | 85.0 | 15.0 | 95.0 | 77.5 | 76.2 | 218 |
| 3 | overlay-uncapped (learned + guard) | 85.0 | 12.5 | 90.0 | 80.0 | 75.4 | 228 |
| 12 | Flat-RAG + rerank | 91.2 | 55.0 | 97.5 | 100 | 89.2 | 495 |
| 12 | overlay-capped (learned + guard) | 97.5 | 60.0 | 85.0 | 97.5 | 89.6 | 525 |
| 12 | overlay-capped (regex + guard) | 97.5 | 47.5 | 95.0 | 100 | 89.6 | 507 |
| 12 | overlay-uncapped (learned + guard) | 98.8 | 62.5 | 90.0 | 100 | 91.7 | 546 |

* **Primary (current-state update accuracy, n = 120, Holm over the two k): met at k = 3, not met at k = 12.** k = 3: DCM-only 15 vs flat-only 1, exact p = 0.0005, Holm p = 0.001. k = 12: 14 vs 7, p = 0.19.
* Safety (pre-registered margin: within 10 points of Flat + rerank): k = 3 historical 92.5 vs 100 (−7.5, within), retention 90.0 vs 65.0 (+25.0; 10 : 0, p = 0.002); **k = 12 historical 85.0 vs 97.5 (−12.5, outside the margin; 0 : 5, p = 0.06)**, retention 97.5 vs 100 (within).
* Overall accuracy at k = 3: 82.9 vs 74.2 (25 : 4, p = 0.0001, secondary); at k = 12: 89.6 vs 89.2 (14 : 13).
* Compared with the old read path (§6.5b, superseded entries hidden, oracle-free history 62.5 / 50.0 %), the overlay recovers most of the history (92.5 / 85.0 %) while keeping the current-state gain at k = 3. The cap matters: the uncapped overlay loses the k = 3 gain (overall 8 : 5).
* Reading: consolidation pays off **when the context budget is tight** (k = 3: the flat store spends its three slots on stale versions; the consolidated store does not). With a generous budget (k = 12) a re-ranked flat store already places the newest version in context, and DCM's remaining effect is not significant, at a history cost of 12.5 points. One benchmark, one reader, greedy decoding.
* Manuscript consequence (R2-9, R4 Maj 3, R4 Spec 2): DCM's read path (overlay + re-rank) is a tested contribution **for tight context budgets**: state the k = 3 result with its k = 12 null and the k = 12 history cost; do not claim a gain at generous budgets.

**H8 — joint HDQA + DCM (120 luna-authored conversations over a real OpenAlex KG; `v3_joint_eval.json`; finished 14:18 UTC).** The full DCM arm reads with oracle-free history-aware retrieval (`retrieve_history_aware`: top-k active entries plus the entries they superseded and the 3 most similar inactive ones; no `historical` flag). Citation support is 100 % in every arm.

| System | rec. relevance % | stale-violating conversations % | history recovery % | tokens in |
|---|---:|---:|---:|---:|
| HDQA only | 3.7 | 10.8 | 0 | 1,607 |
| HDQA + flat memory | 97.0 | 1.7 | 88.3 | 2,350 |
| HDQA + DCM without supersession | 97.8 | 0.8 | 88.3 | 2,341 |
| **HDQA + full DCM** | **98.5** | 0.8 | **98.3** | 2,494 |
| HDQA + full transcript (reference) | 99.3 | 0 | 100 | 2,448 |
| HDQA(PPAP) + full DCM | 99.0 | 0.8 | 98.3 | 2,504 |

* **Primary not met (ceiling).** Stale-preference violations on the 90 S+T conversations: full DCM vs flat 1 : 2 discordant (p = 1.0), vs DCM without supersession 1 : 1 (p = 1.0). Flat memory already violates in only 1.7 % of conversations, so there was nothing to remove; the pre-registered MDE (16–21 pp) was far above the base rate.
* **Secondary, history recovery: full DCM 98.3 % vs 88.3 % for flat and for DCM without supersession (12 : 0 each, p = 0.0005; Holm over 2 = 0.001), oracle-free.** The gain is in the switch scenarios (100 vs 80 %); temporary 100 / 100; coexist 93.3 / 93.3. This is the first oracle-free history result where DCM is above flat (on the blind benchmark it was below: 62.5 / 50.0 vs 92.5 / 97.5, §6.5b); the difference is that here the superseded entry is reached through its `superseded_by` link from the current preference, and the store holds a few dozen entries, not hundreds.
* Relevance: full DCM 98.5 vs flat 97.0, +1.5 pp [−0.3, +4.2] (n.s.). False-forgetting control (type C, coexist): no loss (relevance 99.3 vs 99.3, history 93.3 vs 93.3).
* **Memory is necessary for the joint task:** HDQA alone 3.7 % relevance vs 98.5 % with DCM (+94.8 pp [+91.7, +97.3]; 118 : 0 on history).
* **Pre-registered reference reading applies:** the full transcript matches full DCM (relevance −0.8 pp [−2.8, +0.7], history 0 : 2) at about the same reader tokens (2,448 vs 2,494). On conversations of this length the memory machinery is justified by scale (bounded context as conversations grow), not by accuracy; the paper must not claim that DCM beats keeping the whole conversation here.
* PPAP inside the joint pipeline changes nothing (0 : 0 discordant on both measures).
* Manuscript consequence (R2 min 3, R4 Maj 1): HDQA and DCM compose without loss (100 % citation support, no false forgetting on C), DCM's supersession links give oracle-free history recovery (+10 pp, 12 : 0) over flat memory, and stale-preference violations are not a discriminating measure at this base rate. One demonstration, one generator (luna-authored conversations), one KG.

## 7. Five reader-reported discrepancies, checked against the raw files

All five are **confirmed**; two (dedup, attribution) were not in §0–§6 and one (dedup) is worse than reported.

| # | Reported discrepancy | Verdict | Evidence / fix |
|---|---|---|---|
| 1 | Provenance: 95.7 % "avoided false graph claim" vs 34.8 % validity | **Confirmed** (= F3) | `docs/revision/REVISION_RESULTS_SUMMARY.md:80` prints 95.7 % (= 1 − %FULL); `results/provenance_audit_90.json:28-30` has `source_label_valid_pct` 34.8 (8/23). Report 34.8 % (and n = 88) in the paper; call 95.7 % "not fully entailed by the graph". |
| 2 | 40 labelled duplicates but 220 merges | **Confirmed — 180 are false merges** | Replay of `_build_consolidation_benchmark` (`results/v2/dedup_audit.json`, `bench/analyze_v2_results.py::sec_dedup`): merges = 40 `duplicate` + **180 `background`**. The "background" distractors are one template (`X attended <w> session number N discussing quarterly milestone M`); cos ≥ 0.85 merges `…120…3` into `…121…4`. Dedup recall 100 % hid dedup **precision 18.2 %**. The headline −54.6 % KB / −67.5 % active is therefore mostly **lossy collapse of distinct facts**, not removal of redundancy; QA never asks about background facts, so the loss is unmeasured. Raising the threshold does not fix it (precision 69 % even at 0.97). Fix added: `FastDCMStore(dedup_guard=True)` refuses to merge facts with different numbers/ordinals/counters → 40 merges, precision 100 %, recall 100 % at every threshold 0.85–0.97. Caveat: the guard is a heuristic written after seeing the failure; on LoCoMo (no gold) it blocks 7 of 55 merges (55 → 48), including one real information loss (`I won my fourth video game tournament` merged into `…my first…`); most remaining merges are salutations/thanks. |
| 3 | 54.6 % storage reduction → ~0.7 % on LoCoMo | **Confirmed** | LoCoMo: 5,882 raw → 5,726 active (−2.7 %), 5,830 stored (−0.9 % entries), serialized KB 280.6 vs 282.5 (**−0.7 %**); LongMemEval-S −8.7 % active (1,829 writes). Real chat has few duplicates/conflicts, so compaction must be reported as a function of redundancy density, with synthetic numbers labelled as upper bounds. |
| 4 | Qwen decomposition vs relation-guided CoT not significant | **Confirmed, with nuance** | v2 (CoT 1024 tokens, n = 200): HDQA-strict beats CoT+RG with raw p = 0.031 (WebQSP) and 0.035 (CWQ) — **not significant after Holm over the two datasets (0.062 / 0.070)**. The decomposition effect itself (strict vs no-decomposition) is p = 0.29 / 0.17; the matched-budget test (Exp 7) is the pre-registered arbiter (`WINNING_REGIMES_PREREGISTRATION.md`). Wording: "comparable or better than", never "superior". |
| 5 | Diagnostic scripts rebuild retrieval differently | **Confirmed** | `bench/revision_diagnostics.py:384` calls `typed_retrieve(g, anchors, q["question"], encoder)` — one retrieval on the full question — then `prune(..., plan_size=…)` separately, whereas the pipeline retrieves per sub-question and merges (`colab_qwen_kgqa.py::_retrieve_and_prune`). Its stage attribution is thus a different system. Replacement: the v2 harness logs `gold_in_retrieved` / `gold_in_context` inside the shipped call; first-failure attribution (HDQA-strict, n = 200): WebQSP correct 72.0 / not retrieved 19.0 / pruned out 2.5 / in context but wrong-or-abstained 6.5; CWQ 34.0 / 35.0 / 2.5 / **28.5** (42 abstentions with the answer in context). **Pruning is a minor loss (2.5 %); retrieval misses and the strict reader dominate** — which is also why the cascade helps. See `R1_V2_RESULTS.md`. |

**Recommended framing (adopted):** central question = "how do read-time evidence selection and write-time consolidation affect reliability, coverage and efficiency of LLM knowledge systems?" with the three contributions listed by the reviewer (cross-backbone suppression/grounding policies; controlled retrieval–pruning–evidence-quality trade-offs; isolation of dedup vs supersession under constrained retrieval). This framing fits the evidence: it needs no superiority claim for decomposition, and it turns the dedup-precision finding and the conflict-detector CIs into results rather than defects.

---

## 8. Claim → evidence map: what the recorded numbers support in the response to reviewers

Written 2026-12-14 ~13:00 UTC from the files in `results/v2/` and `results/v3/` (numbers copied from §6–§7 above, which are regenerated from those files by `bench/analyze_v2_results.py`, `bench/analyze_v3_results.py` and `bench/strict_rescore.py`). **Not run (cut by the compute cap), therefore not used as evidence:** exp2 re-run — marked ⏳ (H5-H12, C2, MetaQA Exp 6 and Exp 6b, exp3 are done and used; blindhist was replaced by H11); each row says what the stage can add and which result would change the verdict. This section is revised when those files land (the dates of the revisions are in git).

Legend: ✅ the recorded numbers support the response as it would be worded · 🟡 they support a narrower or re-worded claim · 🔴 they do not support the claim; concede or drop it · ⏳ pending stage · ⚪ manuscript text, cannot be checked from the repo. "Edit" = the smallest manuscript change that keeps the claim inside the evidence.

How to word each concession (draft response-letter paragraphs and replacement sentences): `docs/revision/CONCESSIONS_PLAYBOOK.md`.

### 8.1 Reviewer #2 — Major

| # | Comment | What the recorded numbers say | Verdict | Edit |
|---|---|---|---|---|
| 1 | Single backbone | Three backbones (gpt-5.4-nano; gpt-6-luna n = 150; Qwen3.8-27B n = 100 and n = 200). **Complementary > strict replicates on all three:** luna +15.3 / +42.7 pp, Qwen n = 100 +14 / +14 pp (paired p ≤ 0.0022), Qwen n = 200 WebQSP 82.0 vs 72.0 (22:2) and CWQ 48.5 vs 34.0 (34:5), both p < 1e-4 (§6.1). Complementary beats the no-retrieval backbone (41:15, p = 0.0007; 44:15, p = 0.0002). **Does not replicate:** strict vs IO (35:29, p = 0.53; 35:35, p = 1.0). CWQ-complementary 48.5 is 42.5 under the format-strict convention (32.5 % of its replies lack `ANSWER:`); the strict canonical parser flips none of 16 + 7 contrasts (§6.8). | ✅ policy contrast · 🟡 "strict < IO" | State the policy contrast as cross-backbone; state "strict vs no-retrieval" as backbone- and convention-conditional (under exact-match conventions strict > IO, 70.5 vs 51.0, p = 1e-5, because containment credits parametric answers such as "Persian" for "Persian Language"); give both CWQ-complementary figures; disclose Q4_K_M, thinking off, luna is the same vendor as nano. |
| 2 | Filtering, entity linking | Exclusion audit: 0 of 1,628 / 3,531 / 1,079 items excluded by any criterion. **Predicted anchors do not drive the result:** Exp 4 strict 87.0 (question-derived anchors, n = 200) vs 86.2 (oracle anchors, n = 80). Earlier anchor-drop test (n = 60): no effect significant (all p ≥ 0.22). The linker links against the benchmark-supplied subgraph (not open-domain). ✅ **exp3 (n = 100 per dataset, §6.9):** a question-only linker (no benchmark topic entity; gold anchor found for 85 %) is within noise of the topic entities: WebQSP strict 69 vs 73 (7 : 3, p = 0.34), complementary 82 vs 87 (8 : 3, p = 0.23); CWQ 38 vs 37, 54 vs 53. Random 20 / 40 % anchor loss costs up to 6-8 pp (no cell Holm-significant over 12). | 🟡 | Estimand sentence (random 1,000-item sample of the unfiltered test split, seed 13); cite 87.0 vs 86.2 (Exp 4) and the exp3 question-only linker as controls; say differences below ~10 pp are not excluded at n = 100 and open-domain linking is untested. |
| 3 | `hops` / `max_rel` | Exp 2 (n = 60): accuracy differences all p ≥ 0.125. WebQSP pruned-context recall 76.7 % in all four settings while retrieved recall rises 76.7 → 91.7 %. **Own-pipeline stage logs (n = 200, strict):** WebQSP correct 72.0 / gold not retrieved 19.0 / retrieved but pruned out 2.5 / in context but wrong-or-abstained 6.5; CWQ 34.0 / 35.0 / 2.5 / 28.5 (42 abstentions with the answer in context). H5 (PPAP) null (§6.9): structure-preserving selection did not beat cross-encoder top-k on gold-in-context (4/9 cells, 0 Holm-significant). The exp2 re-run (n = 60 with retrieval statistics logged) was not run: it was last in the queue and did not fit the 72 CU cap; it would not have fixed the power problem. | 🟡 | Say the bounds are a budget/recall trade-off, not a validated optimum; the binding constraint is retrieval coverage and the strict reader (pruning is the first point of failure for only 2.5 % of questions); a structure-aware pruner did not help. Do not claim `(2, 12)` is optimal. |
| 4 | KGQAGen stress | Exp 4, predicted anchors, n = 200, set-EM: complete_random strict 87.0 vs dense 84.0 (7:1, p = 0.07); complete_hard 87.5 vs 84.0 (8:1, p = 0.039, uncorrected); proof75 76.5 vs 78.0 (7:10, p = 0.63); proof50 62.5 vs 65.5 (9:15, p = 0.31). Strict vs IO 119:1 in every regime, but dense over the same graph gets nearly the same lift. Complementary is never better than strict or dense under set-EM; under containment it looks up to 11 pp better only because 8–28 % of its replies have no `ANSWER:` field. Hard distractors are other questions' triples (disconnected from the anchors), so they do not test same-entity contradictions. | 🟡 | Report the table as is: an edge over dense only when the proof is complete and it is not robust to incomplete proofs; never quote containment numbers for Exp 4; say what the distractors do and do not test. |
| 5 | Lost-case decomposition | Verified 185/714 and 267/455 lost cases; own-pipeline attribution above; (v) wrong-answer override with sub-stages in `revision_diagnostics.json`. **Strict-first cascade (post hoc from stored arms):** WebQSP 80.0 vs strict 72.0 (16:0), vs IO 69.0 (39:17, p = 0.0046); CWQ 51.0 vs strict 34.0 (34:0), vs IO 34.0 (46:12); fallback used 31/200 and 96/200 (containment; the complementary half carries the format caveat). | ✅ | Stage × outcome matrix; add the cascade as the answer to "what is lost and what recovers it", labelled post hoc; "string present in context" ≠ "supporting evidence present". |
| 6 | Provenance | 88 LLM-audited items (auditor gpt-6-luna, same vendor as the generator, no human check): `graph` label fully entailed 75.7 % (CWQ 60 %); **`parametric` label valid 34.8 % (8/23), not 95.7 %** (corrected in `REVISION_RESULTS_SUMMARY.md`). Qwen omits `SOURCE:` on 34 % of complementary CWQ outputs (0 % on the OpenAI models). H6 done (retrieval-only predictor, no gain over the cascade). ✅ H9 (§6.9, counterfactual interventions on 130 held-out CWQ items): removing only the supporting triples drops the strict reader from 50.8 to 4.6 % (61 : 1) and it abstains instead of answering from memory (60 vs 16 % for complementary, 58 : 1); with an edited graph it never keeps the original answer (0 of 130; complementary 7 of 92 parsed, p = 0.016); H9c (follows the edit more) is an artefact of complementary format non-compliance (parsed-only 7 : 3, p = 0.34). | 🔴 → 🟡 | Narrow to "citation-index resolution + self-reported source, LLM-audited, n = 88"; replace 95.7 % by 34.8 %; the human annotation sheet exists but was not annotated, say so. Add H9 as controlled, non-self-reported evidence that strict answers depend on the retrieved triples (not a human audit, not a hallucination rate). |
| 7 | DCM write path | Regex router (shipped): blind P/R 55.8 / 24.2; on the independent luna set P = 0, R = 0 (false forgetting 1.5 %). Fine-tuned NLI (luna train set only): P 100, R 80.0–92.5, false forgetting 0 % on the luna test set — **but 25.9 % (145/560) on the blind benchmark**. | 🟡 | Specification text (⚪) + a table of the three detectors with their measured precision/recall/false-forgetting on three sets; neutral facts go to the preference cylinder by default (say so). |
| 8 | Independent judge | gpt-6-luna re-judge of the Qwen outputs: κ = 0.93 / 0.91 (LoCoMo), 0.90 / 0.96 (LongMemEval); **DCM vs flat unchanged:** LoCoMo 34.2 vs 34.5 (5:6, p = 1.0; CI of the difference [−1.3, +0.8] pp), LongMemEval 50.7 vs 56.2 (4:12, p = 0.077, MDE 7.9 pp). Preference type κ = 0.39 (n = 20). | ✅ with limits | The paper's headline figures (nano reader and judge, LongMemEval 69.2) were **not** re-judged; the audit covers the Qwen runs. No human annotation. Judge-failure bug (returned 0) fixed. |
| 9 | Consolidation measurement | **Blind benchmark, k = 12 (≈ 500 tokens):** Flat 87.9 vs DCM-Full (regex) 89.2 vs regex + guard 87.1 overall (n = 240): the shipped write path is indistinguishable from flat at a realistic budget; k = 3: Flat 68.8, DCM-Full 75.0. Learned classifier: recall 89.2 %, SH-update +11.3 pp over regex at k = 3 (9:0, p = 0.004), multi-hop 13:3 at k = 12 (p = 0.021), at **25.9 % false forgetting**. Closed-schema LLM extractor: P/R 100/100, 95.4 % at k = 12 (optimistic: the prompt names the benchmark's slots). **Real data:** LoCoMo store −0.7 % KB (280.6 vs 282.5), 104 of 5,882 entries retired by 80 superseding writes (1.8 %); LongMemEval −8.7 % active entries. **DCM vs flat accuracy:** LoCoMo −0.3 pp (cluster CI [−2.1, +1.7]); LongMemEval 52.8 vs 56.9 (4:10, p = 0.18). **Dedup:** 180 of 220 merges on the synthetic benchmark were false merges (precision 18.2 %); the guard gives 40 merges, precision 100 %, recall 100 %. **H10 (RAW-RAG-lite, §6.9):** a cross-encoder-reranked flat store at matched reader tokens scores 37.1 vs DCM 34.2 on LoCoMo (n.s.) and 63.2 vs 52.8 on LongMemEval (6:21, p = 0.006, exploratory). **H12:** with the overlay read path DCM matches it (37.8 vs 37.1; 61.8 vs 63.2) and beats the stored DCM on LongMemEval (20 : 7, p = 0.019). ✅ **FactConsolidation (third-party, §6.9 C2): DCM-Full + LLM slots vs Flat-RAG single-hop 95.0 vs 87.0 at 32k (9 : 1, Holm p = 0.043; 6k 99 vs 96, n.s.), multi-hop 35.0 vs 5.0 (30 : 0) and 18.0 vs 6.0 (13 : 1).** ✅ H11 overlay read path: wins at k = 3 (15 : 1, Holm p = 0.001), n.s. at k = 12. ✅ H7: only supersession passes the component rule (34 : 11, p = 0.001 at k = 3); cylinders, layers and link restriction are engineering choices. | 🔴 for the compaction claim on real chat · 🟢 for conflict-heavy streams (FactConsolidation, H11 k = 3) | Re-state consolidation as a conflict-resolution result on update-heavy streams (third-party FactConsolidation; blind benchmark at tight budgets), not an accuracy gain on ordinary conversations; label −54.6 % KB as an upper bound on a synthetic benchmark (real chat −0.7 %); report dedup precision and the guard; the 35–41 % of manuscript Table 15 must be reconciled with 2.7 % / 8.7 %. |
| 10 | Novelty | The numbers support re-scoping to an empirical study: relation-guided anchored retrieval raises **evidence coverage** over dense retrieval (CWQ gold-in-context 65.5 vs 56.5, 33:15, p = 0.013; 66.5 vs 55.5 at budget 1000, 36:14, p = 0.003) but the accuracy gain is n.s. (20:12, p = 0.22); on multi-hop MetaQA (non-Freebase KG, fresh items, predicted depth, equal budget, Exp 6b) it is significant: 3-hop 62.0 vs 42.0 (26 : 6, p = 0.0005); **decomposition has no measurable accuracy effect at matched budget** (34.0 vs 33.5; three Holm p = 1.0; MDE 5.7–6.9 pp). | 🟡 ⚪ | Claim coverage (retrieval) and policy (strict/complementary/cascade), not decomposition accuracy; position DCM as write-time canonicalization with a measured trade-off. |

### 8.2 Reviewer #2 — Minor, Reviewer #4, Reviewer #5

| Item | What the recorded numbers say | Verdict | Edit / pending |
|---|---|---|---|
| R2 min 1 variance | 3 repeat runs + 3 seeds, n = 150 CWQ: SD 0.38–0.77 pp, flip rates 8.7–14.7 % | ✅ | Report in the text. |
| R2 min 2 API failures | 0 empty predictions with `output_tokens == 0`; "empty with tokens > 0" treated as genuine abstention | ✅ | State the convention. |
| R2 min 3, R4 Maj 1 HDQA ↔ DCM coherence | ✅ H8 (§6.9): 120 conversations over an OpenAlex KG. Primary (stale-preference violations) **not met at ceiling** (flat 1.7 %; 1 : 2 and 1 : 1 discordant). Secondary: oracle-free history recovery **98.3 vs 88.3 % (12 : 0, p = 0.0005)** vs flat and vs DCM without supersession; no false forgetting on coexist; HDQA alone 3.7 % relevance vs 98.5 %; full transcript matches DCM at equal tokens. | 🟢 (demonstration) | State that HDQA and DCM compose without loss and that supersession links recover history (+10 pp); say that on short conversations the full transcript is as good, so memory is justified by scale; do not claim fewer stale violations. |
| R2 min 5 pruning diagnosis | When pruning hurts, gold dropped on 41.2 % (WebQSP) / 10.3 % (CWQ); 78 % / 81 % of kept triples have cross-encoder score < 0 | ✅ | Gold-string based (same caveat as item 5). |
| R4 Maj 2 "typed" retrieval | Exp 7: coverage benefit over dense (p = 0.013 / 0.003); no accuracy benefit; Exp 2/H5: budget, not traversal or structure, binds | 🟡 | Rename to relation-guided entity-anchored retrieval; add the formal traversal text (⚪). |
| R4 Maj 3 selective forgetting, single model/run | Three evaluation sets and four detector families (regex, learned NLI, closed-schema LLM, open-schema LLM: 47.1 P, 18.0 % false forgetting on the luna set); single reader backbone (Qwen3.8-27B) and one run per arm | 🟡 | Say "one backbone, one run, greedy" next to every DCM table; no variance estimate exists for DCM arms (greedy decoding). |
| R4 Spec 2 conflict accuracy, history recovery | History recovery of **85.0 %** (DCM-Full, old read path) uses a read-time oracle `historical` flag; the old oracle-free variant reached only 62.5 % (k = 3) / 50.0 % (k = 12) vs flat 92.5 / 97.5 %. ✅ **H11 overlay read path (no oracle): 92.5 % (k = 3) / 85.0 % (k = 12) vs 100 / 97.5 % for a re-ranked flat store, while current-state update accuracy rises at k = 3 (15 : 1, Holm p = 0.001; n.s. at k = 12).** H8: 98.3 vs 88.3 % oracle-free on the joint task. | 🟡 | Say the overlay keeps superseded entries retrievable and recovers most history without an oracle; history is still 7.5-12.5 points below a re-ranked flat store on the blind benchmark. |
| R4 Spec 3 conflict mechanism | Code explicit (same slot, or opposite polarity with subject-token overlap ≥ 0.60) and now tested on a non-circular set (luna, blind) | 🟡 | Write-up (⚪). |
| R4 Spec 4 `1.3×` heuristic | tiktoken calibration ratio 0.914 / 0.930 / 0.555 (KGQAGen QID sub-words) | ✅ | Replace the heuristic by the measured ratio. |
| R4 Spec 5 latency | 94.3 % of KGQAGen-SP dense and 99.2 % of KGQAGen-ret IO latencies are cache replays | ✅ | Describe the protocol; local Colab latency is not comparable to API latency. |
| R5 4 CoT vs decomposition | Fair CoT (1,024 tokens, non-compliance 0.5–5 %): **HDQA-strict beats CoT + relation-guided retrieval**, 72.0 vs 67.0 (14:4, p = 0.031) WebQSP, 34.0 vs 27.5 (23:10, p = 0.035) CWQ — **Holm over the two datasets 0.062 / 0.070** — and beats CoT + dense (44:19, p = 0.002; 23:12, p = 0.090). Decomposition itself: strict vs no-decomposition p = 0.29 / 0.17; Exp 7 null; 97/100 WebQSP items yield one sub-question; MetaQA Exp 6b (predicted depth, equal budget): strict vs no decomposition 2 : 2 (3-hop), 0 : 0 (2-hop) — the plan's measurable value is the hop-depth signal (94 % correct on 3-hop). HDQA costs two LLM calls. | 🟡 | "Comparable or better than", never "superior"; the gain over CoT comes from relation-guided retrieval and the two-call strict generator, not from decomposition. |
| R5 5 growth of retrieval | Exp 2 retrieved counts (75 → 498 triples) and the pruner-bound finding; complexity argument ⚪ | 🟡 | Cite the n = 60 Exp 2 counts; the exp2 re-run was not run (compute cap). |
| R5 6 pretrained cross-encoder | `hyperparameter_audit.md`: used unmodified | ✅ | State in §4.5. |
| R5 7 Wikidata IDs | Only token calibration is evidenced | 🟡 | Document the label + QID linearisation (⚪). |
| R5 8 self-reported SOURCE | Qwen omits `SOURCE:` on 34 % of complementary CWQ outputs; label validity 34.8 % (parametric) / 75.7 % (graph) | ✅ as a limitation | H6 (§6.9): a retrieval-only sufficiency predictor (AUC 0.72 held-out) does not beat the cascade (7 : 4, n.s.) and collapses to the complementary policy; keep SOURCE as a limitation. |
| R5 10 circularity of the sufficiency judgment | Graph- vs parametric-declared accuracy 88.8 / 86.4 vs 75.0 / 26.7; stage (iv)/(v) diagnostics. H6 done (retrieval-only predictor, AUC 0.72 held-out; no accuracy gain over the cascade). ✅ H9 (§6.9, counterfactual interventions on 130 held-out CWQ items): removing only the supporting triples drops the strict reader from 50.8 to 4.6 % (61 : 1) and it abstains instead of answering from memory (60 vs 16 % for complementary, 58 : 1); with an edited graph it never keeps the original answer (0 of 130; complementary 7 of 92 parsed, p = 0.016); H9c (follows the edit more) is an artefact of complementary format non-compliance (parsed-only 7 : 3, p = 0.34) | 🟡 | Explicit discussion; H9 answers the circularity point with an intervention rather than the model's own judgment: strict answers disappear when their supporting triples are removed. Not proof of faithfulness in general (synthetic edits, one dataset, one reader). |
| R5 11 external comparators | ✅ measured (amendments 16 and 17, §6.9). In distribution (WebQSP, CWQ) trained KG-RAG systems are more accurate: RoG and SubgraphRAG as released 8-14 pp above HDQA-cascade (all Holm p <= 0.002), and with the reader held fixed SubgraphRAG's retriever beats HDQA's retrieval by 14-19 pp (gold in context 97 / 74 vs 79 / 64 %). Out of distribution RoG (released checkpoint) collapses: HDQA 71 vs 32 on MetaQA 3-hop and 86 vs 11 on KGQAGen (Holm p < 1e-7), RoG retrieving no evidence. Against ToG on the same Qwen backbone: not distinguishable on WebQSP (75 vs 80), CWQ (45 vs 39) and KGQAGen (86 vs 81), better on MetaQA 3-hop (71 vs 51, Holm p = .0013), with 2-4x fewer LLM calls; post hoc, 0.21-0.35x its calls and 0.07-0.29x its generated tokens per correct answer on all four sets (W20). | 🔴 for parity with trained systems in distribution · ✅ for transfer and for the training-free comparison | Report all three comparisons with their tables; concede the in-distribution gap and attribute it to retrieval recall (P3); claim transfer to unseen graphs (P2) and parity-or-better with ToG at lower cost (P1); keep the provenance findings (strict right without evidence 4.7 / 0.7 % vs RoG 38.5 / 33.9 %; H9). |
| R5 1–3, 9, min | Framing, related work, contribution list, separation of method and results | ⚪ | The recommended framing in §7 fits the evidence (it needs no superiority claim for decomposition). |
| Editor | Point-by-point letter with an executive summary of major changes | ⚪ | Use §8.3. |

### 8.3 Executive summary the numbers allow (and the claims they do not)

**Can be claimed (with the numbers):** (positioning: training-free; trained KG-RAG systems are 8-14 pp more accurate on these in-distribution benchmarks, amendment 16, and the letter says so)

1. **The strict → complementary policy contrast is robust across backbones:** +10 to +43 pp on three backbones (Qwen CWQ +14.5 pp by containment, +8.5 pp format-strict), p < 1e-4 on Qwen n = 200; a strict-first cascade recovers most of it while keeping a graph-grounded answer when one exists (WebQSP 80.0 vs 72.0 strict, 16:0; CWQ 51.0 vs 34.0, 34:0; post hoc on Exp 1, **confirmed on held-out items 200-399 in Exp 9: cascade vs IO 75.5 vs 65.5, 44 : 24, p = 0.021; 47.5 vs 33.0, 43 : 14, p = 0.0002**).
2. **Relation-guided entity-anchored retrieval improves evidence coverage over matched-budget dense retrieval** on CWQ (+9 to +11 pp gold-in-context, p = 0.013 / 0.003) and, with complete evidence, strict answers beat dense on KGQAGen (8:1, p = 0.039 for hard distractors; 7:1, p = 0.07 for random).
3. **HDQA-strict is comparable to or better than a fair CoT + relation-guided comparator** (p ≈ 0.03 on both datasets, not Holm-significant over two).
4. **Where the failures are:** pruning is the first point of failure for only 2.5 % of questions on both datasets; retrieval misses (19.0 % of questions on WebQSP, 35.0 % on CWQ) and wrong answers or abstentions with the answer in context (6.5 %, 28.5 %) dominate.
5. **Write-time consolidation:** the dedup precision defect (18.2 %) is found, quantified and fixed on the benchmark by a guard; a learned classifier raises update recall from 24 % to 89 % (SH-update 9:0 at k = 3, multi-hop 13:3 at k = 12) at a measured false-forgetting cost; on real conversations DCM is not distinguishable from flat memory in accuracy (LoCoMo −0.3 pp, CI [−2.1, +1.7]; independent judge 34.2 vs 34.5).
6. **HDQA and DCM compose (H8, one demonstration):** 100 % citation support, no false forgetting, and oracle-free history recovery 98.3 vs 88.3 % for flat memory (12 : 0, p = 0.0005); HDQA alone reaches 3.7 % relevance vs 98.5 % with DCM.
7. **DCM's fixed read path wins at tight context budgets (H11, confirmatory):** with superseded entries kept and capped and a cross-encoder re-rank, current-state update accuracy beats a re-ranked flat store at k = 3 (15 : 1, Holm p = 0.001; overall 82.9 vs 74.2) with history within 7.5 points; at k = 12 the difference is not significant.
8. **On a third-party conflict benchmark DCM beats the same flat store (C2, confirmatory):** MemoryAgentBench FactConsolidation single-hop 95.0 vs 87.0 at 32k (9 : 1, Holm p = 0.043; 6k at ceiling, n.s.), multi-hop 35.0 vs 5.0 (6k, 30 : 0) and 18.0 vs 6.0 (32k, 13 : 1).
9. **Which DCM components matter (H7, pre-registered rule):** write-time supersession does (removing it costs 9.6 points at k = 3, p = 0.001); the cylinder split, layers and link restriction do not and are described as engineering choices.
10. **The strict reader's answers depend on the retrieved graph, shown by intervention rather than self-report (H9, exploratory, pre-registered):** removing only the supporting triples drops strict accuracy from 50.8 to 4.6 % (61 : 1, Holm p = 8e-17) and it abstains (60 %) instead of answering from memory (complementary 16 %, 58 : 1); against an edited graph it never keeps the original answer (0 of 130). The complementary reader rescues 22.3 % from memory, as designed.
11. **Relation-guided retrieval wins on multi-hop questions over a non-Freebase KG (Exp 6b, pre-registered, no oracle):** MetaQA 3-hop, fresh items, hop depth predicted from the plan (94 % correct), equal context budget: HDQA-strict 62.0 vs dense 42.0 % (26 : 6, exact p = 0.0005; gold-in-context 95 vs 80 %); 2-hop 98 vs 91 (7 : 0); the strict-first cascade reaches 71.0 % (31 : 2 vs dense). The gain comes from retrieval, not decomposition (strict = no decomposition, 2 : 2).
12. **Hygiene items are closed with numbers:** variance, API failures, token calibration, latency protocol, exclusion audit, judge agreement (κ 0.90–0.96).
13. **Training-free retrieval transfers where a trained KG-RAG system does not (P2, pre-registered, amendment 17):** on graphs RoG was not trained on, HDQA 71 vs 32 (MetaQA 3-hop) and 86 vs 11 (KGQAGen), Holm p < 1e-7; RoG's planned relation paths exist in neither graph.
14. **Parity-or-better with the main training-free method at a fraction of the cost (P1, pre-registered; efficiency post hoc):** vs ToG on the same Qwen backbone, not distinguishable on WebQSP, CWQ and KGQAGen and better on MetaQA 3-hop (71 vs 51, Holm p = .0013); per correct answer 0.21-0.35x its LLM calls and 0.07-0.29x its generated tokens on all four sets, worst case 5 calls vs 24, half as many wrong answers on CWQ and MetaQA (post hoc, W20).

**Cannot be claimed (the recorded numbers contradict or do not reach it):** decomposition improves accuracy (Exp 7 null at MDE ≈ 6–7 pp; MetaQA Exp 6b 2 : 2 at equal depth and budget); the MetaQA 3-hop figure of 75 % with an oracle hop count (use Exp 6b's 62 %); strict beats the no-retrieval backbone on accuracy (n.s. on Qwen under containment); "100 % conflict resolution, 0 % false forgetting" for the shipped router (55.8 / 24.2 blind, 0 / 0 luna) or for a learned detector off-distribution (25.9 %); DCM improves QA accuracy or compacts real conversations (−0.7 % KB on LoCoMo; accuracy null; with the overlay read path it matches a reranked flat store, H12, but does not beat it); consolidation preserves history without an oracle on the blind benchmark (62.5 % / 50.0 % vs 92.5 % / 97.5 % flat; on the joint benchmark it does, 98.3 vs 88.3 %); DCM reduces stale-preference violations in the joint task (ceiling, n.s.) or beats the full transcript there (it does not); accuracy parity with trained KG-RAG systems (RoG, SubgraphRAG are 8-14 pp higher on identical WebQSP / CWQ questions, amendment 16); structure-preserving pruning (H5 null); that the strict reader follows edited evidence more often than the complementary one (H9c, an artefact of format non-compliance); provenance labels as validated (34.8 % parametric validity, LLM-audited only); retrieval as good as a trained retriever in distribution (P3: SubgraphRAG 94 / 59 vs 75 / 45 with the same reader); superiority over ToG on WebQSP, CWQ or KGQAGen; fewer total tokens than ToG on MetaQA (+20 %), higher F1 than ToG beyond MetaQA under lenient matching, or any latency advantage (post hoc, W20).

### 8.4 What each pending stage can change

| Stage (pre-registered) | Addresses | Decision rule fixed in advance | Could change |
|---|---|---|---|
| ✅ `rawrag` H10 (RAW-RAG-lite, n = 407 LoCoMo + 144 LongMemEval), done | R2-9, R4 Maj 3 | If RAW-RAG-lite > DCM, write-time compaction is not what carries LoCoMo/LongMemEval accuracy; if ≤ DCM, report "matched", not a win | **Result:** RAW-RAG-lite > DCM on both (LoCoMo +2.9 pp n.s.; LongMemEval +10.4 pp, 6:21, p = 0.006 exploratory), so the first branch applies and the "no accuracy effect of compaction" sentence becomes "a reranked flat store is at least as accurate" |
| ✅ `ovreal` H12 (DCM overlay on the RAW-RAG-lite items), done | R2-9, R4 Maj 3 | "Matched" to RAW-RAG-lite if the CI covers 0 and the point estimate ≥ −2 pp; vs stored DCM exact McNemar | **Result:** matched on both (LoCoMo +0.7 [−1.5, +2.8]; LongMemEval −1.4, 4 : 6); vs stored DCM on LongMemEval 61.8 vs 52.8 (20 : 7, p = 0.019) |
| ✅ `v3joint` H8 (120 conversations), done | R2 min 3, R4 Maj 1 | Full DCM fewer stale-preference violations than flat and than DCM without supersession, exact McNemar, Holm over 2; type C = false-forgetting control; full transcript as reference | **Result:** primary not met (ceiling: flat 1.7 % violating; 1 : 2, 1 : 1); secondary history recovery 98.3 vs 88.3 % (12 : 0, p = 0.0005, oracle-free); no false forgetting; full transcript matches DCM at equal tokens (reference branch applies) |
| ✅ `v3dcmabl` H7 (eight configurations, k = 3 and 12), done | R2-9, R4 Maj 3 | A component keeps its novelty claim only if removing it lowers the metric by ≥ 3 points with p < 0.05; otherwise "engineering choice" | **Result:** supersession keeps its claim (34 : 11, p = 0.001 at k = 3); cylinder split (0 : 0), layers (4 : 7) and link restriction (4 : 3) are engineering choices |
| ✅ `v3exp9` H6 (evidence-aware source selection; held-out items 200-399), done | R2-6, R5 8/10, R2 Maj 1 | Success = significantly higher accuracy than the strict → complementary cascade or complementary alone, or equal within 2 pp with a lower non-graph-answer rate | **Result:** not met (identical to complementary, 0 : 0; 7 : 4 vs cascade). Held-out replication: complementary and cascade beat IO on both datasets (p ≤ 0.021) |
| ✅ `v3cf` H9 (counterfactual grounding; exploratory), done | R5 10, R2-6 | Holm over 3 (manipulation check, abstention on removed evidence, edit-induced follow rate) | **Result:** all three pass as specified (61 : 1; 58 : 1; 15 : 3, Holm p = 0.0075), but H9c does not survive a parsed-only sensitivity check (7 : 3, p = 0.34); H9a/H9b do (54 : 1; 31 : 1). Strict never keeps the original answer against an edited graph (0 / 130) |
| ✅ H11 blind overlay (replaces `blindhist`, amendment 11), done | R2-9, R4 Maj 3, R4 Spec 2 | Current-state update accuracy, overlay-capped learned vs Flat + rerank, Holm over k; history / retention within 10 points | **Result:** met at k = 3 (15 : 1, Holm p = 0.001; retention +25, history −7.5), not met at k = 12 (14 : 7, p = 0.19; history −12.5, outside the margin) |
| ✅ `fc` C2 (MemoryAgentBench FactConsolidation, 6k / 32k, k = 20, reference prompt), done | R2-7, R2-9, R4 Maj 3 | DCM-Full + LLM slots vs Flat-RAG single-hop, exact McNemar, Holm over sizes | **Result:** met at 32k (9 : 1, Holm p = 0.043), not at 6k (3 : 0, ceiling); multi-hop 30 : 0 and 13 : 1 (secondary) |
| ✅ `metaqa` Exp 6 (MetaQA 2-/3-hop, n = 100 each), done; ✅ Exp 6b (amendment 15), done | R2-1 generalisation beyond Freebase/Wikidata, R5-4 decomposition | descriptive; Exp 6b primary: HDQA-strict (predicted depth) vs budget-matched dense on fresh 3-hop items | **Result:** KG vs IO 96 vs 17 / 75 vs 24; 2-hop all retrieval arms at ceiling; 3-hop wins depend on an oracle hop count and a larger budget (fixed 2 hops: 29 %) -> **Exp 6b primary met:** predicted depth, equal budget, fresh items: HDQA-strict 62.0 vs dense 42.0 (26 : 6, exact p = 0.0005); decomposition vs none 2 : 2; cascade 71.0; complementary 28.0 (77 % format non-compliance) |
| ✅ External comparators (amendment 16), done | R5-11 | Holm over 6, HDQA-cascade vs RoG / SubgraphRAG (two readers) per dataset; better / worse / comparable (CI within ±5 pp) | **Result:** worse in all six (−7.8 to −14.2 pp, Holm p <= 0.002); evidence-supported accuracy also lower; the verdict for R5-11 changes from "not run" to a measured, conceded gap |
| ✅ Comprehensive comparators (amendments 17, 17a-17c), done | R5-11 | P1 HDQA-cascade vs ToG (Holm over 4), P2 vs RoG released out of distribution (Holm over 2), P3 HDQA vs SubgraphRAG retrieval with the same reader (Holm over 2) | **Result:** P3 worse on both (−19, −14 pp); P2 better on both (+39, +75 pp); P1 not distinguishable on WebQSP, CWQ and KGQAGen (KGQAGen after re-running a port fault, amendment 17c), better on MetaQA 3-hop (+20 pp) |
| ✅ `exp3` (anchor noise, n = 100), done; ⏳ `exp2` (hops / max_rel, n = 60), not run (compute cap) | R2-2, R2-3 | descriptive; no confirmatory family | **exp3 result:** question-only linker within noise of the topic entities (largest gap −5 pp, n.s.); random anchor loss up to −8 pp, no cell Holm-significant. The R2-2 verdict stays 🟡 (narrower claim, now with n = 100). exp2 stays at the earlier n = 60 run |

Not run in any case (limitations): GrailQA, QALD-10, BEAM, HaluMem, external KG-RAG comparators, human provenance audit, multi-user integration benchmark.
