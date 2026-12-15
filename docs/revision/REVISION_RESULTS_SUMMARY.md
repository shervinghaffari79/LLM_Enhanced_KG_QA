# IP&M Major Revision (R1) — Complete Experimental Results & Documentation

This document records all new code, empirical diagnostics, cross-backbone replications, stress tests, memory ablations, and independent cross-family judging completed in response to the Associate Editor and Reviewers #2, #4, and #5 for *Information Processing & Management* (IP&M).

---

## 1. Script-to-Artifact Provenance

| Script | Result Artifact(s) | Reviewer Items Addressed |
|---|---|---|
| `bench/revision_diagnostics.py` | `results/revision_diagnostics.json` | R2 Maj #2, R2 Maj #5, R2 Min #1–#2, R2 Min #5, R4 Spec #4–#5 |
| `bench/provenance_audit.py` | `results/provenance_audit_90.json` | R2 Maj #6, R5 Maj #8 |
| `bench/run_gpt6_luna_replication.py` | `results/gpt6_luna_replication.json` | R2 Maj #1, R4 Maj #3, R5 Maj #8 |
| `bench/colab_qwen_kgqa.py` | `results/qwen_exp1_5_cross_backbone_cot.json`<br>`results/qwen_exp2_retrieval_bounds.json`<br>`results/qwen_exp3_entity_linking.json`<br>`results/qwen_exp4_kgqagen_stress.json` | R2 Maj #1, #2, #3, #4; R5 Maj #4, #5, #8, #11 |
| `bench/colab_qwen_dcm.py` | `results/qwen_dcm_consolidation_ablation.json`<br>`results/qwen_dcm_consolidation_tight_k3.json`<br>`results/qwen_dcm_locomo.json`<br>`results/qwen_dcm_longmemeval.json` | R2 Maj #7, #8, #9; R4 Maj #3, Spec #2–#3 |
| `bench/judge_dcm_with_luna.py` | `results/dcm_independent_judge_summary.json` | R2 Maj #8 |

**Execution & Hardware Provenance:**
- **Primary KGQA backbone**: `gpt-5.4-nano` (`verbosity="low"`, `effort="low"`), frozen `all-MiniLM-L6-v2` bi-encoder, frozen `ms-marco-MiniLM-L-6-v2` cross-encoder.
- **2nd proprietary backbone & independent cross-family judge**: OpenAI `gpt-6-luna` (`max_completion_tokens=1024` for QA, `max_completion_tokens=256` for judging/entailment audits).
- **3rd open-weights backbone**: `Qwen/Qwen3.8-27B` (`unsloth/Qwen3.8-27B-GGUF`, `Qwen3.8-27B-UD-Q4_K_M.gguf`) served locally via CUDA `llama-server` (`-ngl 99 -fa on --cache-type-k q8_0 --cache-type-v q8_0 --reasoning-budget 0`) on Google Colab NVIDIA L4 (23 GB VRAM) and NVIDIA A100-SXM4-40GB.

---

## 2. Summary of Eight New Tables

### New Table 1 — Five-Stage Error Decomposition of Strict "Lost" Cases (R2 Maj #5)
Decomposes the 185 WebQSP and 267 CWQ questions answered correctly by `IO (no-KG)` (`gpt-5.4-nano`) that were lost under `HDQA-strict`:

| Failure Stage (Mutually Exclusive) | WebQSP ($n=185$) | CWQ ($n=267$) |
|---|---:|---:|
| (i) Gold answer absent in supplied subgraph (abstained) | 5 (2.7%) | 57 (21.3%) |
| (ii) Gold present in subgraph, missed during traversal (abstained) | 46 (24.9%) | 49 (18.4%) |
| (iii) Gold retrieved, dropped at recall/pruning step (abstained) | 14 (7.6%) | 9 (3.4%) |
| (iv) Gold present in final context, yet strict policy abstained | 57 (30.8%) | 119 (44.6%) |
| **(v) Wrong-answer override (noisy triples override parametric memory)** | **63 (34.1%)** | **33 (12.4%)** |
| *Total abstentions (i–iv) vs. Wrong-answer overrides (v)* | *122 (65.9%) vs. 63 (34.1%)* | *234 (87.6%) vs. 33 (12.4%)* |
| *Residual losses under Complementary policy (abstained / wrong)* | *47 (1 / 46)* | *89 (30 / 59)* |

- WebQSP residual complementary losses (47): declared `graph` = 36, `parametric` = 11.
- CWQ residual complementary losses (89): declared `graph` = 41, `parametric` = 33, `mixed` = 15.

---

### New Table 2 — Three-Backbone Cross-Family Generalization & CoT Comparator (R2 Maj #1, R5 Maj #4, #8, #11)

**Panel A — Cross-Backbone Source-Policy & Retrieval Transfer:**

| Backbone (Family) | Dataset ($n$) | IO | Dense RAG | HDQA-strict | HDQA-comp. | Comp. vs. Strict | Comp. vs. IO |
|---|---|---:|---:|---:|---:|---:|---:|
| `gpt-5.4-nano` (OpenAI) | WebQSP (1,000) | 71.4% | 56.2% | 69.3% | **85.5%** | **+16.2 pp** | +14.1 pp |
| `gpt-6-luna` (OpenAI) | WebQSP (150) | 74.0% | 58.7% | 68.7% | **84.0%** | **+15.3 pp** ($p=4.4\times 10^{-5}$) | +10.0 pp ($p=0.007$) |
| `Qwen/Qwen3.8-27B` (Qwen) | WebQSP (100) | 68.0% | 62.0% | 73.0% | **87.0%** | **+14.0 pp** ($p=0.0012$) | +19.0 pp ($p=0.0012$) |
| `gpt-5.4-nano` (OpenAI) | CWQ (1,000) | 45.5% | 23.4% | 29.1% | **58.9%** | **+29.8 pp** | +13.4 pp |
| `gpt-6-luna` (OpenAI) | CWQ (150) | 61.3% | 23.3% | 33.3% | **76.0%** | **+42.7 pp** ($p=2.2\times 10^{-14}$) | +14.7 pp ($p=0.0007$) |
| `Qwen/Qwen3.8-27B` (Qwen) | CWQ (100) | 35.0% | 35.0% | 39.0% | **53.0%** | **+14.0 pp** ($p=0.0022$) | +18.0 pp ($p=0.0027$) |

- **Knowledge interaction (`gpt-6-luna`, $n=150$)**: WebQSP strict Lost 29 / Gained 21 (Net $-8$) → Comp Lost 6 / Gained 21 (Net $+15$); CWQ strict Lost 55 / Gained 13 (Net $-42$) → Comp Lost 8 / Gained 30 (Net $+22$).
- **Knowledge interaction (`Qwen/Qwen3.8-27B`, $n=100$)**: WebQSP strict Lost 14 / Gained 19 (Net $+5$) → Comp Lost 6 / Gained 25 (Net $+19$); CWQ strict Lost 16 / Gained 20 (Net $+4$) → Comp Lost 7 / Gained 25 (Net $+18$).
- **Self-reported source compliance (R5 Maj #8)**: On `Qwen/Qwen3.8-27B` CWQ, 34.0% of complementary outputs omitted the `SOURCE:` line (vs. 0% on OpenAI models), directly illustrating model dependence of unconstrained self-reporting; when `graph` was declared, accuracy reached 88.8% (WebQSP) and 86.4% (CWQ) vs. 75.0% / 26.7% for `parametric`.

**Panel B — Chain-of-Thought (CoT) Decomposition Comparator (`Qwen/Qwen3.8-27B`, $n=100$):**

| Configuration (Strict Policy) | WebQSP Acc | WebQSP Ground. | CWQ Acc | CWQ Ground. |
|---|---:|---:|---:|---:|
| Dense RAG | 62.0% | 75.8% | 35.0% | 47.0% |
| CoT + Dense RAG | 65.0% | 63.2% | 39.0% | **24.1%** |
| CoT + Relation-Guided | 67.0% | 61.4% | **41.0%** | **33.8%** |
| **HDQA-strict (Explicit Decomp.)** | **73.0%** | **87.0%** | 39.0% | **48.6%** |

---

### New Table 3 — Stratified Claim-Level Provenance & Entailment Audit (R2 Maj #6, R5 Maj #8)
Audited by `gpt-6-luna` (a different model but the same vendor as the gpt-5.4-nano generator, so *not* cross-family) over 88 stratified `HDQA-complementary` predictions (30 WebQSP, 30 CWQ, 28 KGQAGen-ret):

| Self-Declared Source | $n$ | Full Entailment | Partial Entailment | No Entailment | Label Valid / Non-Overclaiming |
|---|---:|---:|---:|---:|---:|
| `graph` | 37 | **75.7%** (WebQSP 75.0%, CWQ 60.0%, KGQAGen 86.7%) | 18.9% | 5.4% | 75.7% full entailment |
| `mixed` | 28 | 21.4% | **75.0%** | 3.6% | **92.9%** valid |
| `parametric` | 23 | 4.3% | 60.9% | 34.8% | **34.8%** (8/23 have no graph entailment) |

> **Correction (R1 audit finding F3, checked against `results/provenance_audit_90.json`).** An earlier version of this table printed
> "95.7 % avoided false graph claim" for `parametric`; that number is 1 − %FULL (22/23 answers were not *fully* entailed), not label
> validity. The auditor's own `source_label_valid` for `parametric` is 34.8 % (8/23): 14/23 parametric-labelled answers were
> *partially* supported by the retrieved graph, so the "parametric" label under-reports graph use in 61 % of cases. The audit has
> n = 88 (not 90), the auditor (gpt-6-luna) shares a vendor with the generator, and no human check exists yet, so provenance
> claims must be worded as "LLM-audited, not human-validated".

---

### New Table 4 — Downstream Retrieval-Bound Validation (R2 Maj #3, R5 Maj #5)
`Qwen/Qwen3.8-27B` ($n=60$ per dataset):

| Dataset | Setting (`h`, `r`) | Avg. Retrieved | Retrieved Recall | Pruned Ctx Recall | Strict Acc | Comp. Acc | Input Tok (S / C) | p50 Lat (S / C) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| WebQSP | **Shipped (`2, 12`)** | **75.5** | 76.7% | **76.7%** | **75.0%** | **90.0%** | **1,105 / 1,219** | 9.90 / 11.10 s |
| WebQSP | `h=2, r=20` | 153.3 | 83.3% | 76.7% | 73.3% | 85.0% | 1,146 / 1,260 | 9.39 / 9.82 s |
| WebQSP | `h=3, r=12` | 216.6 | 88.3% | 76.7% | 70.0% | 83.3% | 1,121 / 1,235 | 8.62 / 10.92 s |
| WebQSP | `h=4, r=12` | 497.7 | 91.7% | 76.7% | 75.0% | 85.0% | 1,129 / 1,243 | 8.92 / 10.22 s |
| CWQ | **Shipped (`2, 12`)** | **152.7** | 68.3% | 66.7% | 41.7% | **56.7%** | **1,524 / 1,638** | 9.66 / 18.12 s |
| CWQ | `h=2, r=20` | 292.1 | 75.0% | **68.3%** | **43.3%** | 51.7% | 1,618 / 1,732 | 8.85 / 16.43 s |
| CWQ | `h=3, r=12` | 388.4 | 70.0% | 65.0% | 36.7% | 51.7% | 1,581 / 1,695 | 9.32 / 16.49 s |
| CWQ | `h=4, r=12` | 619.3 | 73.3% | 63.3% | 40.0% | 48.3% | 1,610 / 1,724 | 8.57 / 17.31 s |

---

### New Table 5 — Entity-Linking Noise & Open-Anchor Stress Test (R2 Maj #2)
`Qwen/Qwen3.8-27B` ($n=60$ per dataset):

| Dataset | Anchor Regime | Pruned Ctx Recall | HDQA-Strict (Cov.) | HDQA-Comp. (Cov.) |
|---|---|---:|---:|---:|
| WebQSP | Gold topic entities | 76.7% | 75.0% (88.3%) | **90.0%** (98.3%) |
| WebQSP | 20% anchor drop/noise | 80.0% | 75.0% (86.7%) | 85.0% (98.3%) |
| WebQSP | 40% anchor drop/noise | 73.3% | 70.0% (83.3%) | 83.3% (95.0%) |
| WebQSP | Predicted open anchors (no gold) | 75.0% | 73.3% (86.7%) | 85.0% (95.0%) |
| CWQ | Gold topic entities | 66.7% | 38.3% (53.3%) | 50.0% (88.3%) |
| CWQ | 20% anchor drop/noise | 55.0% | 33.3% (45.0%) | 43.3% (88.3%) |
| CWQ | 40% anchor drop/noise | 53.3% | 35.0% (41.7%) | 48.3% (90.0%) |
| CWQ | Predicted open anchors (no gold) | 60.0% | **40.0%** (50.0%) | **56.7%** (88.3%) |

---

### New Table 6 — KGQAGen-10k Incomplete-Proof & Hard-Distractor Stress Test (R2 Maj #4)
`Qwen/Qwen3.8-27B` ($n=80$, `IO` Strict Set EM = 23.8%):

| Regime (4k Pool) | Dense RAG EM (Tok) | HDQA-Strict EM (Tok) | HDQA-Comp. EM (Tok) | Strict vs. Dense |
|---|---:|---:|---:|---:|
| Complete proof + random | 78.8% (1,911) | **86.2%** (846) | 83.8% (960) | **+7.4 pp** |
| 75% proof + random | 72.5% (1,915) | **81.2%** (773) | 73.8% (887) | **+8.7 pp** |
| 50% proof + random | 61.2% (1,918) | **72.5%** (639) | 53.8% (753) | **+11.3 pp** |
| Complete proof + top-2k hard distractors | 78.8% (1,905) | **88.8%** (882) | 85.0% (996) | **+10.0 pp** |

---

### New Table 7 — Cross-Family Independent Judge Audit for DCM (R2 Maj #8)
`Qwen/Qwen3.8-27B` reader scored by both self-judge (`Qwen`) and independent cross-family judge (`gpt-6-luna`):

| Benchmark / Category | $n$ | Token-F1 | $J_{\text{self}}$ | $J_{\text{indep}}$ (`gpt-6-luna`) | Bias ($\Delta$) | Agreement | Cohen's $\kappa$ |
|---|---:|---:|---:|---:|---:|---:|---:|
| **LoCoMo (Overall)** | 213 | 21.59 | 29.11% | **30.05%** | $-0.94$ pp | **97.2%** | **0.932** |
| — `single_hop` | 109 | 34.14 | 44.04% | 44.04% | $0.00$ pp | 96.3% | 0.926 |
| — `temporal` | 42 | 14.20 | 21.43% | 23.81% | $-2.38$ pp | 97.6% | 0.932 |
| — `open_domain` | 25 | 4.94 | 12.00% | 16.00% | $-4.00$ pp | 96.0% | 0.834 |
| — `multi_hop` | 37 | 4.26 | 5.41% | 5.41% | $0.00$ pp | 100.0% | 1.000 |
| — `adversarial` (abstention) | 60 | n/a | **90.0%** | n/a | — | — | — |
| **LongMemEval-S (Overall)** | 144 | 33.10 | 53.47% | **52.08%** | $+1.39$ pp | **94.4%** | **0.889** |
| — `single-session-assistant` | 20 | 70.09 | 90.00% | 90.00% | $0.00$ pp | 100.0% | 1.000 |
| — `knowledge-update` | 20 | 53.32 | 80.00% | 80.00% | $0.00$ pp | 100.0% | 1.000 |
| — `single-session-user` | 20 | 61.68 | 75.00% | 75.00% | $0.00$ pp | 100.0% | 1.000 |
| — `multi-session` | 32 | 12.04 | 37.50% | 40.62% | $-3.12$ pp | 96.9% | 0.934 |
| — `temporal-reasoning` | 32 | 13.97 | 28.12% | 28.12% | $0.00$ pp | 93.8% | 0.845 |
| — **`single-session-preference`** | 20 | 11.65 | **35.00%** | **20.00%** | **$+15.00$ pp** | **75.0%** | **0.390** |

---

### New Table 8 — Four-Arm Write-Time Consolidation Ablation (R2 Maj #9, R4 Spec #2–#3)
415 raw writes, 100 QA items (`Qwen/Qwen3.8-27B`) evaluated at both tight (`top_k=3`) and generous (`top_k=12`) retrieval budgets:

| Arm | Active / Total Entries | Disk Footprint (KB) | Active Tokens | Conflict P / R | False Forget | Tight `k=3` SH / Pol / **MH** / Hist | Generous `k=12` SH / Pol / MH / Hist |
|---|---|---:|---:|---:|---:|---|---|
| Flat-RAG | 415 / 415 | 137.72 | 4,020 | 0 / 0 | 0.0% | 72.5 / 100 / **0.0** / 100 | 100 / 100 / 100 / 100 |
| DCM-Dedup-Only | 195 / 195 (-53.0%) | **62.28 (-54.8%)** | 1,479 | 0 / 0 | 0.0% | 97.5 / 100 / **10.0** / 100 | 100 / 100 / 100 / 100 |
| DCM-Supersession-Only | 315 / 415 (-24.1% act.) | 137.85 (0.0%) | 3,478 | **100 / 100** | **0.0%** | 97.5 / 100 / **100.0** / 100 | 97.5 / 100 / 100 / 95.0 |
| **DCM-Full** | **135 / 195 (-67.5% act.)** | **62.53 (-54.6%)** | **1,138 (-71.7%)** | **100 / 100** | **0.0%** | **97.5 / 100 / 100.0 / 100** | **100 / 100 / 100 / 100** |

---

## 3. Inline Quantitative Diagnostics

1. **Dataset Filtering Audit (R2 Maj #2)**: `RoG-webqsp` (1,628), `RoG-cwq` (3,531), and `KGQAGen-10k` (1,079) had **0 items (0.0%)** excluded by missing subgraph, gold answer, or topic entity; 100.0% anchor match rate; raw supplied-subgraph gold-answer coverage = **96.7%** (WebQSP), **80.1%** (CWQ), **99.9%** (KGQAGen-10k).
2. **Repeat-Run Variance & Zero-Token API Failure Proof (R2 Min #1–#2)**:
   - 3 runs on identical $n=150$ CWQ subset: `HDQA-strict` mean 30.89% (SD 0.38 pp, range 0.66 pp, flip rate 8.7%), `HDQA-comp.` mean 61.78% (SD 0.77 pp, range 1.34 pp, flip rate 14.7%), `IO` mean 48.22% (SD 1.92 pp, range 3.33 pp, flip rate 14.0%).
   - 3 sampling seeds (13, 29, 47; $n=150$ CWQ): SD 0.38 pp (`HDQA-strict`), 1.68 pp (`HDQA-comp.`), 4.73 pp (`IO`).
   - API failures: **0 / 1,000** (WebQSP/CWQ) and **0 / 1,079** (KGQAGen) empty predictions had `output_tokens == 0` (`explicit_api_errors = 0`).
3. **Token-Heuristic BPE Calibration (R4 Spec #4)**: `1.3 × word_count` vs. `o200k_base` BPE gives ratio **0.914** on WebQSP (13.40 vs. 15.14, bias $-1.74$, 57.8% underestimated), **0.930** on CWQ (12.66 vs. 14.14, bias $-1.48$, 55.4% underestimated), and **0.555** on KGQAGen-10k (15.12 vs. 27.24, bias $-12.13$, 100.0% underestimated due to Wikidata `(QID)` subword splitting).
4. **Latency Cache-Replay Audit (R4 Spec #5)**: Prompt-cache replay (`<0.5s`) accounts for **94.3%** of `KGQAGen-SP` Dense RAG and **99.2%** of `KGQAGen-ret.` IO latency entries in Table 12 (explaining the 0.5 s and 0.3 s p95 figures), whereas live WebQSP/CWQ HDQA runs have $\le 1.6\%$ sub-0.5 s replays.
5. **Pruning Failure-Mode Audit (R2 Min #5)**: When pruning hurts (`No pruning` wins 68 vs. 22 on WebQSP; 58 vs. 26 on CWQ), gold entities are dropped on **41.2%** (WebQSP) and **10.3%** (CWQ), whereas on **55.9%** (WebQSP) and **87.9%** (CWQ) the gold string remains present but multi-hop bridge triples are displaced while **78.1%** (WebQSP) and **81.4%** (CWQ) of kept triples have cross-encoder score $<0$ (**48.1%** / **51.6%** $<-5$).
