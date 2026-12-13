# IP&M Major Revision Master Plan

> [!CAUTION]
> **Primary Rejection Risk (Reviewer #2 Concluding Remarks):** *"The main weakness lies in the DCM conversational memory subsystem: architectural novelty is incremental, key operational mechanisms are underspecified, and memory evaluation suffers from self-judge reliability risks... If critical memory-related concerns remain unresolved in the revised version, further rejection cannot be ruled out in the second round of review."*

All three reviewers value the empirical rigor of the HDQA paired ablations and candid reporting of negative findings (strict-grounding losses and pruning cost), but converge on **four overarching revision pillars**:
1. **DCM Memory Rigor & Honesty** (R2 Maj #7–#10, R4 Maj #1 & #3, R4 Spec #2–#3): Specify the write path, non-preference fact storage, conflict/temporal criteria, independent judging, conflict-detection & dedup-vs-supersession validation, and tone down architectural novelty claims.
2. **Coherent Framing & Method/Result Separation** (R2 Maj #10, R2 Min #3, R4 Maj #1–#2, R4 Spec #1, R5 Maj #1–#3, #5, #9–#11): Clarify the unifying external-state objective (and explicitly scope HDQA + DCM as separately evaluated subsystems), distinguish KGQA vs. open-domain fallback, clean up Related Work, separate Methodology from Implementation/Results, and accurately frame/name relation-guided ("typed") retrieval and prompt-based decomposition.
3. **Diagnostic Depth on Existing Data (Zero API Cost)** (R2 Maj #2, #5, R2 Min #1–#2, #5): Decompose the 185/267 strict-grounding "Lost" cases into 5 pipeline stages (including wrong-answer override), diagnose why pruning hurts accuracy, report exact WebQSP/CWQ filtering counts, bound API-failure rates from Modal logs, and document the existing repeat-run variance study.
4. **Focused New Empirical Stress Tests (Targeted Low-Cost Runs)** (R2 Maj #1–#4, #6, #8–#9, R4 Maj #3, R4 Spec #2, R5 Maj #4, #8): Cross-backbone replication (1 alternative LLM family/tier), downstream accuracy for higher `hops`/`max_rel`, entity-linking noise test, KGQAGen incomplete-proof/hard-distractor stress test, provenance/source-label audit, CoT decomposition comparator, and independent-judge + consolidation ablation on DCM.

---

## 1. Priority Tiers & Effort Breakdown

### P0 — Critical / Acceptance-Blocking Workstreams

| ID | Workstream | Reviewer Items Addressed | Effort Type | Estimated Effort |
|---|---|---|---|---|
| **W1** | **DCM Specification, Independent Judge & Conflict/Ablation Validation** | R2 Maj #7, #8, #9, #10; R4 Maj #3; R4 Spec #2, #3 | Writing + New Exp. (medium) | **High** — Needs: (a) full write-path spec (utterance → cylinder/layer classification, neutral/non-preference facts, exact dedup/conflict/temporal rules, worked example); (b) explicit disclosure of LongMemEval-S self-judging; (c) independent judge re-scoring (e.g., `gpt-4.1-mini`/`gpt-4o` + human check on stratified subset) with Cohen's $\kappa$ / agreement; (d) conflict-detection precision/recall, false-forgetting rate, historical-recovery check, and dedup-only vs. supersession-only ablation; (e) clarifying active-entry count vs. persistent storage vs. prompt-token savings. |
| **W2** | **5-Stage Evidence Error Breakdown of Table 9 ("Lost" Cases) & Cross-Table Synthesis** | R2 Maj #5; R2 Min #5, #7 | **Zero-API Local Analysis** + Writing | **Low–Medium (~2–3 hrs)** — Computable directly from `KG_Enhanced_LLM 2` stored JSONs + local bi-encoder/cross-encoder: decompose all 185 WebQSP and 267 CWQ strict-Lost cases into (i) absent from subgraph, (ii) missed in traversal, (iii) dropped at recall/pruning, (iv) present in final context yet abstained, and (v) wrong answer caused by noisy triples overriding parametric knowledge. Link Table 9 ↔ Table 10 (coverage/selective accuracy) and Table 9 ↔ Table 8 (`Graph`/`Parametric`/`Mixed`), discuss residual complementary losses (47/89) and KGQAGen vs. Freebase `Gained` gap. |
| **W3** | **Focused Cross-Backbone Replication** | R2 Maj #1; R4 Maj #3; R5 Maj #8 | **New API Run** (targeted) | **Medium (~1–2 hrs, ~1,600–2,000 calls)** — Replicate `IO`, `Dense RAG`, `HDQA-strict`, and `HDQA-complementary` on a stratified $n=200$ subsample of WebQSP + $n=200$ CWQ (plus a partial DCM reader/judge slice) using a second backbone from a different capacity or model family (e.g., `gpt-4.1-mini` or an open-weight model such as Llama-3.3-70B / Qwen-2.5-72B / Gemini). Confirms whether the strict→complementary jump and source-declaration behavior transfer beyond `gpt-5.4-nano`. |
| **W4** | **Paper Framing, Unified Narrative & Contribution Recalibration** | R2 Maj #10; R2 Min #3; R4 Maj #1, #2; R5 Maj #1, #2, #3, #9 | Writing / Restructuring | **Medium (~4–6 hrs)** — Reframe Introduction & Section 2 around one crisp overarching research objective (controlling read-time and write-time external knowledge state under incomplete/noisy evidence), explicitly position strict vs. complementary answering between pure KGQA and KG-assisted open-domain QA, temper DCM architectural novelty to *empirical evaluation of write-time canonicalization and selective retirement*, state clearly that HDQA and DCM are evaluated independently (naming exact shared stack/code), clean Related Work (remove self-methodology/experimental results from §3; add multi-hop decomposition literature), and strictly separate Methodology (§4) from Implementation/Results (§5–§6). |

---

### P1 — High-Impact Targeted Experiments & Zero-Cost Audits

| ID | Workstream | Reviewer Items Addressed | Effort Type | Estimated Effort |
|---|---|---|---|---|
| **W5** | **Dataset Filtering Audit + Entity-Linking Noise Stress Test** | R2 Maj #2 | Zero-API Audit + **Small API Run** | **Low–Medium (~1–2 hrs, ~600 calls)** — (a) Zero-cost script on `RoG-webqsp` and `RoG-cwq` parquets to report exact counts/proportions excluded by each filter criterion and define the retained estimand; (b) Targeted $n=200$ test introducing controlled anchor corruption (e.g., 15% and 30% missing/noisy topic entities, or naive surface-string entity linking from question text) to quantify real-world linking degradation. |
| **W6** | **Downstream Accuracy Validation of Retrieval Bounds (`hops`, `max_rel`)** | R2 Maj #3; R4 Maj #2; R5 Maj #5 | **Small API Run** | **Low–Medium (~1–2 hrs, ~800–1,200 calls)** — Run end-to-end answering (`HDQA-strict` & `HDQA-complementary`) on $n=150$–$200$ WebQSP and CWQ comparing shipped `(hops=2, max_rel=12)` against `(hops=3, max_rel=12)` and `(hops=2, max_rel=20)` (and optionally `hops=4`), reporting accuracy, evidence size, input tokens, and latency. Also clarify why relation ranking bounds exponential branching ($O((d_{\text{cap}})^h)$ vs. $O(\bar{d}^h)$) and present all fixed thresholds as implementation choices. |
| **W7** | **KGQAGen-Retrieval Stress Test (Incomplete Proof + Hard Distractors)** | R2 Maj #4 | **Small API Run** | **Low–Medium (~1–2 hrs, ~600–800 calls)** — On $n=200$ KGQAGen questions, test (a) partial proof completeness (e.g., 75% / 50% of gold proof triples dropped) and (b) hard semantically-similar distractors (top-similar triples from other questions instead of uniform random pool), comparing `HDQA-strict`, `HDQA-complementary`, and `Dense RAG`. |
| **W8** | **Provenance & Self-Reported Source Audit** | R2 Maj #6; R5 Maj #8, #10 | Manual / Audited Sample + Writing | **Low–Medium (~2 hrs)** — Draw a stratified sample of $n=90$–$100$ answered questions across WebQSP, CWQ, and KGQAGen covering `Graph`, `Parametric`, and `Mixed` declarations; audit (a) claim-level entailment of cited triples and (b) agreement between model-declared `SOURCE` and objective evidence presence/answer groundedness. Also add explicit discussion of the circularity risk in sufficiency self-assessment (R5 #10) and narrow any remaining provenance prose accordingly. |
| **W9** | **Pruner Failure-Mode Diagnosis + CoT Decomposition Baseline** | R2 Min #5; R5 Maj #4, #11 | Zero-API Analysis + **Tiny API Run** | **Low (~1–2 hrs, ~400 calls)** — (a) Zero-cost analysis comparing `HDQA-strict` vs. `No pruning` on WebQSP/CWQ: measure how often pruning drops gold-bearing triples vs. retains low-score distractors, and expand §6.2 with coverage/selective-accuracy diagnosis; (b) Run a direct CoT-decomposition-then-answer baseline on $n=200$ WebQSP/CWQ (same backbone, same subgraph/budget) to address R5 #4 & #11 directly, and clarify that decomposition is a lightweight training-free prompt module whose value is empirical isolation rather than a novel parsing algorithm. |
| **W10** | **Zero-Cost Data Integrity & Variance Reporting** | R2 Min #1, #2; R4 Spec #5 | **Zero-API Local Analysis** | **Low (~1 hr)** — Extract exact statistics from the 4 already-stored `n=150` CWQ repeat/stochasticity JSONs (`benchmark_modal_cwq_20260814_045637/045707/051906/054751.json`), inspect the 7 error lines in `modal_webqsp.log` / `modal_cwq.log` to upper-bound API failures counted as abstentions, and document the exact latency measurement protocol (cache replay vs. live wall-clock, Modal parallel shards, API retry overhead). |

---

### P2 — Methodological Clarifications & Technical Refinements (Zero Compute)

| ID | Workstream | Reviewer Items Addressed | Action |
|---|---|---|---|
| **W11** | **Terminology & Component Clarifications** | R4 Spec #1, #4; R5 Maj #5, #6, #7, #10 | (a) Clarify or rename **"Typed Retrieval"** → e.g., **"Relation-Guided Entity-Anchored Retrieval"** (explaining clearly how relation-level semantic ranking differs from flat triple-embedding search and caps branching factor); (b) State upfront in §4.5 that `ms-marco-MiniLM-L-6-v2` is an **off-the-shelf pretrained** cross-encoder (no fine-tuning); (c) Explain explicitly how **Wikidata labels + Q/P IDs** in KGQAGen-10k are linearized and handled during retrieval vs. stripped during evaluation; (d) Justify Eq. (3) budget parameters ($B_0=600, \alpha=0.6, B_{\max}=2400$) as implementation choices and discuss the limitations of the `words × 1.3` token approximation vs. BPE tokenization (including a quick zero-cost calibration check using `tiktoken` on actual triples!). |

---

### P3 — Tables, Formatting, References, Language Polish & Response Letter (Zero Compute)

| ID | Workstream | Reviewer Items Addressed | Action |
|---|---|---|---|
| **W12** | **Tables, Cross-References, Consistency & Bibliographic Audit** | R2 Min #4, #6, #7; R4 Spec #6, #7; R5 Min #1, #2 + prior audit catches | Fix `Appendix Appendix C` (from `\usepackage[title]{appendix}` + manual "Appendix"), unify Table 8 row order (`Graph → Parametric → Mixed` for all 4 datasets), add Table 9→8 transition & interpret `Mixed`, fix Table 15 spacing between `o4-mini` and `Store`, define `SLAG` on first use, add citations for the expert-domain claim in §1, standardize all BibTeX entries (consistent DOIs/pages/venues in `sn-bibliography.bib`), fix the two minor consistency catches we found earlier (Appendix C $n=150$ disclosure vs. full $n=1000$ sweep; Table 11 KGQAGen output-containment `95.0` vs. `95.3`). |
| **W13** | **Full Academic English Copy-Edit** | R2 Min #8; R2 Grammar; R5 Min #3 | Line-by-line edit across all sections for academic register, conciseness, consistent terminology, and smooth transitions (fixing colloquialisms such as *"past a certain length it is worse than that"*). |
| **W14** | **Point-by-Point Response to Reviewers Letter** | Editor (Cong Wang) | Structured per the PLOS Computational Biology guidelines linked by the Associate Editor: executive summary of major changes, itemized responses to every comment of Reviewers #2, #4, and #5 with exact section/table/page pointers and quoted revised text, plus a tracked-changes / highlighted diff PDF. |

---

## 2. Experiment Effort & Cost Summary

| Category | Workstreams | API Calls (Est.) | Wall-Clock Time | Notes |
|---|---|---:|---:|---|
| **Zero-API Local Analyses** | W2 (5-stage Table 9 breakdown), W5a (dataset filter counts), W9a (pruner diagnosis), W10 (repeat-run SD + API-error bound + latency audit), W11 (`tiktoken` vs `1.3×` check) | **0** | ~2–3 hrs | Runs entirely on existing `KG_Enhanced_LLM 2` files + local CPU/MPS encoders. |
| **Targeted KGQA Runs (Modal/OpenAI)** | W3 (2nd backbone, $n=200\times 2$), W5b (entity-linking noise, $n=200$), W6 (downstream `hops`/`max_rel`, $n=150\times 2$), W7 (KGQAGen stress test, $n=200$), W9b (CoT comparator, $n=200$) | **~4,500–5,500 calls** | ~2–4 hrs (via Modal) | Cheap with `gpt-5.4-nano` / `gpt-4.1-mini` (likely **< \$15–\$25 total**). |
| **DCM Memory Validation** | W1 (independent judge on stratified LoCoMo/LongMemEval-S + FactConsolidation dedup-vs-supersession & conflict accuracy ablation) | **~500–1,500 calls** | ~1–3 hrs | **Depends on Decision #1 below** (whether raw LoCoMo/LongMemEval-S prediction files exist locally/elsewhere). |
| **Manual Audit + Manuscript Rewrite + Response Letter** | W4, W8, W11, W12, W13, W14 | **0** | ~1–2 days | Highest reviewer-impact investment alongside W1–W3. |

---

## 3. Complete 43-Item Reviewer Traceability Matrix

| Reviewer Comment | Priority | Workstream | Resolution Mode |
|---|---|---|---|
| **R2 Maj #1** Single LLM backbone (`gpt-5.4-nano`) | **P0** | W3 | Targeted 2nd-backbone replication ($n=200$ WebQSP/CWQ + partial DCM) |
| **R2 Maj #2** Dataset filtering & benchmark-provided topic entities | **P1** | W5 | Exact exclusion table (0-cost) + controlled entity-linking noise test |
| **R2 Maj #3** Retrieval bounds (`hops=2`, `max_rel=12`) unvalidated downstream | **P1** | W6 | Targeted downstream accuracy/tokens/latency comparison at higher bounds |
| **R2 Maj #4** Artificial KGQAGen-retrieval pool (always-complete proof) | **P1** | W7 | Stress test varying proof completeness + hard distractors |
| **R2 Maj #5** 5-stage error decomposition of Table 9 + cross-table links | **P0** | W2 | Exact 5-way breakdown (incl. wrong-answer override) + Table 9↔10↔8 synthesis |
| **R2 Maj #6** Provenance claims exceed citation resolution / self-reported source | **P1** | W8 | Audited stratified sample (claim entailment & source accuracy) + tighter claims |
| **R2 Maj #7** DCM write path & non-preference facts underspecified | **P0** | W1 | Full operational spec, extraction/routing/conflict/temporal rules, worked example |
| **R2 Maj #8** Memory judged accuracy uses self-judging (LoCoMo & LongMemEval-S) | **P0** | W1 | Explicit LongMemEval-S disclosure + independent judge/human audit with agreement |
| **R2 Maj #9** Memory consolidation sourcing, 35–41% compaction unit & ablation | **P0** | W1 | Clarify active vs. total storage + context tokens; dedup vs. supersession ablation |
| **R2 Maj #10** Limited DCM novelty; over-claiming innovation | **P0** | W1, W4 | Recalibrate Intro/§7/Conclusion claims to empirical consolidation & system integration |
| **R2 Min #1** Single-run uncertainty vs. repeat-run variability (~1 pp) | **P1** | W10 | Report exact details/SD from existing 4 `n=150` CWQ runs |
| **R2 Min #2** Bound WebQSP/CWQ API failures counted as abstentions | **P1** | W10 | Quantify/bound from `modal_webqsp.log` / `modal_cwq.log` |
| **R2 Min #3** Clarify HDQA–DCM integration vs. separate evaluation | **P0** | W4 | Explicit architectural & evaluation scope statement in §2 & §7 |
| **R2 Min #4** Fix `Appendix Appendix C` & consistent metric labels | **P3** | W12 | Global LaTeX cross-ref & table-label audit |
| **R2 Min #5** Expand pruning negative effect in §6.2 + diagnose cause | **P1** | W9 | Zero-cost dropped-gold vs. distractor-fill diagnostic + expand §6.2 |
| **R2 Min #6** Unify Table 8 row order across datasets | **P3** | W12 | Standardize `Graph → Parametric → Mixed` in all 4 blocks |
| **R2 Min #7** Strengthen Table 9 → Table 8 transition & interpret `Mixed` | **P0/P3** | W2, W12 | Add explicit transition + interpretive paragraph for `Mixed` |
| **R2 Min #8** English language polish | **P3** | W13 | Full manuscript copy-edit |
| **R4 Maj #1** Logical coherence between HDQA and DCM | **P0** | W4 | Unified external-state framing + explicit separation of evaluations |
| **R4 Maj #2** Methodological novelty/rigor (Typed Retrieval, hops, budget) | **P1/P2** | W4, W6, W11 | Formalize traversal/generation, justify budget, calibrate novelty claims |
| **R4 Maj #3** Validation of Selective Forgetting, single model, single run | **P0/P1** | W1, W3, W10 | Conflict/forgetting metrics + 2nd backbone + repeat-run variance table |
| **R4 Spec #1** "Typed Retrieval" is Semantic Relation Ranking | **P2** | W11 | Rename or explicitly define as relation-guided entity-anchored traversal |
| **R4 Spec #2** Selective forgetting needs conflict accuracy & history recovery | **P0** | W1 | Evaluate conflict precision/recall, false-update rate, history-pointer recovery |
| **R4 Spec #3** DCM conflict detection & temporal/contextual distinctions | **P0** | W1 | Specify exact `Canonicalizer` rules, attribute slots, and temporal boundaries |
| **R4 Spec #4** Rationale for budget params & `words × 1.3` token limit | **P2** | W11 | Implementation-choice framing + `tiktoken` calibration check on KG triples |
| **R4 Spec #5** Latency measurement protocol (Table 12 variance) | **P1** | W10 | Full protocol: cache replay, Modal parallelism, API latency/retry variance |
| **R4 Spec #6** Table 15 spacing (`o4-mini` vs. `Store`) | **P3** | W12 | Adjust LaTeX column separation/padding in Table 15 |
| **R4 Spec #7** Reference list formatting consistency | **P3** | W12 | Standardize all entries in `sn-bibliography.bib` |
| **R5 Maj #1** KGQA vs. open-domain QA framing | **P0** | W4 | Explicitly distinguish strict KGQA from KG-assisted QA with fallback |
| **R5 Maj #2** Related Work mixes self-methodology/results; lacks decomposition lit | **P0** | W4 | Strip own-method/results prose from §3; add multi-hop decomposition review |
| **R5 Maj #3** Main contributions & overarching objective unclear | **P0** | W4 | Sharp bulleted contribution list + central objective in §1–§2 |
| **R5 Maj #4** Decomposition novelty vs. CoT prompting baseline | **P1** | W9 | Add targeted CoT decomposition baseline + clarify engineering role |
| **R5 Maj #5** Exponential branching in multi-hop traversal | **P1/P2** | W6, W11 | Complexity analysis of per-node relation cap + downstream hop/cap data |
| **R5 Maj #6** Pretrained vs. fine-tuned cross-encoder | **P2** | W11 | State explicitly in §4.5 that `ms-marco-MiniLM-L-6-v2` is pretrained/frozen |
| **R5 Maj #7** Handling Wikidata IDs in retrieval & selection | **P2** | W11 | Document KGQAGen label+ID linearization in §4.4–§4.5 & §5.3 |
| **R5 Maj #8** Reliability of self-reported `SOURCE` across models | **P0/P1** | W3, W8 | Cross-backbone check + audited source-label agreement study |
| **R5 Maj #9** Separate implementation details & results from methodology | **P0** | W4 | Move empirical numbers/caveats out of §4 into §5–§6 & §8 |
| **R5 Maj #10** Circularity in LLM judging evidence sufficiency | **P1/P2** | W8, W11 | Explicit theoretical & empirical analysis (connecting to Table 9 category iv/v) |
| **R5 Maj #11** Evaluate components against external methods, not only ablations | **P1/P2** | W9, W4 | Add CoT comparator + clarify matched-budget dense RAG & non-equivalent SOTA bounds |
| **R5 Maj #12** Praise for comprehensive ablations | — | W14 | Acknowledge warmly in Response Letter |
| **R5 Min #1** Missing refs for expert-domain challenges in §1 | **P3** | W12 | Add grounded citations in §1 |
| **R5 Min #2** Define `SLAG` before first use | **P3** | W12 | Expand acronym on first mention in §1 |
| **R5 Min #3** English grammar & fluency polish | **P3** | W13 | Fix flagged sentence and polish entire manuscript |

---

## 4. Recommended Execution Order

1. **Phase 1 — Zero-Cost Diagnostics (Day 1, ~3 hrs)**: Run local scripts on `KG_Enhanced_LLM 2` for **W2** (Table 9 5-stage breakdown), **W5a** (exact WebQSP/CWQ filter stats), **W9a** (pruner dropped-gold vs. distractor diagnosis), **W10** (repeat-run SD, API-error log bound, latency protocol), and **W11** (`tiktoken` vs. `1.3×`).
2. **Phase 2 — DCM Memory Audit & Validation (Day 1–2, P0 Blocker)**: Execute **W1** (independent judge re-scoring on stratified LoCoMo/LongMemEval-S + dedup vs. supersession & conflict-detection accuracy/history-recovery experiments).
3. **Phase 3 — Targeted KGQA Stress Tests (Day 2, ~3–4 hrs via Modal)**: Run **W3** (2nd backbone), **W5b** (entity-linking noise), **W6** (downstream `hops`/`max_rel`), **W7** (KGQAGen partial-proof/hard-distractor), and **W9b** (CoT comparator), followed by **W8** (stratified provenance/source-label audit).
4. **Phase 4 — Manuscript Revision & Verification (Day 3)**: Apply **W4, W11, W12, W13** to `Anonymized-Manuscript-2026-09-16.tex`, regenerate any updated tables/figures, compile PDF with LaTeX, and verify zero warnings/broken refs.
5. **Phase 5 — Response Letter & Repo Sync (Day 3–4)**: Draft **W14** (detailed point-by-point Response Letter + highlighted diff), and commit/push all new scripts & results to `LLM_Enhanced_KG_QA`.

---

## 5. Confirmed Decisions (Locked In)

1. **DCM Memory Re-evaluation (W1 / P0)**: Build and run a fresh, fully reproducible DCM evaluation + ablation suite (stratified LoCoMo & LongMemEval-S + FactConsolidation dedup-only vs. supersession-only, conflict precision/recall, false-update rate, and history-pointer recovery) with raw per-question JSON outputs saved to the repo. **Cross-model judging safeguard**: keep reader and judge from *different model families* (e.g., `Qwen/Qwen3.8-27B` reader judged independently, plus stratified human/manual verification) so self-judging is completely eliminated.
2. **Second LLM Backbone & Compute (W3 / P0)**: Deploy **`Qwen/Qwen3.8-27B`** (or `Qwen/Qwen3.8-27B-FP8` if VRAM-optimal on A100/H100) on a fresh Google Colab GPU profile via `colab-cli`.
3. **Terminology Rename (W11 / R4 Spec #1)**: Rename *"Typed Retrieval"* / *"Typed Entity-Anchored Graph Retrieval"* to **"Relation-Guided Entity-Anchored Graph Retrieval"** consistently across the title, abstract, text, algorithms, tables, and figures.
4. **All New Stress Tests on Local `Qwen/Qwen3.8-27B` (W3, W5b, W6, W7, W9b)**: Run all new empirical tests on `Qwen/Qwen3.8-27B` on Colab GPU (zero OpenAI API spend), **including each experiment's matched Qwen baseline arm** (e.g., shipped `hops=2, max_rel=12` vs. higher bounds on Qwen; 0% vs. 15%/30% entity-linking noise on Qwen; 100% vs. 75%/50% proof completeness & hard distractors on Qwen; HDQA vs. CoT on Qwen) so every within-table comparison is strictly matched-backbone while also strengthening cross-backbone generalizability.
