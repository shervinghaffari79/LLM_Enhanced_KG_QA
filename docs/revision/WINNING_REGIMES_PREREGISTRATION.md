# Winning regimes: pre-registration for the four contested claims

Written **before** the Exp 7 / luna-conflict / multi-k FactConsolidation / learned-router results were seen (only the
pilot/v2 numbers in `R1_RESPONSE_VALIDATION_AUDIT.md` §6 existed). Disclosure of what was already seen: the regex router's 0/40 recall on the luna set, the zero-shot NLI result (P 32.8, R 97.5, FF 40 %) and tiny (n = 2–4) smoke runs of the new stages. Nothing else of the new stages. Nulls and losses will be reported with the same
prominence as wins. Instead of dropping a claim we **re-scope it to the regime where it is testable and state the regime in
the claim itself**; a claim that fails its pre-registered test in its regime is dropped from the paper.

Backbone: Qwen3.8-27B (UD-Q4_K_M, llama.cpp, thinking off) on one Colab L4 (A100 requested first: HTTP 503, unavailable).
gpt-6-luna is used only for (i) authoring the independent conflict sets and (ii) the pre-existing judge re-score
(OpenAI spend cap 4 USD; < 0.2 USD used so far). Exact McNemar for paired accuracy, Wilson 95 % CIs for rates, Holm correction
inside each primary family. All new test items are held out from anything used to design prompts/thresholds.

## C1. "Decomposition improves accuracy"  ->  "Decomposition improves evidence retrieval on compositional questions"

Known confound found in the v2 run: the adaptive budget grows with plan size (CWQ ≈1672 vs ≈1091 context tokens), so the earlier
gold-in-context gain may be a budget effect. **Exp 7** removes it.

* Data: CWQ items 200..400 of the seed-13 sample (Exp 1 used the first 200); plus MetaQA 2-/3-hop (Exp 6).
* Arms (strict policy, identical retrieval/pruner/generator): decomp and no-decomp at (a) adaptive budget, (b) fixed 600, (c) fixed 1000
  tokens; dense at matched budgets; IO.
* **Primary (pre-registered):** among plan ≥ 2 items, decomp vs no-decomp at the *same* budget, accuracy, three budgets, Holm over 3.
  Success = Holm p < 0.05 and decomp-only > no-decomp-only discordant pairs in at least two of three budgets.
* Secondary: gold-in-context (same comparison); MetaQA 3-hop hops=3 vs hops=2 plan; plan = 1 items must show no harm (we do not
  decompose single-hop questions; `plan=1` is the reference group).
* If primary fails: the paper claim becomes "decomposition is budget-neutral; its benefit is the adaptive budget" (reported as such).

## C2. "DCM improves QA, or compacts memory 35–41 %, on real data"  ->  "DCM resolves knowledge conflicts that flat RAG cannot, at equal accuracy elsewhere"

Observed so far: LoCoMo / LongMemEval show no accuracy gain (flat ≈ DCM; self-judged), compaction on real chat data is small
(≤ 6 % of writes superseded). The 35–41 % figure holds only on synthetic update-dense streams and is a **function of contradiction
density**, which we will report as a curve (superseded fraction vs. stream density), not a constant.

* Data: MemoryAgentBench FactConsolidation (third party; 6k/32k/64k), k ∈ {5, 20}, single- and multi-hop; Flat-RAG vs DCM (regex slots)
  vs DCM+LLM open slots (6k/32k only for LLM arms).
* **Primary:** DCM+LLM-slots vs Flat-RAG sub-EM on single-hop at k=20, sizes 6k and 32k, exact McNemar, Holm over 2.
  Success = Holm p < 0.05 in the DCM direction. Multi-hop and k=5 are secondary.
* Real-data safety criterion (already measured): DCM must not lose > 5 points on LoCoMo / LME vs Flat (CI covers 0).
* Blind consolidation (synthetic, hard negatives): history-aware retrieval vs LLM-extract at k=3, 12 on the "history" task
  (primary: history recovery ↑ without losing current-value accuracy; McNemar on the 40 history questions).

## C3. "100 % conflict resolution and 0 % false forgetting"  ->  rates with confidence intervals on an independent set

> **Status note (added after the results; the pre-registration text below is unchanged).** The luna set did *not* transfer: on the
> blind benchmark the regex router has P/R 55.8/24.2 with 4.1 % false forgetting (23/560), and the fine-tuned classifier trained on the luna
> set has P/R 42.5/89.2 with **25.9 % false forgetting (145/560)** (audit §6.5, §6.5b). "0 % false forgetting" must therefore not be
> claimed for any detector. Historical-recovery numbers of 85–92 % for the shipped arms rely on a read-time `historical` oracle;
> oracle-free history-aware retrieval recovers 62.5 % (k = 3) and 50.0 % (k = 12), against 92.5/97.5 % for the flat store (audit §6.5b).

* Data: 40 entities × 6 writes authored by gpt-6-luna (never saw our prompts/regexes), 8 slots, three hard-negative kinds.
  Replaces the original template-aligned benchmark for this claim.
* Report precision / recall / false forgetting with Wilson CIs for: regex router (shipped), closed-schema LLM extractor, open
  `subject|relation` extractor, and learned pair classifiers (below). **No claim of "100 %" survives unless the lower Wilson
  bound is reported next to it.**
* Learned detectors (bench/learned_conflict_router.py): zero-shot NLI (deberta-v3-base), NLI fine-tuned, BERT-base fine-tuned,
  trained on 48 entities × 12 *different* slots with different names (slot- and entity-disjoint from the test set; asserted in code);
  threshold fixed at 0.5 before looking at test numbers; 3 seeds.
* Caveat to be stated: the closed-schema prompt names the same 8 slots as the test set; the learned detectors are the slot-disjoint test.

## C4. "Strict mode beats the backbone"  ->  "Strict beats the backbone when the backbone lacks the knowledge; the cascade is the default otherwise"

Measured: on WebQSP/CWQ strict ≈ IO (p = 0.53 / 1.0; luna: strict < IO); only complementary mode / the cascade beat IO
(WebQSP 80.0 vs 69.0; CWQ 51.0 vs 34.0, post hoc). Strict does beat the backbone on KGQAGen long-tail (oracle anchors: 86.2 vs 23.8).

* **Primary:** KGQAGen stress (predicted anchors, n = 200, no oracle) — strict vs IO, exact McNemar; success = p < 0.05 and
  strict-only > IO-only.
* Cascade vs IO and vs strict: reported on Exp 1 (post hoc; clearly labelled) and re-tested on the held-out Exp 7 items
  (cascade is a *new* arm there only if derived from stored strict/complementary results; no new tuning).
* Wording rule: "strict" is claimed to beat the backbone only in the KGQAGen regime; "cascade" is claimed to beat it on WebQSP/CWQ.

## Stop rules / budget
CU cap 40 (balance floor 131.93), watchdog stops the session at the floor or "FINAL DONE". Queue order by value: luna conflict,
Exp 7, FactConsolidation, MetaQA, blind-history, Exp 2, Exp 3 (last; may be cut and will then be reported as not run).
