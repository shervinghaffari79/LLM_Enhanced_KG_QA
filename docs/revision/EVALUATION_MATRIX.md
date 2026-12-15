# Evaluation matrix: where the system wins, what was fixed, what is still running

Written 2026-12-14 ~13:20 UTC; H8 added 14:35, H11 15:45, C2 16:55, H12 17:25, H6 19:05, MetaQA 20:45, H7 21:50, Exp 6b 23:10, H9 00:15, exp3 01:15, external comparators 07:40 UTC. Numbers come from `results/v2/`, `results/v3/` and `R1_RESPONSE_VALIDATION_AUDIT.md` (sections cited). Fixes were pre-registered before their runs (`V3_PREREGISTRATION.md` H11, H12, amendment 11). Earlier results stay reported; a fix is shown next to the result that motivated it ("diagnosed → fixed → re-tested"). That is the reading reviewers asked for, and it carries less round-2 risk than leaving a known result out.

## 1. Where the system wins (recorded)

| # | Claim (regime stated in the claim) | Numbers | Source |
|---|---|---|---|
| W1 | **Strict graph-grounded answering beats the backbone when the backbone lacks the facts** (KGQAGen long-tail, question-derived anchors) | HDQA-strict 87.0 vs no-retrieval 28.0, 119:1 discordant pairs, p < 1e-30 (n = 200); pre-registered C4 primary **met** | audit §6.4 |
| W2 | **Strict beats matched dense retrieval when the evidence is complete** | 87.5 vs 84.0 with hard distractors (8:1, p = 0.039); 87.0 vs 84.0 random (7:1, p = 0.07) | audit §6.4 |
| W3 | **Graph-assisted answering beats the backbone on WebQSP / CWQ** | complementary vs IO 82.0 vs 69.0 (41:15, p = 0.0007), 48.5 vs 34.0 (44:15, p = 0.0002); strict-first cascade 80.0 vs 69.0 (39:17, p = 0.0046), 51.0 vs 34.0 (46:12) — cascade post hoc on Exp 1, **confirmed on held-out items 200-399 (Exp 9): complementary vs IO 77.5 vs 65.5 (43:19, p = 0.003), 47.0 vs 33.0 (42:14, p = 0.0002); cascade vs IO 75.5 vs 65.5 (44:24, p = 0.021), 47.5 vs 33.0 (43:14, p = 0.0002)** | audit §6.1, `R1_V2_RESULTS.md` |
| W4 | **The policy contrast replicates on three backbones** | complementary > strict: +15.3 / +42.7 pp (gpt-6-luna), +14 / +14 (Qwen n = 100), 82.0 vs 72.0 and 48.5 vs 34.0 (Qwen n = 200, p < 1e-4) | audit §1, §6.1 |
| W5 | **HDQA-strict beats retrieval-augmented chain-of-thought and dense RAG on WebQSP** | vs CoT + dense 72.0 vs 59.5 (44:19, p = 0.002); vs dense RAG 72.0 vs 61.0 (40:18, p = 0.005); vs CoT + relation-guided 72.0 vs 67.0 (14:4, p = 0.031; CWQ 23:10, p = 0.035) | audit §6.1 |
| W6 | **Under exact-match scoring strict beats the backbone on WebQSP and CWQ** | 70.5 vs 51.0 (58:19, p = 1e-5); 34.0 vs 21.0 (50:24, p = 0.003); the containment convention credits parametric near-misses ("Persian" for "Persian Language") | audit §6.8 |
| W7 | **Relation-guided entity-anchored retrieval finds more of the evidence than dense retrieval at the same budget** | CWQ gold-in-context 65.5 vs 56.5 (33:15, p = 0.013), 66.5 vs 55.5 at 1,000 tokens (36:14, p = 0.003) | audit §6.6 |
| W8 | **A learned write-path detector makes supersession useful** | update recall 24 % → 89 %; SH-update 92.5 vs 81.2 (9:0, p = 0.004, k = 3); multi-hop update 82.5 vs 57.5 (13:3, p = 0.021, k = 12); stale-answer rate on SH-update at k = 3: flat 20.0 %, regex DCM 11.2 %, learned 2.5 % | audit §6.5b |
| W9 | **The dedup guard removes false merges** | dedup precision 18.2 % → 100 % at recall 100 % (thresholds 0.85-0.97) | audit §7 item 2 |
| W10 | **DCM loses no accuracy against flat memory on LoCoMo** | −0.3 pp, cluster-bootstrap CI [−2.1, +1.7]; independent judge 34.2 vs 34.5 | audit §6.3, §6.8 |
| W11 | **The evaluation is judge-robust** | self-judge vs gpt-6-luna κ 0.90-0.96; strict canonical parser flips 0 of 23 contrasts | audit §6.8 |
| W12 | **HDQA + DCM compose, and DCM's supersession links recover history without an oracle** (joint task, 120 conversations, real OpenAlex KG) | history recovery 98.3 vs 88.3 % for flat memory and for DCM without supersession (12:0, p = 0.0005; switch scenarios 100 vs 80 %); 100 % citation support; no false forgetting on coexist; HDQA alone 3.7 % relevance vs 98.5 % with DCM. Primary (stale violations) not met at ceiling (flat 1.7 %); full transcript matches DCM at equal tokens | audit §6.9 H8 |
| W13 | **DCM's fixed read path beats a re-ranked flat store at tight context budgets** (blind consolidation benchmark, no oracle; pre-registered H11) | k = 3: current-state update 15:1 (Holm p = 0.001), overall 82.9 vs 74.2 (25:4), retention 90.0 vs 65.0, history 92.5 vs 100 (was 62.5 with the old read path). k = 12: 14:7 (p = 0.19, not met), history 85.0 vs 97.5 | audit §6.9 H11 |
| W14 | **On a third-party conflict benchmark DCM beats the same flat store** (MemoryAgentBench FactConsolidation, reference prompt, pre-registered C2) | single-hop 95.0 vs 87.0 at 32k (9:1, Holm p = 0.043; 6k 99 vs 96, ceiling); multi-hop 35.0 vs 5.0 (6k, 30:0), 18.0 vs 6.0 (32k, 13:1); with rerank in both arms 51.0 vs 12.0 (39:0) | audit §6.9 C2 |
| W15 | **With the fixed read path DCM matches the strongest flat baseline on real conversations** (pre-registered H12, "matched" reading) | LoCoMo 37.8 vs 37.1 (+0.7 pp [−1.5, +2.8]); LongMemEval 61.8 vs 63.2 (4:6); vs the original DCM read path on LongMemEval 61.8 vs 52.8 (20:7, p = 0.019) | audit §6.9 H12 |
| W16 | **Relation-guided retrieval wins on multi-hop questions over a second, non-Freebase KG, without an oracle** (MetaQA, fresh items, pre-registered amendment 15) | 3-hop HDQA-strict 62.0 vs budget-matched dense 42.0 (26:6, exact p = 0.0005; gold-in-context 95 vs 80 %), hop depth predicted from the plan (94 % correct); 2-hop 98.0 vs 91.0 (7:0, p = 0.016); cascade 71.0 (31:2 vs dense). Decomposition itself adds nothing (strict = no decomposition, 2:2) | audit §6.9 Exp 6b |
| W17 | **The strict reader's answers come from the retrieved graph, shown by intervention** (pre-registered H9, exploratory; 130 held-out CWQ items) | removing only the supporting triples: strict 50.8 → 4.6 % (61:1, Holm p = 8e-17) and it abstains 60 % vs 16 % for complementary (58:1); edited graph: strict keeps the original answer 0 / 130 (complementary 7 / 92 parsed, p = 0.016). Not claimed: "follows edits more" (H9c parsed-only 7:3, n.s.) | audit §6.9 H9 |
| W18 | **Training-free retrieval transfers to unseen graphs where a trained KG-RAG system does not** (pre-registered P2, amendment 17) | vs RoG as released on MetaQA 3-hop and KGQAGen: 71 vs 32 (45:6) and 86 vs 11 (75:0), Holm p < 1e-7; RoG's planned Freebase paths exist in neither graph (gold in evidence 0 % vs 95 / 99 %); mapping its relations to the graph's (our adaptation) reaches only 32 / 33 | audit §6.9 comprehensive comparators |
| W19 | **Parity-or-better with the main training-free method on the same backbone, at 2-4x fewer LLM calls** (pre-registered P1, amendment 17) | vs ToG (Qwen3.8-27B): WebQSP 75 vs 80, CWQ 45 vs 39 and KGQAGen 86 vs 81 not distinguishable; MetaQA 3-hop 71 vs 51 better (25:5, Holm p = .0013); 2.0-3.4 vs 5.6-11.8 calls per question; answer-bearing evidence 79 / 64 / 95 / 99 vs 71 / 40 / 35 / 89 %. Not claimed: better than ToG on WebQSP, CWQ or KGQAGen | audit §6.9 comprehensive comparators |
| W20 | **Cheaper per correct answer than the training-free baseline, with a bounded worst case and fewer wrong answers** (post hoc, exploratory; stored outputs, no new calls) | vs ToG on all four sets: 0.21-0.35x its LLM calls and 0.07-0.29x its generated tokens per correct answer (bootstrap CIs exclude 1); max 3-5 calls vs 17-24; total tokens 2.6-4.1x lower on WebQSP / CWQ / KGQAGen; wrong answers 31 vs 61 (CWQ) and 26 vs 49 (MetaQA), Holm p < .001; Hits@1 better on MetaQA and KGQAGen (49 vs 22, 98 vs 89). Not claimed: fewer total tokens on MetaQA (HDQA +20 %); higher F1 on WebQSP / CWQ / KGQAGen (holds under strict matching only); any efficiency edge over SubgraphRAG (its retriever cost was not metered) | `EXTERNAL_COMPARATORS.md` post-hoc profile; `v3_efficiency_profile.json` |

## 2. Gaps (research context and reviewers) → what was done → status

| Gap | Fix or test (small change) | Status |
|---|---|---|
| G1 gold-anchor inflation (R2-4) | question-derived anchors | done: 87.0 vs 86.2 with oracle anchors (W1) |
| G2 pruning breaks bridges (R5, R2 minor 5) | structure-preserving selector (PPAP, H5) | done: no gain (budget-neutral); pruning is the first failure for only 2.5 % of questions |
| G3 strict vs fallback | strict-first cascade as a real arm; exp9 adds an evidence-aware policy and **format repair** (`KGQA_FORMAT_RETRY=1`, amendment 11) | done: cascade and complementary confirmed on held-out items (W3); evidence-aware predictor no better than the cascade (H6 not met); format repair +3.0 pp on CWQ complementary |
| G4 unconditional decomposition | matched-budget control (Exp 7) | done: no accuracy effect; claim moved to coverage (W7) |
| G5 benchmark validity | containment, format-strict, set-EM and strict parser; KGQAGen as the long-tail benchmark; **MetaQA 2-/3-hop** (non-Freebase KG) | done: MetaQA KG vs IO +79 / +51 pp; the 3-hop retrieval win first used an oracle hop count, then **Exp 6b** (predicted depth, budget-matched, fresh sample; amendment 15) confirmed it without the oracle (W16; 62 vs 42, p = 0.0005) |
| G6/G7 write-time consolidation vs flat; history loss | **lossless overlay** (superseded entries kept, tagged, capped) **+ cross-encoder re-ranking** on the read path (H11 blind, H12 real) | done: W13 (H11 wins at k = 3, null at k = 12); W15 (H12 matched on real conversations) |
| G6 third-party conflict benchmark | **MemoryAgentBench FactConsolidation** 6k / 32k, k = 20, with re-ranked arms (pre-registered C2); reader = the benchmark's reference prompt (amendment 14: our prompt made Qwen refuse 87-91 % of questions in every arm) | done: W14 (primary met at 32k, ceiling at 6k) |
| G8 judge / quantisation | independent judge (W11) | done; quantisation control not run (limitation) |
| R2 min 3 / R4 Maj 1 HDQA + DCM integration | joint benchmark (H8, 120 conversations) | done: W12; primary at ceiling (not met), full transcript as good on short conversations |
| R2-9 / R4 Maj 3 component claims | eight-way DCM ablation (H7) | done: supersession keeps its claim; cylinders, layers, link restriction are engineering choices |
| R2-6 / R5-10 provenance and self-report | counterfactual grounding (H9) | done: W17 (strict answers vanish when their supporting triples are removed; abstains instead of using memory); H9c not robust |
| R2-2 entity-linking noise | exp3 at n = 100 | done: question-only linker within noise of the benchmark topic entities (WebQSP −4 / −5 pp n.s., CWQ +1 / +1); random anchor loss up to −8 pp, none Holm-significant |
| R5-11 external KG-RAG comparators | RoG and SubgraphRAG as released on our 800 questions (amendment 16); controlled retrieval vs SubgraphRAG, RoG out of distribution, ToG on the same backbone, n = 100 per set (amendment 17) | done, **mixed**: in distribution a measured **loss** (released systems 8-14 pp above; SubgraphRAG retrieval with our reader 14-19 pp above, gold in context 97 / 74 vs 79 / 64 %); out of distribution a **win** over RoG (MetaQA 3-hop 71 vs 32, KGQAGen 86 vs 11; RoG retrieves nothing); vs ToG not distinguishable on WebQSP / CWQ / KGQAGen, **better** on MetaQA 3-hop (71 vs 51), 2-4x fewer LLM calls |

## 3. Established benchmarks × system (status)

| Benchmark | HDQA result | DCM result | Pending |
|---|---|---|---|
| WebQSP (n = 200 + held-out 200) | W3 (held-out confirmed), W5, W6; vs RoG / SubgraphRAG: 77.8 vs 88.8-90.8 (loss) | – | – |
| CWQ (n = 200 + held-out 200) | W3 (held-out confirmed), W6, W7; vs RoG / SubgraphRAG: 49.2 vs 57.0-63.5 (loss) | – | – |
| KGQAGen-10k (n = 200) | W1, W2 | – | – |
| MetaQA 2-/3-hop | KG vs IO 96 vs 17 (2-hop), 75 vs 24 (3-hop); W16 (Exp 6b, no oracle, equal budget: 3-hop 62 vs dense 42, 2-hop 98 vs 91) | – | – |
| LoCoMo (307 + 100 adversarial) | – | W10, W15 (overlay 37.8 vs reranked flat 37.1) | – |
| LongMemEval-S (144) | – | W15 (overlay 61.8 vs reranked flat 63.2, matched; vs original DCM 20:7) | – |
| MemoryAgentBench FactConsolidation | – | W14 | – |
| Blind consolidation (720 writes / 240 Q) | – | W8, W9, W13; H7 ablation | – |
| Independent conflict set (gpt-6-luna) | – | learned detectors P 100, R 80-92.5, 0 % false forgetting | – |
| Joint HDQA + DCM (120 conversations) | HDQA alone 3.7 % relevance | W12 (history 98.3 vs 88.3) | – |

## 4. Intra-system modules (status)

| Module | Test | Result |
|---|---|---|
| Anchor linking | oracle vs predicted anchors (Exp 4); noise and a question-only linker (exp3, n = 100) | no detectable loss with predicted anchors (Exp 4; exp3 question-only linker, 85 % anchor recall); random anchor loss costs up to 8 pp (n.s. after Holm) |
| Relation-guided retrieval | vs dense at matched budget (Exp 7, Exp 1, Exp 6b) | W7 (coverage); W5 (WebQSP accuracy); W16 (MetaQA 3-hop accuracy) |
| Decomposition | matched budget (Exp 7); MetaQA at equal depth and budget (Exp 6b) | no accuracy effect (Exp 7; Exp 6b 2:2); its measurable use is the hop-depth signal (plan length, 94 % correct on 3-hop) |
| Pruner | PPAP vs cross-encoder (H5); stage attribution | budget-neutral; 2.5 % of first failures |
| Generation policy | strict / complementary / cascade / IO (Exp 1, exp9) | W1, W3, W4; held-out replication in exp9 |
| Source declaration | provenance audit; H6, H9 | label validity 34.8 % (parametric); H6: retrieval-only predictor (AUC 0.72) no better than the cascade; H9: interventions confirm strict answers depend on the graph (W17) |
| Dedup | precision / recall with and without guard | W9 |
| Supersession detector | regex / learned / LLM on three sets | W8; regex router template-bound |
| Read path | hide vs lossless overlay, re-ranking (H10, H11, H12) | H10 (re-ranking matters); H11: overlay + cap wins at k = 3 (W13), uncapped does not; H12: matched on real data (W15) |
| Supersession | H7 ablation | keeps its claim: removing it costs 9.6 points at k = 3 (34:11, p = 0.001) |
| Cylinders, layers, link restriction | H7 ablation | no detectable effect (0:0, 4:7, 4:3 at k = 3; n.s. at k = 12) -> engineering choices |
