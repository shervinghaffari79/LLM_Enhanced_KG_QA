
## External comparators on identical questions (amendment 16; RoG and SubgraphRAG as released)

Parse sanity check on the full test splits (our containment on parsed answers / gold anywhere in the raw output / published):

| system | dataset | n | parsed containment | raw-output hit | published |
|---|---|---:|---:|---:|---:|
| RoG | webqsp | 1628 | 86.9 | 86.2 | 85.7 |
| SubgraphRAG + gpt-4o-mini | webqsp | 1628 | 87.9 | 90.0 | – |
| SubgraphRAG + Llama-3.1-8B | webqsp | 1628 | 87.1 | 89.5 | – |
| RoG | cwq | 3531 | 62.8 | 61.7 | 62.6 |
| SubgraphRAG + gpt-4o-mini | cwq | 3531 | 62.0 | 68.7 | – |
| SubgraphRAG + Llama-3.1-8B | cwq | 3531 | 57.0 | 68.6 | – |

**WEBQSP**, n = 400 (Exp 1 items 0-199 + Exp 9 held-out items 200-399)

| system | acc % | evidence-supported acc % | gold in evidence % | raw-output hit % | median evidence chars |
|---|---:|---:|---:|---:|---:|
| HDQA-cascade | 77.8 | 72.0 | 78.8 |  |  |
| HDQA-complementary | 79.8 |  |  |  |  |
| HDQA-strict | 70.8 | 69.8 | 78.8 |  |  |
| RoG | 88.8 | 83.8 | 87.0 | 88.0 | 579 |
| SubgraphRAG + gpt-4o-mini | 90.8 | 87.8 | 94.5 | 92.2 | 6665 |
| SubgraphRAG + Llama-3.1-8B | 89.0 | 87.8 | 94.5 | 91.2 | 6665 |

| primary (Holm over 6) | HDQA-only : other-only | diff pp [95 % CI] | p | Holm p | reading |
|---|---|---|---:|---:|---|
| HDQA-cascade vs RoG | 26 : 70 | -11.0 [-15.8, -6.2] | 8.05e-06 | 2.41e-05 | worse |
| HDQA-cascade vs SubgraphRAG + gpt-4o-mini | 10 : 62 | -13.0 [-17.0, -9.0] | 2.69e-10 | 1.61e-09 | worse |
| HDQA-cascade vs SubgraphRAG + Llama-3.1-8B | 19 : 64 | -11.2 [-15.5, -7.0] | 7.39e-07 | 3.7e-06 | worse |

| secondary | a-only : b-only | diff pp | p |
|---|---|---:|---:|
| HDQA-complementary vs RoG | 29 : 65 | -9.0 | 0.000262 |
| HDQA-strict vs RoG | 20 : 92 | -18.0 | 3.19e-12 |
| evidence-supported: HDQA-cascade vs RoG | 31 : 78 | -11.8 | 7.73e-06 |
| HDQA-complementary vs SubgraphRAG + gpt-4o-mini | 10 : 54 | -11.0 | 2e-08 |
| HDQA-strict vs SubgraphRAG + gpt-4o-mini | 10 : 90 | -20.0 | 3.06e-17 |
| evidence-supported: HDQA-cascade vs SubgraphRAG + gpt-4o-mini | 11 : 74 | -15.8 | 1.29e-12 |
| HDQA-complementary vs SubgraphRAG + Llama-3.1-8B | 21 : 58 | -9.2 | 3.76e-05 |
| HDQA-strict vs SubgraphRAG + Llama-3.1-8B | 15 : 88 | -18.2 | 9.65e-14 |
| evidence-supported: HDQA-cascade vs SubgraphRAG + Llama-3.1-8B | 14 : 77 | -15.8 | 1.05e-11 |

**CWQ**, n = 400 (Exp 1 items 0-199 + Exp 9 held-out items 200-399)

| system | acc % | evidence-supported acc % | gold in evidence % | raw-output hit % | median evidence chars |
|---|---:|---:|---:|---:|---:|
| HDQA-cascade | 49.2 | 42.8 | 64.0 |  |  |
| HDQA-complementary | 47.8 |  |  |  |  |
| HDQA-strict | 34.8 | 34.5 | 64.0 |  |  |
| RoG | 63.5 | 53.8 | 71.2 | 62.8 | 989 |
| SubgraphRAG + gpt-4o-mini | 59.2 | 55.2 | 75.5 | 65.2 | 6504 |
| SubgraphRAG + Llama-3.1-8B | 57.0 | 53.5 | 75.5 | 67.0 | 6504 |

| primary (Holm over 6) | HDQA-only : other-only | diff pp [95 % CI] | p | Holm p | reading |
|---|---|---|---:|---:|---|
| HDQA-cascade vs RoG | 46 : 103 | -14.2 [-20.0, -8.2] | 3.45e-06 | 1.38e-05 | worse |
| HDQA-cascade vs SubgraphRAG + gpt-4o-mini | 25 : 65 | -10.0 [-14.5, -5.5] | 2.97e-05 | 5.93e-05 | worse |
| HDQA-cascade vs SubgraphRAG + Llama-3.1-8B | 32 : 63 | -7.8 [-12.2, -3.0] | 0.00192 | 0.00192 | worse |

| secondary | a-only : b-only | diff pp | p |
|---|---|---:|---:|
| HDQA-complementary vs RoG | 44 : 107 | -15.8 | 3.09e-07 |
| HDQA-strict vs RoG | 31 : 146 | -28.8 | 4.78e-19 |
| evidence-supported: HDQA-cascade vs RoG | 45 : 89 | -11.0 | 0.00018 |
| HDQA-complementary vs SubgraphRAG + gpt-4o-mini | 25 : 71 | -11.5 | 2.87e-06 |
| HDQA-strict vs SubgraphRAG + gpt-4o-mini | 13 : 111 | -24.5 | 1.46e-20 |
| evidence-supported: HDQA-cascade vs SubgraphRAG + gpt-4o-mini | 23 : 73 | -12.5 | 3.11e-07 |
| HDQA-complementary vs SubgraphRAG + Llama-3.1-8B | 30 : 67 | -9.2 | 0.000219 |
| HDQA-strict vs SubgraphRAG + Llama-3.1-8B | 17 : 106 | -22.2 | 6.65e-17 |
| evidence-supported: HDQA-cascade vs SubgraphRAG + Llama-3.1-8B | 28 : 71 | -10.8 | 1.83e-05 |

## Comprehensive comparator evaluation (amendments 17, 17a-17c; queue 17, 2026-12-15)

Same 100 items per set as the stored HDQA runs; every system sees the same subgraph and the same anchors; HDQA numbers are the stored
ones (no HDQA arm re-run). Paired exact McNemar; reading rule of amendment 16 (Holm p < .05 -> better / worse; else "comparable" if the
95 % paired CI lies within +-5 pp; else "not distinguishable at n = 100"). Analysis: `python3 -I bench/analyze_comparators.py`
(`results/v3/v3_comparators_summary.json`); raw runs `results/v3/cmp_{sgr,rog,tog}_*.json`. Backbone for HDQA, C-SGR and C-ToG: Qwen3.8-27B
(Q4, llama.cpp, greedy reader). Compute: 11.5 CU for queue 17 plus 2.2 CU for the ToG KGQAGen re-run (81.8 of 87 CU in total).

### P3 — retrieval only: HDQA retrieval vs SubgraphRAG's trained retriever, same Qwen reader and prompts, HDQA's token budget (Holm over 2)

| | WebQSP HDQA | WebQSP SGR | CWQ HDQA | CWQ SGR |
|---|---:|---:|---:|---:|
| cascade (primary) | 75 | **94** | 45 | **59** |
| discordant (HDQA only : SGR only) | | 0 : 19 | | 2 : 16 |
| Holm p / 95 % CI (HDQA - SGR) | | <.0001 / [-27, -11] | | .001 / [-22, -6] |
| verdict | | **HDQA worse** | | **HDQA worse** |
| strict | 67 | 86 (4 : 23, p = .0003) | 36 | 47 (5 : 16, p = .027) |
| gold in context | 79 | 97 | 64 | 74 |
| context tokens (mean) | 583 | 605 | 840 | 944 |
| SGR top-100 triples: cascade / strict / gold in context | | 95 / 88 / 98 | | 54 / 46 / 74 |

The reader is fixed, so the gap is retrieval recall. SubgraphRAG's retriever is trained on these datasets' training splits.

### P2 — out of distribution: HDQA vs RoG as released (`rmanluo/RoG`, trained on WebQSP + CWQ Freebase paths) (Holm over 2)

| | MetaQA 3-hop | KGQAGen |
|---|---:|---:|
| HDQA cascade | **71** | **86** |
| RoG as released | 32 | 11 |
| discordant (HDQA only : RoG only) | 45 : 6 | 75 : 0 |
| Holm p / 95 % CI (HDQA - RoG) | <1e-7 / [+27, +50] | <1e-21 / [+66, +83] |
| verdict | **HDQA better** | **HDQA better** |
| HDQA strict vs RoG | 62 (37 : 7, p < .0001) | 86 (75 : 0) |
| questions where RoG's planned relation paths exist in the graph | 0 % | 0 % |
| gold in evidence: HDQA / RoG | 95 / 0 | 99 / 0 |
| secondary, our adaptation (each planned relation mapped to the nearest graph relation, MiniLM): accuracy / paths found / gold in evidence | 32 / 62 % / 19 | 33 / 29 % / 27 |

Post-hoc sensitivity (not pre-registered): KGQAGen's primary metric is strict set EM and RoG answers with a list (2-3 lines on average);
scored with the lenient containment metric used for the other sets, HDQA 99, RoG 17, RoG with mapping 42. RoG's 32 % on MetaQA comes
entirely from parametric knowledge (no evidence retrieved).

### P1 — training-free, same backbone: HDQA vs ToG (port of `IDEA-FinAI/ToG@7ccbb92`; width 3, depth 3, its prompts and parsing) (Holm over 4)

| | WebQSP | CWQ | MetaQA 3-hop | KGQAGen |
|---|---:|---:|---:|---:|
| HDQA cascade | 75 | **45** | **71** | 86 |
| ToG | **80** | 39 | 51 | 81 (Wikidata mode, re-run) |
| discordant (HDQA only : ToG only) | 12 : 17 | 14 : 8 | 25 : 5 | 7 : 2 |
| Holm p / 95 % CI (HDQA - ToG) | .57 / [-15, +5] | .57 / [-3, +15] | **.0013** / [+10, +30] | .54 / [0, +11] |
| verdict | not distinguishable | not distinguishable | **HDQA better** | not distinguishable |
| HDQA strict vs ToG | 67 vs 80 (11 : 24, p = .04) | 36 vs 39 (10 : 13, p = .68) | 62 vs 51 (21 : 10, p = .07) | 86 vs 81 (7 : 2, p = .18) |
| ToG counting only answers in braces | 74 | 35 | 24 | 81 |
| gold in evidence: HDQA / ToG | 79 / 71 | 64 / 40 | 95 / 35 | 99 / 89 |
| LLM calls per question: HDQA / ToG | **2.2** / 6.9 | **2.8** / 11.8 | **3.4** / 6.9 | **2.0** / 5.6 |
| input tokens per question: HDQA / ToG | **1.4k** / 4.2k | **3.0k** / 6.7k | 5.3k / **3.5k** | **1.1k** / 3.9k |
| ToG answered by its no-evidence chain-of-thought fallback (depth exhausted) | 29 % | 59 % | 3 % | 1 % |
| ToG stopped at depth 2 with no candidates | 0 % | 2 % | 72 % | 3 % |

Holm over the four sets. Readings:
* WebQSP: ToG is ahead in accuracy but not distinguishably; its advantage comes from parametric answers (29 % of questions are
  answered by ToG's chain-of-thought fallback after the search runs out of depth, and the strict reader, which by design does not answer
  without evidence, is where the gap is significant before correction). HDQA's evidence contains the answer more often (79 vs 71).
* CWQ: HDQA is ahead but not distinguishably; ToG's search exhausts depth on 59 % of questions.
* MetaQA 3-hop: HDQA is better. 72 % of ToG runs stop at depth 2 with no candidates: ToG removes the reverse of the relation it just
  traversed, which is the step MetaQA's 3-hop questions need ("films that share a director with X": film -> director -> other films).
  This is ToG's design meeting this question type (amendment 17a (iv)), not a port fault. Counting only answers inside braces, as ToG's
  prompt asks, ToG scores 24.
* KGQAGen (valid re-run in ToG's Wikidata mode, amendment 17c): not distinguishable (86 vs 81, 7 : 2; CI [0, +11]); both retrieve the answer for most questions (99 vs 89 %); scored with the lenient containment metric ToG reaches 94 (post hoc).
* Cost: HDQA uses 2.5-4x fewer LLM calls on every set and fewer input tokens on WebQSP, CWQ and KGQAGen (more on MetaQA, where its 3-hop context is larger).
* **KGQAGen, first run invalid (amendment 17c):** our port first used ToG's Freebase mode; KGQAGen relations are Wikidata labels with
  property ids ("occupation (P106)"), which ToG's relation parser cannot match, so no relation was selected on any item (18 %, all from
  the no-evidence fallback). That run is kept as `cmp_tog_kgqagen_INVALID_freebase_mode.json` and used for nothing; the table reports the
  re-run in ToG's own Wikidata mode (`ToGWiki`; smoke check 4 / 4 with evidence; 0 LLM errors). Reporting the invalid 18 % would have
  overstated HDQA's margin by 63 pp.

### Summary for R5-11

Trained KG-RAG systems are more accurate than HDQA on the benchmarks they were trained on (amendment 16; P3 shows the gap is retrieval
recall), and they do not transfer: on a movie KB and a Wikidata-derived set, RoG's learned relation plans retrieve nothing and HDQA is
39-75 pp more accurate. Against the training-free same-backbone baseline (ToG), HDQA is not distinguishable on WebQSP, CWQ and KGQAGen
and better on MetaQA 3-hop, with 2.5-4x fewer LLM calls and more answer-bearing evidence on every set. Not run: SubgraphRAG out of
distribution (no released retriever checkpoint).
