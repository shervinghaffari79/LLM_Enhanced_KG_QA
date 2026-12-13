# HDQA — publication tables

Every number states the answer-matching convention it was computed under. Conventions are defined in `bench/metric_defs.py`.

### Convention sensitivity — identical predictions, different rules

| Dataset | Configuration | containment_output (as run) | containment_answer | em_any_exact | em_set_strict |
|---|---|---|---|---|---|
| WebQSP | HDQA (full) | 69.3 | 69.3 | 68.4 | 47.4 |
| WebQSP | HDQA + complementary prompt | 86.2 | 85.5 | 80.0 | 49.2 |
| WebQSP | IO (no-KG) | 74.2 | 71.4 | 50.2 | 14.8 |
| CWQ | HDQA (full) | 29.1 | 29.1 | 28.6 | 20.8 |
| CWQ | HDQA + complementary prompt | 59.8 | 58.9 | 51.5 | 35.5 |
| CWQ | IO (no-KG) | 47.4 | 45.5 | 32.6 | 21.0 |
| KGQAGen-10k (LLM-SP) | HDQA (full) | 95.0 | 95.3 | 94.8 | 85.8 |
| KGQAGen-10k (LLM-SP) | HDQA + complementary prompt | 97.4 | 97.1 | 96.0 | 84.4 |
| KGQAGen-10k (LLM-SP) | IO (no-KG) | 51.3 | 49.7 | 42.1 | 35.3 |
| KGQAGen-10k (retrieval) | HDQA (full) | 95.0 | 95.2 | 94.8 | 86.1 |
| KGQAGen-10k (retrieval) | HDQA + complementary prompt | 97.3 | 97.3 | 96.5 | 84.9 |
| KGQAGen-10k (retrieval) | IO (no-KG) | 51.3 | 49.7 | 42.1 | 35.3 |

`containment_output` is the metric the runs recorded and the one the WebQSP/CWQ numbers use. `em_set_strict` is KGQAGen-10k's convention. The spread between them is larger than every effect measured in this study, which is why no table mixes them. All columns normalise trailing Wikidata identifiers before matching; without that step the KGQAGen strict-EM column reads 18.2 for HDQA and 35.3 for the parametric baseline, an artefact of which arm copies entity IDs out of the context.

### Accuracy — convention: `containment_answer`

| Configuration | WebQSP | CWQ | KGQAGen-10k (LLM-SP) | KGQAGen-10k (retrieval) |
|---|---|---|---|---|
| IO (no-KG) | 71.4 <sub>[68.5,74.1]</sub> | 45.5 <sub>[42.4,48.6]</sub> | 49.7 <sub>[46.7,52.7]</sub> | 49.7 <sub>[46.7,52.7]</sub> |
| w/o typed retrieval | 56.2 <sub>[53.1,59.2]</sub> | 23.4 <sub>[20.9,26.1]</sub> | 95.4 <sub>[93.9,96.5]</sub> | 79.4 <sub>[76.9,81.7]</sub> |
| w/o decomposition | 63.6 <sub>[60.6,66.5]</sub> | 25.1 <sub>[22.5,27.9]</sub> | — | — |
| HDQA (v1 fixed-budget pruner) | 68.8 <sub>[65.9,71.6]</sub> | 26.4 <sub>[23.8,29.2]</sub> | — | — |
| HDQA (full) | 69.3 <sub>[66.4,72.1]</sub> | 29.1 <sub>[26.4,32.0]</sub> | 95.3 <sub>[93.8,96.4]</sub> | 95.2 <sub>[93.7,96.3]</sub> |
| w/o pruning | 73.9 <sub>[71.1,76.5]</sub> | 32.3 <sub>[29.5,35.3]</sub> | — | — |
| **HDQA + complementary prompt** | 85.5 <sub>[83.2,87.5]</sub> | 58.9 <sub>[55.8,61.9]</sub> | 97.1 <sub>[96.0,98.0]</sub> | 97.3 <sub>[96.2,98.1]</sub> |

Wilson 95% intervals in brackets. All cells use `containment_answer`; see `bench/metric_defs.py`.

### Accuracy — convention: `em_set_strict`

| Configuration | WebQSP | CWQ | KGQAGen-10k (LLM-SP) | KGQAGen-10k (retrieval) |
|---|---|---|---|---|
| IO (no-KG) | 14.8 <sub>[12.7,17.1]</sub> | 21.0 <sub>[18.6,23.6]</sub> | 35.3 <sub>[32.5,38.2]</sub> | 35.3 <sub>[32.5,38.2]</sub> |
| w/o typed retrieval | 38.3 <sub>[35.3,41.4]</sub> | 16.0 <sub>[13.9,18.4]</sub> | 85.9 <sub>[83.7,87.9]</sub> | 70.7 <sub>[67.9,73.4]</sub> |
| w/o decomposition | 42.9 <sub>[39.9,46.0]</sub> | 18.4 <sub>[16.1,20.9]</sub> | — | — |
| HDQA (v1 fixed-budget pruner) | 46.3 <sub>[43.2,49.4]</sub> | 19.1 <sub>[16.8,21.7]</sub> | — | — |
| HDQA (full) | 47.4 <sub>[44.3,50.5]</sub> | 20.8 <sub>[18.4,23.4]</sub> | 85.8 <sub>[83.6,87.8]</sub> | 86.1 <sub>[83.9,88.0]</sub> |
| w/o pruning | 50.2 <sub>[47.1,53.3]</sub> | 24.0 <sub>[21.5,26.7]</sub> | — | — |
| **HDQA + complementary prompt** | 49.2 <sub>[46.1,52.3]</sub> | 35.5 <sub>[32.6,38.5]</sub> | 84.4 <sub>[82.1,86.5]</sub> | 84.9 <sub>[82.6,86.9]</sub> |

Wilson 95% intervals in brackets. All cells use `em_set_strict`; see `bench/metric_defs.py`.

### Ablation — paired McNemar, convention: `containment_answer`

| Variant | WebQSP Δ (pp) | p | CWQ Δ (pp) | p | KGQAGen-10k (LLM-SP) Δ (pp) | p | KGQAGen-10k (retrieval) Δ (pp) | p |
|---|---|---|---|---|---|---|---|---|
| IO (no-KG) | -2.1 | 0.284 | -16.4* | 2.4e-17 | +45.6* | 7.8e-103 | +45.5* | 1.3e-102 |
| w/o typed retrieval | +13.1* | 4.6e-14 | +5.7* | 2.8e-05 | -0.1 | 1.000 | +15.8* | 1.5e-33 |
| w/o decomposition | +5.7* | 1.1e-07 | +4.0* | 8.2e-05 | — | — | — | — |
| HDQA (v1 fixed-budget pruner) | +0.5 | 0.424 | +2.7* | 0.001 | — | — | — | — |
| w/o pruning | -4.6* | 2.1e-06 | -3.2* | 7.2e-04 | — | — | — | — |
| HDQA + complementary prompt | -16.2* | 7.9e-33 | -29.8* | 7.7e-64 | -1.9* | 3.3e-04 | -2.1* | 4.4e-05 |

Δ = reference minus variant: positive means the component helps. * = p < 0.05. Metric applied identically to both arms of every pair.

### KGQAGen-10k — EM and LASM, reimplemented judge

Judge model: `gpt-5.4-nano`. Only strict-EM failures are judged; passes are LASM passes by definition.

| Setting | Configuration | EM | LASM | Δ |
|---|---|---:|---:|---:|
| KGQAGen-10k (LLM-SP) | IO (no-KG) | 35.3 | 51.6 | +16.3 |
| KGQAGen-10k (LLM-SP) | w/o typed retrieval | 85.9 | 86.6 | +0.6 |
| KGQAGen-10k (LLM-SP) | HDQA (full) | 85.8 | 86.5 | +0.6 |
| KGQAGen-10k (LLM-SP) | HDQA + complementary prompt | 84.4 | 86.7 | +2.3 |
| KGQAGen-10k (retrieval) | IO (no-KG) | 35.3 | 51.6 | +16.3 |
| KGQAGen-10k (retrieval) | w/o typed retrieval | 70.7 | 71.4 | +0.6 |
| KGQAGen-10k (retrieval) | HDQA (full) | 86.1 | 86.7 | +0.6 |
| KGQAGen-10k (retrieval) | HDQA + complementary prompt | 84.9 | 86.7 | +1.9 |

The semantic-match credit is heavily asymmetric: the parametric baseline gains ~16 points because an ungrounded answer is far more often right-but-differently-worded, while the grounded arms gain under one point — they were already copying canonical labels out of the subgraph. Any comparison drawn on EM alone therefore *overstates* the retrieval advantage, and the LASM column is the conservative one to quote.

### Published comparators — NOT directly comparable

> Different backbones, splits and scoring code. These situate task difficulty;
> they do not rank against the measured rows above.

**KGQAGen-10k** (arXiv:2505.23495, Table 2) — their EM is `em_set_strict`, the
same convention as our `em_set_strict` column, so those two columns are on the
same scale once Wikidata identifier suffixes are normalised (see `metric_defs`).
Backbone and prompt still differ, so this remains a difficulty comparison rather
than a ranking.

Their paper also reports LASM, an LLM-judged semantic-match column worth 5-10
points to every system in it. It is omitted here rather than approximated: we
have no judge-scored counterpart, and a table carrying their LASM beside our EM
would invite exactly the cross-convention comparison the rest of this file
exists to prevent. Omitting it is the conservative direction — it holds our
numbers against their *stricter* column.

| Type | Model | EM |
|---|---|---:|
| KG-RAG | RoG (LLaMA2-7B) | 20.10 |
| KG-RAG | GCR (LLaMA-3.1+GPT-4o) | 49.37 |
| KG-RAG | ToG (GPT-4o) | 49.65 |
| KG-RAG | PoG (GPT-4o) | 50.67 |
| Pure LLM | GPT-4o | 45.29 |
| Pure LLM | GPT-4.1 | 47.43 |
| LLM-SP | LLaMA2-7B w/ subgraph | 69.79 |
| LLM-SP | GPT-4o w/ subgraph | 82.46 |

**WebQSP / CWQ** (KELDaR Table 2) use a containment convention comparable to
`containment_output`, so those cross-paper comparisons are valid. Our KGQAGen
*containment* numbers remain incomparable to this table in either direction —
only the `em_set_strict` column belongs beside it.
