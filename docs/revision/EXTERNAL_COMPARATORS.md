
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
