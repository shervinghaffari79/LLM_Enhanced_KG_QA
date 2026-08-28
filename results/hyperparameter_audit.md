# Hyperparameter provenance audit

Every value the pipeline depends on, with how it was chosen. `ARBITRARY` is not disqualifying on its own — it is disqualifying when a conclusion depends on it and no sweep is reported.

| Reference | Measured | Convention | Arbitrary | Total |
|---:|---:|---:|---:|---:|
| 3 | 2 | 1 | 6 | 12 |

| Parameter | Value | Stage | Provenance | Justification | Sweep |
|---|---|---|---|---|---|
| `BUDGET_PER_PLAN_NODE` | 0.6 | pruning | ARBITRARY | Introduced with the adaptive-budget policy and not derived from anything. Swept; report the curve, not just the chosen point. | **swept** |
| `MAX_TOKEN_BUDGET` | 2400 | pruning | ARBITRARY | A 4x cap on the base budget, chosen to bound worst-case context. Binds only on plans of 4+ nodes; report how often it binds. | report bind rate |
| `NO_PRUNE_TOKEN_CAP` | 6000 | pruning ablation | ARBITRARY | Cap for the no-pruning arm. Affects only that ablation arm; a larger cap would strengthen the arm HDQA is already losing to, so the choice is conservative with respect to the paper's own claim. | conservative w.r.t. our claim |
| `N_CANDIDATES` | 600 | candidate recall | ARBITRARY | Round number. Sets the recall ceiling for every downstream stage, so a sweep is needed to show the pruner is not merely compensating for a starved candidate pool. | **swept** |
| `PRUNER_MIN_KEEP` | 5 | pruning | ARBITRARY | Guard against an empty context. Inactive whenever the relevance floor is disabled, which is the default configuration. | inactive under default settings |
| `TOKEN_BUDGET` | 600 | pruning | ARBITRARY | Round number carried over from the initial implementation. The ablation shows accuracy IS sensitive to the budget policy, so this cannot be waved through — it is swept, and the adaptive policy that replaced the fixed budget is itself reported as an ablation arm. | **swept** |
| `BI_ENCODER_MODEL` | all-MiniLM-L6-v2 | candidate recall | REFERENCE | Standard Sentence-BERT retrieval encoder (Reimers & Gurevych, 2019); used unmodified, no fine-tuning on either benchmark. | — |
| `CROSS_ENCODER_MODEL` | ms-marco-MiniLM-L-6-v2 | pruning | REFERENCE | Standard MS MARCO passage reranker; used unmodified. Its score calibration on KG triples is measured, not assumed — see PRUNER_SCORE_MARGIN. | — |
| `LLM_MODEL` | gpt-5.4-nano | decomposition + generation | REFERENCE | Held identical across every configuration, so all reported differences are attributable to the pipeline rather than the backbone. | — |
| `LLM_TEMPERATURE` | 0.0 | decomposition + generation | MEASURED | Greedy decoding for reproducibility. Residual run-to-run variation is measured directly by the multi-seed replicates rather than assumed zero. | — |
| `MAX_RELATIONAL_HOPS` | 2 | typed retrieval | CONVENTION | WebQSP and CWQ are constructed with reasoning chains of at most two hops; a deeper traversal could not reach additional gold answers and would only enlarge the candidate pool. | — |
| `PRUNER_SCORE_MARGIN` | inf (disabled) | pruning | MEASURED | Set by the calibration probe in `bench/probe_scores.py`: over 1,303 candidate triples, answer-bearing triples score a median of -6.74 against -8.28 for candidates overall, and 83% of them fall below zero. The reranker is therefore usable for ranking and not for thresholding, so relevance filtering is disabled and selection is by budget alone. | — |

**Reading this table.** Four values are inherited from prior work or the task definition and were not tuned here. One (`PRUNER_SCORE_MARGIN`) was set by a reported measurement. Six are arbitrary; of those, the three that can influence a conclusion are swept and reported, and the remaining three are argued inert — either inactive under the default configuration, or conservative with respect to the claim being made.

**No hyperparameter was selected using test-set accuracy.** The sweeps below are reported as sensitivity curves rather than used to pick a winner; the configuration reported in the main tables is the one fixed before the sweeps were run.
