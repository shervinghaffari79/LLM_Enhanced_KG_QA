# Benchmark plan for the paper

Everything the manuscript needs — main comparison, ablation study, baselines,
provenance, efficiency, and diverse analysis — from **one primary run plus one
small variance run**. Designed to minimise API calls: shared decomposition, an
on-disk response cache, and cascade configurations derived rather than executed.

Check any command's cost before running it:

```bash
python3.11 -m bench.run_benchmark --estimate --configs paper --n 1000 --datasets webqsp cwq
```

---

## What already exists at zero cost

Do these first — they need no API calls and may change what you decide to run.

```bash
python3.11 -m bench.analysis results/benchmark_*.json --out results/ablation_report.md
```

From the two existing n=1000 runs this produces the complete ablation study
(paired McNemar + Holm-Bonferroni, paired effect sizes with CIs, risk-coverage,
cost-accuracy Pareto, stratification by answer cardinality / subgraph size /
surface form) **and** the abstention-cascade results:

| Derived configuration | WebQSP EM | CWQ EM |
|---|---:|---:|
| `HDQA (full) + cascade` | 82.7 | 51.7 |
| `w/o pruning + cascade` | **84.7** | **55.2** |

These are measured, not estimated. The cascade emits the base system's answer
when it produced one and the parametric answer otherwise; both completions were
already recorded for every question, routing consults no gold label, and the
fallback's prompt does not depend on the base output — so the recorded
completion is drawn from exactly the distribution a live cascade would sample.
Cost is charged as a live cascade would incur it (2.21 calls/question on WebQSP,
not 2.00), so the efficiency table stays honest.

> The one thing derivation cannot do is prove the plumbing works end to end. If a
> referee asks, `--configs` includes a live `CASCADE_CONFIG` for a confirmation
> run on a few hundred questions.

**Caveat that determines everything below:** these results use the **v1
fixed-budget pruner**, which the ablation shows costs 3–7 EM points. They are
publishable as-is only if the paper presents v1 as the method.

---

## Run 1 — the primary benchmark (essential)

One invocation produces every table in the paper.

```bash
python3.11 -m bench.run_benchmark --configs paper --n 1000 --datasets webqsp cwq
python3.11 -m bench.analysis results/benchmark_<stamp>.json --out results/ablation_report.md
```

**Cost: 16,000 calls** — 2,000 questions × (7 configurations + 1 shared
decomposition). Resumable: interrupt it and re-run the same command; the
checkpoint skips finished questions and the cache serves any repeated call free.

Seven configurations, and what each one buys:

| Configuration | Purpose | Closes |
|---|---|---|
| `HDQA (full)` | the method, v2 adaptive pruner | — |
| `w/o decomposition` | ablation: query decomposition | R4 |
| `w/o typed retrieval` | ablation: typed primitives | — |
| `w/o pruning` | ablation: pruning at all | R3 |
| `HDQA (v1 fixed-budget pruner)` | pruner **policy** ablation — justifies the design change rather than asserting it | R3 |
| `Dense RAG (matched budget)` | the decisive baseline: same evidence pool, same budget, no graph | R7 |
| `IO (no-KG)` | parametric baseline **and** the cascade's fallback source | R2 |

Derived free afterwards: `HDQA (full) + cascade`, `w/o pruning + cascade`,
`Dense RAG (matched budget) + cascade`, `HDQA (v1 …) + cascade`.

Also produced free, because the generator now captures citations: faithfulness,
groundedness and citation rate per configuration (**R6**), plus latency p50/p95/p99
(**R13**) and coverage / selective accuracy for every row.

### Cheaper variant

`--n 500` halves the cost to 8,000 calls. Wilson intervals widen from roughly
±3.0pp to ±4.4pp — still tight enough for every effect the ablation found
significant, and not tight enough for the ones it found marginal.

---

## Run 1b — figures (free, runs on Run 1's output)

```bash
python3.11 -m bench.figures results/benchmark_<stamp>.json --outdir results/figures --calibration
```

Eight figures, vector PDF + PNG, **both datasets side by side in every one**:

| Figure | Form | What it carries |
|---|---|---|
| `fig1_ablation_forest` | forest, shared row order | effect sizes with CIs; the WebQSP/CWQ divergence |
| `fig2_coverage_accuracy` | operating points + arrows | the thesis: abstention buys precision, cascade converts it back |
| `fig3_pareto` | log-x scatter + frontier | cascading puts the pipeline on the cost–accuracy frontier |
| `fig4_provenance` | grouped bars, hatched | faithfulness/groundedness; the baseline's 0% |
| `fig5_stratified_*` | grouped bars ×4 strata | where each component actually acts |
| `fig6_latency_ccdf` | log-log CCDF | the tail the mean hides |
| `fig7_ce_calibration` | overlaid histograms | why the pruner cannot threshold on score |
| `fig8_hyperparameter_sensitivity` | line per parameter | flatness around the reported configuration |

Colour is assigned per configuration and fixed across every figure, from a
CVD-validated palette (worst adjacent ΔE 9.1 protan / 19.6 normal); marker shape
is a redundant encoding so the figures survive greyscale printing.

---

## Run 1c — hyperparameter sensitivity (recommended, small)

```bash
python3.11 -m bench.hyperparams --audit          # provenance table, no API calls

for p in TOKEN_BUDGET BUDGET_PER_PLAN_NODE N_CANDIDATES; do
  case $p in
    TOKEN_BUDGET)          V="300 600 900 1200 1800" ;;
    BUDGET_PER_PLAN_NODE)  V="0.0 0.3 0.6 1.0 1.5" ;;
    N_CANDIDATES)          V="200 400 600 900" ;;
  esac
  python3.11 -m bench.hyperparams --sweep $p --values $V --dataset cwq --n 150
done

python3.11 -m bench.hyperparams --figure results/sensitivity_*.json
```

**Cost: ~2,100 calls** (150 questions × 14 sweep points).

The audit classifies all 12 hyperparameters by provenance:

| Reference | Measured | Convention | Arbitrary | Total |
|---:|---:|---:|---:|---:|
| 3 | 2 | 1 | 6 | 12 |

Three arbitrary values can influence a conclusion and are swept
(`TOKEN_BUDGET`, `BUDGET_PER_PLAN_NODE`, `N_CANDIDATES`); the other three are
argued inert — `PRUNER_MIN_KEEP` is inactive under the default configuration,
`NO_PRUNE_TOKEN_CAP` only strengthens the arm HDQA already loses to, and
`MAX_TOKEN_BUDGET` binds only on 4+-node plans. **No hyperparameter was chosen
using test-set accuracy**; the sweeps are reported as sensitivity curves, not
used to select a winner.

---

## Run 2 — variance (recommended, small)

Wilson intervals capture sampling error but not LLM stochasticity. Measure that
directly by re-running the *same* questions with fresh samples.

```bash
python3.11 -m bench.run_benchmark --configs core --n 150 --datasets webqsp cwq \
    --seeds 13 29 --no-cache
python3.11 -m bench.analysis results/benchmark_*_seed*.json --out results/variance_report.md
```

**Cost: 2,400 calls.** `--no-cache` is required here — serving a cached
completion would return the identical answer and report zero variance.

**Closes R8.** Report as "run-to-run SD estimated on a 150-question subsample";
that is a normal and accepted disclosure.

---

## Total

| | calls |
|---|---:|
| Zero-cost analysis + derived cascades + figures + audit | 0 |
| Run 1 — primary benchmark | 16,000 |
| Run 1c — hyperparameter sensitivity | 2,100 |
| Run 2 — variance | 2,400 |
| **Total** | **20,500** |

For comparison, running the cascades as live configurations across three full
seeds would have cost roughly 60,000 calls for the same information.

---

## Cost controls in the code

**Response cache** (`bench/cache.py`) — sqlite, keyed by SHA-256 over
(model, system, user, verbosity, effort). Any prompt or model change misses
cleanly. Cached token counts and model latency are replayed into the counters, so
a resumed run reports what the calls really cost rather than zero. Empty
completions are never cached, so a transient API error cannot become permanent.

```bash
LLM_CACHE=0                      # bypass entirely
LLM_CACHE_PATH=results/x.sqlite  # relocate
--no-cache                       # bypass for one run
```

**Shared decomposition** — computed once per question and reused across every
configuration that needs it, then cached to disk. Paid once, ever.

**Derived cascades** — see above. Zero calls.

**`--estimate`** — projects calls for any flag combination without issuing one.

---

## Reporting checklist

| Item | Where it comes from | Closes |
|---|---|---|
| Main comparison, both datasets | leaderboard § "Measured results" | R9 |
| Literature values marked non-comparable | leaderboard § "Reference values" | R5 |
| Ablation with paired tests + Holm | `results/ablation_report.md` | R4 |
| Pruner policy justified by measurement | v1-pruner arm in run 1 | R3 |
| Dense baseline at matched budget | `Dense RAG (matched budget)` | R7 |
| Cascade | derived, zero cost | R2 |
| Faithfulness / groundedness | provenance table | R6 |
| Coverage / selective accuracy | risk-coverage table | R2 |
| Cost-accuracy Pareto | Pareto table | — |
| Stratified breakdowns | stratification tables | R4 |
| Latency p95/p99 | efficiency table | R13 |
| Run-to-run SD | run 2 | R8 |
| Cross-encoder calibration | `bench/probe_scores.py` | F3 |

Still not closed by any run: **R1** (the evaluation is Freebase KGQA while the
paper claims scholarly recommendation), and **R10–R12** (temporal filter
inoperative, recommender output self-contradictory, candidate pool of 50–142
works). R1 is a scoping decision; see below.

---

## Dataset and backbone: what the literature says you must change

### Dataset — WebQSP and CWQ are not sound enough to carry the paper alone

A NeurIPS 2025 Datasets & Benchmarks audit of 16 KGQA datasets measured **52%
factual correctness for WebQSP and 49.3% for CWQ** (57% average across all 16).
Roughly half the gold answers are wrong, incomplete, ambiguous, or stale. That
is not a caveat — it caps the measurable ceiling for every system in the
comparison and adds label noise that no amount of paired testing removes.

It also compounds the memorisation problem measured in `results/`: the backbone
answers 75.7% of WebQSP and 46.5% of CWQ with **no retrieval at all**, because
these are 2016–2018 Freebase/Wikipedia facts. Between stale labels and memorised
answers, these benchmarks now measure much less about retrieval than they did
when they were built.

**Recommended: add KGQAGen-10k as the primary benchmark.**

| | |
|---|---|
| Source | Diagnosing and Addressing Pitfalls in KG-RAG Datasets, NeurIPS 2025 D&B (arXiv:2505.23495) |
| Data | https://huggingface.co/datasets/lianglz/KGQAGen-10k · CC-BY-4.0 |
| Code | https://github.com/liangliang6v6/KGQAGen |
| Size | 10.8k — train 8.63k / dev 1.08k / test 1.08k |
| KB | Wikidata (not Freebase) |
| Quality | **96.3% factual accuracy** on a 300-sample manual audit, against 52% / 49.3% |
| Fields | `question`, `answer`, `sparql`, **`proof` (minimal supporting subgraph)** |

Three reasons it fits this pipeline specifically:

1. **It ships a supporting subgraph per question.** `KGQAExample` already expects
   a per-question graph, so the adapter is small — this is the same shape as the
   WebQSP/CWQ loader in `bench/data.py`.
2. **It has a dev split.** This is the fix for the hyperparameter audit: the
   three swept-but-arbitrary values (`TOKEN_BUDGET`, `BUDGET_PER_PLAN_NODE`,
   `N_CANDIDATES`) can be *tuned on dev and reported on test* instead of being
   defended as "arbitrary but flat". That converts six ARBITRARY rows into
   MEASURED ones.
3. **Verifiable answers.** SPARQL + proof subgraph means a wrong answer is the
   system's fault rather than possibly the label's.

Keep WebQSP and CWQ as a secondary table for comparability with prior work, with
the correctness figures cited. Do not drop them — dropping the benchmark
everyone else reports invites its own objection.

An alternative worth a sentence in related work: **Dynamic-KGQA**
(arXiv:2503.05049, https://huggingface.co/datasets/preetam7/dynamic_kgqa)
regenerates a fresh, statistically stable dataset each run, which addresses
contamination directly. Less standard, so less citable as a headline number.

### Backbone — no replacement needed, but add a robustness arm

The measured knowledge-conflict effect is **not** evidence the backbone is
wrong. A 2025 empirical study on when to use KGs as RAG finds KG-RAG works
*better* with small backbones than large ones, precisely because larger models
hit knowledge conflicts with retrieved evidence more often — the same mechanism
measured here. `gpt-5.4-nano` is therefore a defensible choice, and a larger
backbone would likely make the conflict worse, not better.

**Do not swap to a weaker backbone to make the baseline look worse.** It would
raise the reported margin and it would be indefensible: the parametric baseline
scoring lower is an artifact of crippling it, not a property of the method.

What referees will ask instead is whether the conclusion survives a backbone
change. Add one arm at each end — e.g. a mid-size and a frontier model — on a
300-question subsample, and report whether the ordering of configurations holds.
That is a robustness claim, not a tuning exercise, and it is cheap:

```bash
for M in gpt-5.4-nano <mid-size-model> <frontier-model>; do
  LLM_MODEL=$M python3.11 -m bench.run_benchmark \
      --configs core --n 300 --datasets cwq
done
```

**Cost: ~3,600 calls** for three backbones × 300 questions × 4 calls.
The cache keys on model, so the `gpt-5.4-nano` arm is served free from Run 1.

---

## The decision that shapes the paper (R1)

**(a) Re-frame as a KGQA method.** The evaluation above supports this fully.
Scholarly recommendation becomes a qualitative case study from the existing
OpenAlex demos. No further runs.

**(b) Keep it as a scholarly recommender.** Requires a labelled query set over
the OpenAlex graph with relevance judgements — SciNUP and Scholar Inbox both
provide usable protocols — and R10–R12 fixed first. This is a separate
benchmark-construction effort, not a re-run.

---

## What changed in the code

| File | Change |
|---|---|
| `bench/cache.py` | **New.** sqlite response cache with token/latency replay |
| `bench/probe_scores.py` | **New.** Cross-encoder calibration probe |
| `bench/analysis.py` | **New.** Ablation suite; `derive_cascade` synthesises cascades at zero cost |
| `pipeline/context_pruner.py` | Adaptive budget; relative (not absolute) score floor, off by default; `legacy=` ablation switch |
| `bench/llm.py` | Numbered context + `CITED:` line; citation resolution; cache integration; `no_cache` |
| `bench/metrics.py` | `citation_faithfulness`, `answer_groundedness`, `mcnemar`, `selective_metrics`, `percentile`; latency tails |
| `bench/pipeline.py` | `retrieval="dense"`, `legacy_pruner`, `use_cascade`; plan-size propagation; provenance capture |
| `bench/run_benchmark.py` | `--configs`, `--seeds`, `--estimate`, `--no-cache`; honest leaderboard; provenance + selective tables |

`--configs v1` reproduces the original five-way run, and existing
`benchmark_*.json` files load in `bench.analysis` unchanged.
