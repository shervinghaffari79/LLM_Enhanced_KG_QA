"""
Run the HDQA benchmark on Modal, fanned out across many containers.

Why this helps: the workload is latency-bound, not compute-bound. Each question
spends roughly 45 seconds mostly waiting on the LLM API, and questions are
completely independent. Locally that serialises into 12-14 hours; spread over N
containers it becomes 12-14 hours / N. At 50 containers the 2,000-question run
finishes in under 20 minutes.

The binding constraint therefore moves from wall-clock to the **OpenAI rate
limit**. Set --concurrency to what your tier actually allows: 18,000 calls at
500 RPM cannot finish faster than ~36 minutes no matter how many containers run.
Overshooting just converts throughput into 429s.

Design notes:
  * The compute is byte-identical to the local path — `bench.pipeline`,
    `bench.metrics` and `pipeline.context_pruner` are imported unchanged, so
    Modal results and local results are directly comparable and the checkpoints
    interoperate.
  * Workers receive question *indices*, not question data. Each row carries its
    own 2-hop subgraph (~4,000 triples), so shipping rows over the wire would
    dominate the transfer; instead every worker derives the identical sample
    from the seed and takes its slice.
  * The response cache is a modal.Dict shared across containers, so a re-run or
    a resumed shard costs nothing for work already done — the same property the
    local sqlite cache provides.

Usage:
    modal run modal_bench.py::prepare          # one-time: stage data + models
    HDQA_MAX_CONTAINERS=10 modal run modal_bench.py::main --dataset cwq --n 1000
    HDQA_MAX_CONTAINERS=10 modal run modal_bench.py::main --dataset webqsp --n 1000
    modal run modal_bench.py::peek --dataset cwq --upto 200   # free mid-run read

NOTE: the entrypoint MUST be named (`::main`). This file defines two local
entrypoints, so a bare `modal run modal_bench.py` exits immediately with an
"ambiguous entrypoint" error rather than running anything.
"""

import json
import os
import sys
import time
from datetime import datetime

import modal

APP_NAME = "hdqa-benchmark"
app = modal.App(APP_NAME)

# Persisted across runs: the RoG parquet shards (~557 MB) and the HF model cache.
data_volume = modal.Volume.from_name("hdqa-data", create_if_missing=True)
# Cross-container response cache, keyed exactly like bench/cache.py.
response_cache = modal.Dict.from_name("hdqa-llm-cache", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "openai>=1.40",
        "sentence-transformers>=3.0",
        "torch>=2.2",
        "numpy<2",
        "pyarrow>=15",
        "huggingface_hub>=0.23",
        "networkx>=3.0",
        "python-dotenv>=1.0",
        # Required by the pipeline/ orchestrator chain that pipeline/__init__
        # imports transitively (pydantic models, cosine similarity).
        "pydantic>=2.0",
        "scikit-learn>=1.3",
        # kg/__init__ imports data_loader, which imports requests. The chain is
        #   bench.pipeline -> pipeline.context_pruner -> pipeline/__init__
        #   -> orchestrator -> kg.graph_store -> kg/__init__ -> kg.data_loader
        # so this is an import-time dependency even though no HTTP call is made
        # during the benchmark. (kg.specter2_encoder and kg.neo4j_store pull in
        # adapters/transformers/neo4j but are never reached from this path.)
        "requests>=2.31",
    )
    .env({
        "HF_HOME": "/data/hf",
        "TOKENIZERS_PARALLELISM": "false",
        # Keep the local sqlite cache out of the way; Modal uses the Dict.
        "LLM_CACHE": "0",
        # A rate-limited call must abort its shard so Modal's retry re-runs it.
        # Returning "" would record a false abstention instead — silent bias.
        "LLM_FAIL_LOUD": "1",
        "LLM_MAX_RETRIES": "8",
    })
    .add_local_dir("bench", remote_path="/root/bench")
    .add_local_dir("pipeline", remote_path="/root/pipeline")
    .add_local_dir("evaluate", remote_path="/root/evaluate")
    # bench.freebase_graph imports kg.graph_store, and pipeline/__init__ pulls
    # in the full orchestrator chain, so both trees must be present or the
    # worker fails at import rather than at run time.
    .add_local_dir("kg", remote_path="/root/kg")
)


# ---------------------------------------------------------------------------
# One-time staging
# ---------------------------------------------------------------------------

@app.function(image=image, volumes={"/data": data_volume}, timeout=3600)
def prepare():
    """
    Stage the datasets and the sentence-transformer models into the Volume.

    Run once. Without this every container would independently pull 557 MB of
    parquet and two model checkpoints, which would cost more than the benchmark.
    """
    sys.path.insert(0, "/root")
    os.environ["HF_HOME"] = "/data/hf"

    from bench import data
    from sentence_transformers import SentenceTransformer, CrossEncoder

    for ds in ("webqsp", "cwq", "kgqagen"):
        rows = data.load_split(ds)
        print(f"[prepare] {ds}: {len(rows)} rows staged")

    SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
    print("[prepare] models cached")

    data_volume.commit()
    return "ok"


# ---------------------------------------------------------------------------
# Worker
# ---------------------------------------------------------------------------

@app.function(
    image=image,
    volumes={"/data": data_volume},
    secrets=[modal.Secret.from_name("openai-secret")],
    timeout=3600,
    retries=modal.Retries(max_retries=3, backoff_coefficient=2.0, initial_delay=10.0),
    # Container count IS the concurrency control for .map(), and it must be set
    # at decoration time. The real ceiling is the OpenAI org TPM limit, not
    # Modal: at ~15k tokens/question and a 200k TPM limit the organisation can
    # sustain ~13 questions/minute, which at ~40s/question is ~9 in flight.
    # Running more containers converts throughput into 429s, and a 429 that
    # exhausts its retries aborts the shard (LLM_FAIL_LOUD) — correct, but wasteful.
    max_containers=int(os.getenv("HDQA_MAX_CONTAINERS", "10")),
)
def run_shard(args: tuple) -> list[dict]:
    """
    Evaluate one contiguous slice of the sampled questions, all configurations.

    Returns the same per-question records the local runner writes, so the output
    merges straight into a standard benchmark_*.json.
    """
    # no_cache travels WITH the work. Reading it from the container environment
    # does not work: `env X=1 modal run ...` sets X in the local driver process,
    # not in the remote container, so the bypass silently never engaged and a
    # "fresh sample" run replayed cached completions instead.
    dataset, start, end, n, seed, config_set = args[:6]
    no_cache_run = bool(args[6]) if len(args) > 6 else False
    sys.path.insert(0, "/root")
    os.environ["HF_HOME"] = "/data/hf"

    from bench import data, metrics, llm
    from bench.pipeline import (KGQAExample, CONFIGS, V2_CONFIGS, IO_CONFIG,
                                COMPLEMENTARY_CONFIG, COMPLEMENTARY_NOPRUNE_CONFIG)

    sets = {
        "v1": CONFIGS + [IO_CONFIG],
        "paper": CONFIGS + V2_CONFIGS + [IO_CONFIG],
        "core": [CONFIGS[0], V2_CONFIGS[0], IO_CONFIG],
        "interaction": [COMPLEMENTARY_CONFIG, COMPLEMENTARY_NOPRUNE_CONFIG],
        "variance": [CONFIGS[0], COMPLEMENTARY_CONFIG, IO_CONFIG],
    # Cross-dataset comparison against KGQAGen-10k's published baselines.
    "compare": [CONFIGS[0], COMPLEMENTARY_CONFIG, CONFIGS[2], IO_CONFIG],
    }
    cfgs = sets[config_set]

    # Every worker derives the identical sample from the seed, then takes its
    # slice — so no question data crosses the wire.
    rows = data.sample(dataset, n, seed=seed)[start:end]

    # Route bench.llm through the shared Dict instead of local sqlite.
    _orig_respond = llm._respond

    # Variance runs must draw fresh samples: serving a cached completion would
    # return the identical answer and report zero run-to-run variance.
    bypass = no_cache_run

    def cached_respond(system, user, verbosity="low", effort="low", no_cache=False):
        from bench import cache as _c
        no_cache = no_cache or bypass
        key = _c.make_key(llm.MODEL, system, user, verbosity, effort)
        if not no_cache:
            try:
                hit = response_cache.get(key)
            except Exception:
                hit = None
            if hit is not None:
                llm._account(hit["input_tokens"], hit["output_tokens"],
                             hit["latency_s"], True)
                return hit["text"]
        t0 = time.time()
        text = _orig_respond(system, user, verbosity, effort, no_cache=True)
        if text and not no_cache:
            counters = llm.get_counters()
            try:
                response_cache[key] = {
                    "text": text,
                    "input_tokens": counters["input_tokens"],
                    "output_tokens": counters["output_tokens"],
                    "latency_s": round(time.time() - t0, 3),
                }
            except Exception:
                pass  # a cache write failure must never fail the benchmark
        return text

    llm._respond = cached_respond

    out: list[dict] = []
    for i, row in enumerate(rows):
        t0 = time.time()
        ex = KGQAExample(row)
        rec = {
            "id": row.get("id"), "question": ex.question, "gold": ex.gold,
            "n_triples_subgraph": len(row["graph"]), "anchors": ex.anchors,
            "results": {},
        }
        for cfg in cfgs:
            r = ex.run(cfg)
            rec["results"][cfg.name] = {
                "hit": metrics.hit(r["answer_text"], r["pred"], ex.gold),
                "f1": round(metrics.f1(r["pred"], ex.gold), 3),
                "pred": r["pred"],
                "context_tokens": r.get("context_tokens", 0),
                "input_tokens": r.get("input_tokens", 0),
                "output_tokens": r.get("output_tokens", 0),
                "llm_calls": r.get("llm_calls", 0),
                "latency_s": r.get("latency_s", 0.0),
                "token_savings": r.get("token_savings", 0.0),
                "plan_size": r.get("plan_size"),
                "n_cited": r.get("n_cited"),
                "faithfulness": r.get("faithfulness"),
                "groundedness": r.get("groundedness"),
                "cascaded": r.get("cascaded", False),
                "source": r.get("source"),
                "prompt_policy": r.get("prompt_policy"),
                "api_errors": r.get("api_errors", 0),
                # Stored so answer-matching conventions that need the full
                # output (containment_output) stay recomputable offline. Its
                # absence is why the WebQSP/CWQ containment numbers cannot be
                # re-derived under a stricter convention without a re-run.
                "answer_text": r.get("answer_text", ""),
            }
        out.append(rec)
        print(f"[shard {start}-{end}] {i+1}/{len(rows)} "
              f"hit={rec['results'][cfgs[0].name]['hit']} {time.time()-t0:.0f}s")
    return out


@app.function(
    image=image,
    volumes={"/data": data_volume},
    secrets=[modal.Secret.from_name("openai-secret")],
    timeout=3600,
    # Peek containers are preemptible and were being reclaimed mid-shard; without
    # retries those shards vanish silently into return_exceptions=True.
    retries=modal.Retries(max_retries=3, backoff_coefficient=2.0, initial_delay=5.0),
    max_containers=int(os.getenv("HDQA_PEEK_CONTAINERS", "6")),
)
def peek_shard(args: tuple) -> list[dict]:
    """
    Re-evaluate an already-processed slice using ONLY cached completions.

    `data.sample` shuffles then slices, so it is prefix-stable: the first k
    questions of an n=1000 sample are exactly the n=k sample. A replay over
    questions the main run has already finished therefore hits the shared Dict
    for every call and costs nothing.

    Questions whose calls are not all cached are reported but flagged, so a
    partial view never silently mixes in freshly-billed answers.
    """
    dataset, start, end, n, seed, config_set = args[:6]
    sys.path.insert(0, "/root")
    os.environ["HF_HOME"] = "/data/hf"
    # A cache miss must not make a live call: this is a read-only probe.
    os.environ["LLM_FAIL_LOUD"] = "0"

    from bench import data, metrics, llm
    from bench.pipeline import KGQAExample, CONFIGS, V2_CONFIGS, IO_CONFIG

    sets = {"v1": CONFIGS + [IO_CONFIG],
            "paper": CONFIGS + V2_CONFIGS + [IO_CONFIG],
            "core": [CONFIGS[0], V2_CONFIGS[0], IO_CONFIG]}
    cfgs = sets[config_set]
    rows = data.sample(dataset, n, seed=seed)[start:end]

    misses = {"n": 0}

    def cache_only(system, user, verbosity="low", effort="low", no_cache=False):
        from bench import cache as _c
        key = _c.make_key(llm.MODEL, system, user, verbosity, effort)
        try:
            hit = response_cache.get(key)
        except Exception:
            hit = None
        if hit is None:
            misses["n"] += 1
            return ""          # not yet computed by the main run
        llm._account(hit["input_tokens"], hit["output_tokens"], hit["latency_s"], True)
        return hit["text"]

    llm._respond = cache_only

    out = []
    for row in rows:
        misses["n"] = 0
        ex = KGQAExample(row)
        rec = {"question": ex.question, "complete": True, "results": {}}
        for cfg in cfgs:
            before = misses["n"]
            r = ex.run(cfg)
            rec["results"][cfg.name] = {
                "hit": metrics.hit(r["answer_text"], r["pred"], ex.gold),
                "pred": r["pred"],
                "missed": misses["n"] - before,
            }
        rec["complete"] = all(v["missed"] == 0 for v in rec["results"].values())
        out.append(rec)
    return out


@app.local_entrypoint()
def peek(dataset: str = "cwq", upto: int = 200, seed: int = 13,
         configs: str = "paper", shard_size: int = 25):
    """
    On-the-fly read of the questions the main run has already finished.

    Answers the question the shard log cannot: how every configuration is doing,
    not just the first one. Costs no API calls.
    """
    shards = [(dataset, s, min(s + shard_size, upto), 1000, seed, configs, False)
              for s in range(0, upto, shard_size)]
    recs = []
    failed = 0
    for chunk in peek_shard.map(shards, order_outputs=False, return_exceptions=True):
        if isinstance(chunk, Exception):
            failed += 1
            continue
        recs.extend(chunk)
    if failed:
        print(f"[peek] {failed}/{len(shards)} shards failed (preemption) — "
              f"reporting over what returned")

    done = [r for r in recs if r["complete"]]
    print(f"\n{'='*66}")
    print(f"PEEK — {dataset}: {len(done)}/{len(recs)} questions fully cached "
          f"(incomplete ones excluded)")
    print('='*66)
    if not done:
        print("  no fully-cached questions yet; try again shortly")
        return
    names = list(done[0]["results"])
    print(f"\n{'configuration':34s} {'EM':>7s} {'coverage':>10s}")
    for nm in names:
        hits = [r["results"][nm]["hit"] for r in done]
        cov = [1 for r in done if r["results"][nm]["pred"]]
        print(f"  {nm:32s} {100*sum(hits)/len(hits):6.1f}% {100*len(cov)/len(done):9.1f}%")

    # Q3: does the graph beat dense retrieval at a matched budget?
    g, d = "HDQA (full)", "Dense RAG (matched budget)"
    if g in names and d in names:
        gv = [r["results"][g]["hit"] for r in done]
        dv = [r["results"][d]["hit"] for r in done]
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        from bench.metrics import mcnemar
        m = mcnemar(gv, dv)
        print(f"\n  Q3  graph vs dense @ matched budget  (n={len(done)})")
        print(f"      HDQA {100*sum(gv)/len(gv):.1f}%  vs  Dense {100*sum(dv)/len(dv):.1f}%"
              f"   delta {100*(sum(gv)-sum(dv))/len(gv):+.1f}pp")
        print(f"      graph-only={m['n_a_only']} dense-only={m['n_b_only']} "
              f"p={m['p']:.3g} -> {m['direction']}"
              f"{' (SIGNIFICANT)' if m['significant'] else ' (n.s. so far)'}")
    print()


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------

@app.local_entrypoint()
def main(dataset: str = "cwq", n: int = 1000, seed: int = 13,
         configs: str = "paper", shard_size: int = 10, no_cache: bool = False):
    """
    Fan the run out over containers and write a standard benchmark_*.json.

    shard_size trades scheduling overhead against straggler cost: small shards
    keep every container busy but pay container-start overhead more often. 10
    questions (~8 min) is a reasonable default.
    """
    shards = [(dataset, s, min(s + shard_size, n), n, seed, configs, no_cache)
              for s in range(0, n, shard_size)]
    cap = os.getenv("HDQA_MAX_CONTAINERS", "10")
    if no_cache:
        print("[driver] cache BYPASSED — every call is live (variance measurement)")
    print(f"[driver] {dataset}: {n} questions in {len(shards)} shards "
          f"of {shard_size}, up to {cap} containers "
          f"(set HDQA_MAX_CONTAINERS to change)")

    t0 = time.time()
    records: list[dict] = []
    done = 0
    for chunk in run_shard.map(shards, order_outputs=False,
                               return_exceptions=True):
        if isinstance(chunk, Exception):
            print(f"[driver] shard FAILED: {chunk}")
            continue
        records.extend(chunk)
        done += 1
        if done % 10 == 0 or done == len(shards):
            el = time.time() - t0
            print(f"[driver] {done}/{len(shards)} shards · {len(records)} questions "
                  f"· {el/60:.1f} min elapsed")

    # Aggregate exactly as the local runner does, so downstream tooling is unchanged.
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from bench import metrics

    by_cfg: dict[str, list[dict]] = {}
    for rec in records:
        for name, res in rec["results"].items():
            by_cfg.setdefault(name, []).append(res)
    aggregates = {name: metrics.aggregate(recs) for name, recs in by_cfg.items()}

    payload = {dataset: {"dataset": dataset, "n": len(records),
                         "aggregates": aggregates, "per_question": records}}
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = f"results/benchmark_modal_{dataset}_{stamp}.json"
    os.makedirs("results", exist_ok=True)
    with open(path, "w") as f:
        json.dump(payload, f, indent=2, default=str)

    print(f"\n[driver] {len(records)} questions in {(time.time()-t0)/60:.1f} min")
    print(f"[driver] wrote {path}")
    for name, a in aggregates.items():
        print(f"    {name:34s} EM={a['em']:5.1f}  cov={a.get('coverage', 0):5.1f}%")
    print(f"\n[driver] next:  python3.11 -m bench.analysis {path} "
          f"--out results/ablation_report.md")
