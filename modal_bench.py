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
    HDQA_MAX_CONTAINERS=10 modal run modal_bench.py --dataset cwq --n 1000
    HDQA_MAX_CONTAINERS=10 modal run modal_bench.py --dataset webqsp --n 1000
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

    for ds in ("webqsp", "cwq"):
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
    dataset, start, end, n, seed, config_set = args
    sys.path.insert(0, "/root")
    os.environ["HF_HOME"] = "/data/hf"

    from bench import data, metrics, llm
    from bench.pipeline import KGQAExample, CONFIGS, V2_CONFIGS, IO_CONFIG

    sets = {
        "v1": CONFIGS + [IO_CONFIG],
        "paper": CONFIGS + V2_CONFIGS + [IO_CONFIG],
        "core": [CONFIGS[0], V2_CONFIGS[0], IO_CONFIG],
    }
    cfgs = sets[config_set]

    # Every worker derives the identical sample from the seed, then takes its
    # slice — so no question data crosses the wire.
    rows = data.sample(dataset, n, seed=seed)[start:end]

    # Route bench.llm through the shared Dict instead of local sqlite.
    _orig_respond = llm._respond

    def cached_respond(system, user, verbosity="low", effort="low", no_cache=False):
        from bench import cache as _c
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
            }
        out.append(rec)
        print(f"[shard {start}-{end}] {i+1}/{len(rows)} "
              f"hit={rec['results'][cfgs[0].name]['hit']} {time.time()-t0:.0f}s")
    return out


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------

@app.local_entrypoint()
def main(dataset: str = "cwq", n: int = 1000, seed: int = 13,
         configs: str = "paper", shard_size: int = 10):
    """
    Fan the run out over containers and write a standard benchmark_*.json.

    shard_size trades scheduling overhead against straggler cost: small shards
    keep every container busy but pay container-start overhead more often. 10
    questions (~8 min) is a reasonable default.
    """
    shards = [(dataset, s, min(s + shard_size, n), n, seed, configs)
              for s in range(0, n, shard_size)]
    cap = os.getenv("HDQA_MAX_CONTAINERS", "10")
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
