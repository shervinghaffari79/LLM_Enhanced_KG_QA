"""
Run the retrieval-bound sensitivity sweeps (hop limit, relations-per-node,
traversal triple cap) on Modal, in the same pinned Debian container used for
the real benchmark runs in modal_bench.py, instead of a local machine where
the bi-encoder silently falls back to MPS and produces run-to-run drift.

These sweeps need no LLM calls (typed_retrieve uses only the bi-encoder), so
this reuses modal_bench.py's image and data volume but skips the OpenAI
secret and the multi-container fan-out entirely — one container, one run.

Usage:
    modal run modal_sweep.py::main --dataset cwq
    modal run modal_sweep.py::main --dataset webqsp
"""

import os
import sys

import modal

app = modal.App("hdqa-sweep")

data_volume = modal.Volume.from_name("hdqa-data", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "sentence-transformers>=3.0",
        "torch>=2.2",
        "numpy<2",
        "pyarrow>=15",
        "huggingface_hub>=0.23",
        "networkx>=3.0",
        "python-dotenv>=1.0",
        "pydantic>=2.0",
        "scikit-learn>=1.3",
        "requests>=2.31",
    )
    .env({"HF_HOME": "/data/hf", "TOKENIZERS_PARALLELISM": "false"})
    .add_local_dir("bench", remote_path="/root/bench")
    .add_local_dir("pipeline", remote_path="/root/pipeline")
    .add_local_dir("evaluate", remote_path="/root/evaluate")
    .add_local_dir("kg", remote_path="/root/kg")
)


@app.function(image=image, volumes={"/data": data_volume}, timeout=3600, cpu=4)
def run_sweeps(dataset: str, n: int = 150, seed: int = 13) -> dict:
    sys.path.insert(0, "/root")
    os.environ["HF_HOME"] = "/data/hf"
    # No CUDA/MPS in this container — torch.device defaults to CPU, which is
    # what makes this deterministic and comparable to the values in the paper.
    import torch
    print(f"[modal] cuda available: {torch.cuda.is_available()}")

    from bench import sweep_hops, sweep_retrieval

    hops_result = sweep_hops.sweep(dataset, n, seed)
    retrieval_result = sweep_retrieval.sweep(dataset, n, seed)
    return {"hops": hops_result, "relations_and_triples": retrieval_result}


@app.local_entrypoint()
def main(dataset: str = "cwq", n: int = 150, seed: int = 13):
    result = run_sweeps.remote(dataset, n, seed)
    import json
    out_path = f"results/modal_sweep_{dataset}.json"
    os.makedirs("results", exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(result, f, indent=2)
    print(f"\n[modal_sweep] wrote {out_path}")
    print(json.dumps(result, indent=2))
