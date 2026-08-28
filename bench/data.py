"""
Loads the RoG-preprocessed WebQSP / CWQ test splits.

Each example ships with its own Freebase 2-hop subgraph (`graph` field), so we
can run HDQA on the *exact same data* KELDaR/RoG used without a Freebase server.

Datasets:
  - rmanluo/RoG-webqsp  (test: 1628 questions)
  - rmanluo/RoG-cwq     (test: 3531 questions)

Schema per row:
  id, question, answer (list[str]), q_entity (list[str] golden topics),
  a_entity (list[str] gold answers), graph (list[[h, r, t]]), choices
"""

import random
from typing import Any

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

REPOS = {
    "webqsp": "rmanluo/RoG-webqsp",
    "cwq": "rmanluo/RoG-cwq",
}

# Test-split parquet shards (resolved from the HF repo file listing).
TEST_SHARDS = {
    "webqsp": [
        "data/test-00000-of-00002-9ee8d68f7d951e1f.parquet",
        "data/test-00001-of-00002-773a7b8213e159f5.parquet",
    ],
    "cwq": [
        "data/test-00000-of-00003-e62a559c5d2b56ca.parquet",
        "data/test-00001-of-00003-2fa9a898639e7d1e.parquet",
        "data/test-00002-of-00003-c659cd388440c4ae.parquet",
    ],
}


def load_split(dataset: str) -> list[dict[str, Any]]:
    """Download (cached) and read all test shards for a dataset into a list of dicts."""
    if dataset not in REPOS:
        raise ValueError(f"Unknown dataset {dataset!r}; choose from {list(REPOS)}")
    repo = REPOS[dataset]
    rows: list[dict[str, Any]] = []
    for shard in TEST_SHARDS[dataset]:
        path = hf_hub_download(repo, shard, repo_type="dataset")
        table = pq.read_table(path)
        rows.extend(table.to_pylist())
    return rows


def sample(dataset: str, n: int, seed: int = 13) -> list[dict[str, Any]]:
    """
    Return a reproducible random sample of `n` answerable questions.

    Filters out questions whose subgraph is empty or whose gold answer list is
    empty (unanswerable from the provided KG — these cannot be scored fairly).
    """
    rows = load_split(dataset)
    answerable = [
        r for r in rows
        if r.get("graph") and r.get("answer") and r.get("q_entity")
    ]
    rng = random.Random(seed)
    rng.shuffle(answerable)
    return answerable[:n]
