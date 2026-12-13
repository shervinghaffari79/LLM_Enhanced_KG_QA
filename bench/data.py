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

import os
import random
from typing import Any

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

REPOS = {
    "webqsp": "rmanluo/RoG-webqsp",
    "cwq": "rmanluo/RoG-cwq",
    # KGQAGen-10k (NeurIPS 2025 D&B, arXiv:2505.23495). Wikidata-grounded,
    # 96.3% audited factual accuracy against 52%/49% for WebQSP/CWQ.
    "kgqagen": "lianglz/KGQAGen-10k",
    "kgqagen_pool": "lianglz/KGQAGen-10k",
}

# Test-split parquet shards (resolved from the HF repo file listing).
TEST_SHARDS = {
    "kgqagen": ["data/test-00000-of-00001.parquet"],
    "kgqagen_pool": ["data/test-00000-of-00001.parquet"],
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


# How many distractor triples to mix in for the retrieval-mode variant. Chosen
# so the candidate pool is comparable in size to a WebQSP/CWQ 2-hop subgraph,
# making the retrieval task equivalently hard rather than trivially easy.
POOL_SIZE = int(os.getenv("KGQAGEN_POOL_SIZE", "4000"))


def _adapt_kgqagen(rows: list[dict], with_distractors: bool) -> list[dict[str, Any]]:
    """
    Map KGQAGen-10k into the schema the pipeline expects.

    KGQAGen ships `proof`: the MINIMAL supporting subgraph, median 5 triples,
    every one of them relevant. Two modes follow from that:

    * with_distractors=False -> the paper's **LLM-SP** setting: the model is
      handed exactly the gold evidence. This measures reasoning and generation
      under perfect retrieval and is comparable to their LLM-SP rows
      (GPT-4o w/ SP = 82.46 EM). It does NOT exercise typed retrieval or
      pruning, which have nothing to select from at 5 triples.

    * with_distractors=True -> a retrieval task of comparable difficulty to
      WebQSP/CWQ: the gold proof is embedded in a pool of POOL_SIZE triples
      sampled from other questions' proofs. Retrieval must now find ~5 relevant
      triples among ~4,000, which is the regime the pipeline was built for.
      Distractors come only from the dataset itself, so nothing external is
      introduced.
    """
    corpus: list[list[str]] = []
    if with_distractors:
        for r in rows:
            corpus.extend([list(t) for t in r["proof"]])

    out = []
    for i, r in enumerate(rows):
        proof = [list(t) for t in r["proof"]]
        if with_distractors and corpus:
            rng = random.Random(1000 + i)          # deterministic per question
            pool = rng.sample(corpus, min(POOL_SIZE, len(corpus)))
            seen = {tuple(t) for t in proof}
            graph = proof + [t for t in pool if tuple(t) not in seen]
        else:
            graph = proof
        # Topic entities: subjects of the gold proof, which is the same role
        # q_entity plays in WebQSP/CWQ (retrieval seeds).
        anchors = list(dict.fromkeys(t[0] for t in proof))
        out.append({
            "id": str(r.get("id")),
            "question": r["question"],
            "answer": list(r["answer"]),
            "q_entity": anchors,
            "a_entity": list(r["answer"]),
            "graph": graph,
        })
    return out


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
    if dataset.startswith("kgqagen"):
        return _adapt_kgqagen(rows, with_distractors=dataset.endswith("_pool"))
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


def sample_metaqa(hop: int, n: int, seed: int = 13, max_triples: int = 20000) -> list[dict[str, Any]]:
    """
    MetaQA (Zhang et al. 2018) vanilla `hop`-hop test questions (hop in {1,2,3}) over the shipped movie KB
    (HF mirror camazlucas/MetaQA). Per question the graph is the full undirected `hop`-neighbourhood of the
    bracketed topic entity (exactly what an entity-anchored retriever with hops=`hop` could reach); questions
    whose neighbourhood exceeds `max_triples` are skipped (the filter is reported by the caller).
    Row schema matches RoG-webqsp: id, question, answer, q_entity, a_entity, graph.
    """
    import collections
    import re
    kb = hf_hub_download("camazlucas/MetaQA", "kb/kb.txt", repo_type="dataset")
    triples: list[tuple[str, str, str]] = []
    for line in open(kb, encoding="utf8"):
        p = line.rstrip("\n").split("|")
        if len(p) == 3:
            triples.append((p[0], p[1], p[2]))
    adj: dict[str, list[int]] = collections.defaultdict(list)
    for i, (h, _, t) in enumerate(triples):
        adj[h].append(i)
        adj[t].append(i)
    qa = hf_hub_download("camazlucas/MetaQA", f"{hop}-hop/vanilla/qa_test.txt", repo_type="dataset")
    lines = [l.rstrip("\n") for l in open(qa, encoding="utf8") if "\t" in l]
    rng = random.Random(seed)
    rng.shuffle(lines)
    out: list[dict[str, Any]] = []
    for k, line in enumerate(lines):
        if len(out) >= n:
            break
        q, a = line.split("\t", 1)
        m = re.search(r"\[(.+?)\]", q)
        if not m:
            continue
        ent = m.group(1)
        frontier, seen, nodes = {ent}, set(), {ent}
        for _ in range(hop):
            nxt = set()
            for x in frontier:
                for i in adj.get(x, ()):
                    if i not in seen:
                        seen.add(i)
                        nxt.update((triples[i][0], triples[i][2]))
            frontier = nxt - nodes
            nodes |= nxt
        if not seen or len(seen) > max_triples:
            continue
        answers = [x for x in a.split("|") if x]
        out.append({
            "id": f"metaqa{hop}_{k}", "question": q.replace("[", "").replace("]", ""),
            "answer": answers, "q_entity": [ent], "a_entity": answers,
            "graph": [list(triples[i]) for i in sorted(seen)],
        })
    return out
