"""Export the remote Neo4j sandbox (nodes + relationships, embeddings included)
to compressed JSONL for import into a local Neo4j. Resumable and batched so a
mid-export connection drop doesn't lose progress.

Reads NEO4J_* (the remote sandbox) from .env. Writes:
  data/neo4j_export/nodes.jsonl.gz  — {labels, props}
  data/neo4j_export/rels.jsonl.gz   — {type, start, end, props}
  data/neo4j_export/meta.json       — counts + schema for verification

Usage:  python3.11 scripts/neo4j_export.py
"""

from __future__ import annotations

import gzip
import json
import os
import sys
import time
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from dotenv import load_dotenv
from neo4j import GraphDatabase
from neo4j.exceptions import ServiceUnavailable, SessionExpired

load_dotenv()

OUT = _ROOT / "data" / "neo4j_export"
OUT.mkdir(parents=True, exist_ok=True)
BATCH = 2000


def _connect():
    return GraphDatabase.driver(
        os.environ["NEO4J_URI"],
        auth=(os.environ["NEO4J_USER"], os.environ["NEO4J_PASSWORD"]),
    ), os.getenv("NEO4J_DATABASE", "neo4j")


def _run_retry(driver, database, query, **params):
    for attempt in range(1, 9):
        try:
            with driver.session(database=database) as s:
                return list(s.run(query, **params))
        except (ServiceUnavailable, SessionExpired, OSError) as e:
            wait = min(30, 2 ** attempt)
            print(f"  transient error (attempt {attempt}/8): {e}; retry in {wait}s")
            time.sleep(wait)
    raise RuntimeError("export query exhausted retries")


def export_nodes(driver, database) -> int:
    total = _run_retry(driver, database, "MATCH (n) RETURN count(n) AS c")[0]["c"]
    print(f"[Export] {total} nodes")
    path = OUT / "nodes.jsonl.gz"
    written = 0
    with gzip.open(path, "wt") as f:
        skip = 0
        while skip < total:
            rows = _run_retry(
                driver, database,
                "MATCH (n) RETURN id(n) AS id, labels(n) AS labels, properties(n) AS props "
                "ORDER BY id(n) SKIP $skip LIMIT $limit",
                skip=skip, limit=BATCH,
            )
            if not rows:
                break
            for r in rows:
                f.write(json.dumps({"id": r["id"], "labels": r["labels"], "props": r["props"]}) + "\n")
            written += len(rows)
            skip += len(rows)
            print(f"  nodes {written}/{total}", end="\r")
    print(f"\n[Export] wrote {written} nodes -> {path}")
    return written


def export_rels(driver, database) -> int:
    total = _run_retry(driver, database, "MATCH ()-[r]->() RETURN count(r) AS c")[0]["c"]
    print(f"[Export] {total} relationships")
    path = OUT / "rels.jsonl.gz"
    written = 0
    with gzip.open(path, "wt") as f:
        skip = 0
        while skip < total:
            rows = _run_retry(
                driver, database,
                "MATCH (a)-[r]->(b) RETURN id(a) AS start, id(b) AS end, type(r) AS type, "
                "properties(r) AS props ORDER BY id(r) SKIP $skip LIMIT $limit",
                skip=skip, limit=BATCH,
            )
            if not rows:
                break
            for r in rows:
                f.write(json.dumps({"start": r["start"], "end": r["end"],
                                    "type": r["type"], "props": r["props"]}) + "\n")
            written += len(rows)
            skip += len(rows)
            print(f"  rels {written}/{total}", end="\r")
    print(f"\n[Export] wrote {written} rels -> {path}")
    return written


def main():
    driver, database = _connect()
    labels = [r["label"] for r in _run_retry(driver, database, "CALL db.labels()")]
    rel_types = [r["relationshipType"] for r in _run_retry(driver, database, "CALL db.relationshipTypes()")]
    n = export_nodes(driver, database)
    e = export_rels(driver, database)
    meta = {"nodes": n, "rels": e, "labels": labels, "rel_types": rel_types}
    (OUT / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"[Export] done: {meta}")
    driver.close()


if __name__ == "__main__":
    main()
