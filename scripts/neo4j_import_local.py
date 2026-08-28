"""Import the exported graph (scripts/neo4j_export.py output) into a LOCAL
Neo4j, recreating uniqueness constraints and the SPECTER2 Article vector index.

Reads LOCAL_NEO4J_URI / LOCAL_NEO4J_USER / LOCAL_NEO4J_PASSWORD from the env
(defaults: bolt://localhost:7687 / neo4j / localpassword). Idempotent via MERGE
on the native keys; safe to re-run after an interruption.

Usage:  python3.11 scripts/neo4j_import_local.py
"""

from __future__ import annotations

import gzip
import json
import os
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from dotenv import load_dotenv
from neo4j import GraphDatabase

load_dotenv()

IN = _ROOT / "data" / "neo4j_export"
BATCH = 1000
EMB_DIM = int(os.getenv("NEO4J_EMBEDDING_DIM", "768"))

# Native unique key per label (must match kg/neo4j_store.KEY_PROP).
KEY_PROP = {"Article": "index", "Author": "name", "Venue": "name"}


def _connect():
    return GraphDatabase.driver(
        os.getenv("LOCAL_NEO4J_URI", "bolt://localhost:7687"),
        auth=(os.getenv("LOCAL_NEO4J_USER", "neo4j"),
              os.getenv("LOCAL_NEO4J_PASSWORD", "localpassword")),
    )


def _iter(path):
    with gzip.open(path, "rt") as f:
        for line in f:
            yield json.loads(line)


def create_constraints(session):
    for label, key in KEY_PROP.items():
        session.run(
            f"CREATE CONSTRAINT {label.lower()}_key IF NOT EXISTS "
            f"FOR (n:{label}) REQUIRE n.{key} IS UNIQUE"
        )
    print("[Import] constraints ensured")


# Built during node import: source id(n) -> (label, key_prop, key_value), so
# relationships can be matched by portable native keys without any extra DB
# round trips (137K entries is trivial in memory).
_ID_MAP: dict[int, tuple[str, str, object]] = {}


def import_nodes(session) -> int:
    buf: dict[str, list] = {}
    written = 0

    def flush(label):
        rows = buf.get(label)
        if not rows:
            return
        native = KEY_PROP.get(label)
        # A label can hold both sandbox-native nodes (keyed by index/name) and
        # app-added nodes (OpenAlex/web ingestion, keyed by kg_id). Pick each
        # node's key by which is actually present, and MERGE each key group
        # separately so no MERGE ever sees a null key.
        by_key: dict[str, list] = {}
        for r in rows:
            props = r["props"]
            if native and props.get(native) is not None:
                mk = native
            elif props.get("kg_id") is not None:
                mk = "kg_id"
            else:
                continue  # unkeyable node — skip (no stable identity)
            by_key.setdefault(mk, []).append(r)
            _ID_MAP[r["id"]] = (label, mk, props.get(mk))
        for mk, group in by_key.items():
            session.run(
                f"UNWIND $rows AS row MERGE (n:{label} {{{mk}: row.props.{mk}}}) "
                f"SET n += row.props",
                rows=group,
            )
        buf[label] = []

    for node in _iter(IN / "nodes.jsonl.gz"):
        label = node["labels"][0] if node["labels"] else "Node"
        buf.setdefault(label, []).append(node)
        if len(buf[label]) >= BATCH:
            flush(label)
            written += BATCH
            print(f"  nodes ~{written}", end="\r")
    for label in list(buf):
        flush(label)
    print(f"\n[Import] nodes done ({len(_ID_MAP)} id-mapped)")
    return written


def import_rels(session) -> int:
    written = 0
    for rels in _batched(_iter(IN / "rels.jsonl.gz")):
        # Group by (rel type, start label, end label): type/label can't be
        # parameterized, and matching by the concrete label uses the unique
        # constraint index for a fast lookup.
        groups: dict[tuple, list] = {}
        for r in rels:
            s_ = _ID_MAP.get(r["start"])
            e_ = _ID_MAP.get(r["end"])
            if not s_ or not e_:
                continue
            slabel, skey, sval = s_
            elabel, ekey, eval_ = e_
            groups.setdefault((r["type"], slabel, skey, elabel, ekey), []).append(
                {"s": sval, "e": eval_, "props": r["props"]}
            )
        for (rtype, slabel, skey, elabel, ekey), batch in groups.items():
            session.run(
                f"UNWIND $rows AS row "
                f"MATCH (a:{slabel} {{{skey}: row.s}}), (b:{elabel} {{{ekey}: row.e}}) "
                f"MERGE (a)-[rel:{rtype}]->(b) SET rel += row.props",
                rows=batch,
            )
            written += len(batch)
        print(f"  rels ~{written}", end="\r")
    print("\n[Import] rels done")
    return written


def _batched(it, n=BATCH):
    buf = []
    for x in it:
        buf.append(x)
        if len(buf) >= n:
            yield buf
            buf = []
    if buf:
        yield buf


def create_vector_index(session):
    session.run(
        f"CREATE VECTOR INDEX article_embedding IF NOT EXISTS "
        f"FOR (a:Article) ON (a.embedding) "
        f"OPTIONS {{indexConfig: {{`vector.dimensions`: $dim, "
        f"`vector.similarity_function`: 'cosine'}}}}",
        dim=EMB_DIM,
    )
    session.run(
        "CREATE FULLTEXT INDEX article_fulltext IF NOT EXISTS "
        "FOR (a:Article) ON EACH [a.title, a.abstract]"
    )
    print("[Import] vector + fulltext indexes ensured")


def main():
    driver = _connect()
    db = os.getenv("LOCAL_NEO4J_DATABASE", "neo4j")
    with driver.session(database=db) as s:
        create_constraints(s)
        import_nodes(s)
        import_rels(s)
        create_vector_index(s)
        counts = s.run("MATCH (n) RETURN count(n) AS c").single()["c"]
        rels = s.run("MATCH ()-[r]->() RETURN count(r) AS c").single()["c"]
        emb = s.run("MATCH (a:Article) WHERE a.embedding IS NOT NULL RETURN count(a) AS c").single()["c"]
        print(f"[Import] LOCAL now has {counts} nodes, {rels} rels, {emb} embedded Articles")
    driver.close()


if __name__ == "__main__":
    main()
