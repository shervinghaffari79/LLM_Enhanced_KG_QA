"""One-time (resumable) backfill: embed every Article in the Neo4j Citations
sandbox with SPECTER2, then create the native vector index used by
Neo4jGraphStore.vector_search for entity_lookup.

Safe to interrupt and re-run: articles are processed in pages of
`--batch-size`, and each page is selected with `WHERE a.embedding IS NULL`, so
already-embedded articles are always skipped.

Usage:
    python3.11 scripts/neo4j_backfill_embeddings.py [--batch-size 500] [--dry-run]
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from dotenv import load_dotenv
from neo4j import GraphDatabase
from neo4j.exceptions import ServiceUnavailable, SessionExpired
from tqdm.auto import tqdm

load_dotenv()

from kg.specter2_encoder import EMBEDDING_DIM, get_specter2_encoder  # noqa: E402

ARTICLE_VECTOR_INDEX = "article_embedding"

# This sandbox host occasionally drops the bolt connection mid-transfer
# (seen both on initial connect and mid-write); retry transient network
# errors with a fresh driver rather than failing the whole run.
_RETRYABLE = (ServiceUnavailable, SessionExpired, OSError)
_MAX_RETRIES = 6


class Neo4jConn:
    """Thin wrapper that retries transient connection errors by rebuilding
    the driver, so a mid-transfer drop doesn't kill the whole backfill."""

    def __init__(self):
        self.uri = os.environ["NEO4J_URI"]
        self.user = os.environ["NEO4J_USER"]
        self.password = os.environ["NEO4J_PASSWORD"]
        self.database = os.getenv("NEO4J_DATABASE", "neo4j")
        self.driver = GraphDatabase.driver(self.uri, auth=(self.user, self.password))

    def _reconnect(self) -> None:
        try:
            self.driver.close()
        except Exception:
            pass
        self.driver = GraphDatabase.driver(self.uri, auth=(self.user, self.password))

    def run(self, query: str, **params) -> list:
        last_err = None
        for attempt in range(1, _MAX_RETRIES + 1):
            try:
                with self.driver.session(database=self.database) as s:
                    return [r.data() for r in s.run(query, **params)]
            except _RETRYABLE as e:
                last_err = e
                wait = min(30, 2 * attempt)
                print(f"[Backfill] transient connection error (attempt {attempt}/{_MAX_RETRIES}): "
                      f"{e}; reconnecting in {wait}s...")
                time.sleep(wait)
                self._reconnect()
        raise last_err

    def close(self) -> None:
        self.driver.close()


def _pending_count(conn: Neo4jConn) -> int:
    return conn.run("MATCH (a:Article) WHERE a.embedding IS NULL RETURN count(a) AS c")[0]["c"]


def _fetch_page(conn: Neo4jConn, limit: int):
    return conn.run(
        """
        MATCH (a:Article) WHERE a.embedding IS NULL
        RETURN a.index AS idx, a.title AS title, a.abstract AS abstract
        LIMIT $limit
        """,
        limit=limit,
    )


def _write_embeddings(conn: Neo4jConn, rows: list[dict], embeddings) -> None:
    payload = [
        {"idx": r["idx"], "emb": emb.tolist()} for r, emb in zip(rows, embeddings)
    ]
    conn.run(
        """
        UNWIND $rows AS row
        MATCH (a:Article {index: row.idx})
        SET a.embedding = row.emb
        """,
        rows=payload,
    )


def _create_vector_index(conn: Neo4jConn) -> None:
    conn.run(
        f"""
        CREATE VECTOR INDEX {ARTICLE_VECTOR_INDEX} IF NOT EXISTS
        FOR (a:Article) ON (a.embedding)
        OPTIONS {{indexConfig: {{`vector.dimensions`: $dim, `vector.similarity_function`: 'cosine'}}}}
        """,
        dim=EMBEDDING_DIM,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch-size", type=int, default=500, help="rows per encode+write page")
    parser.add_argument("--limit", type=int, default=None,
                         help="stop after this many total rows (for bounded test runs); default: all pending")
    parser.add_argument("--dry-run", action="store_true", help="only report pending count, no writes")
    args = parser.parse_args()

    conn = Neo4jConn()
    total = _pending_count(conn)
    if args.limit is not None:
        total = min(total, args.limit)
    print(f"[Backfill] {total} Article(s) to embed this run.")
    if args.dry_run or total == 0:
        if total == 0:
            print("[Backfill] Nothing to do — creating/confirming vector index.")
            _create_vector_index(conn)
        conn.close()
        return

    encoder = get_specter2_encoder()
    done = 0
    with tqdm(total=total, desc="[Backfill] embedding Articles") as bar:
        while done < total:
            page_size = min(args.batch_size, total - done)
            rows = _fetch_page(conn, page_size)
            if not rows:
                break
            texts = [f"{r['title'] or ''}. {r['abstract'] or ''}" for r in rows]
            embeddings = encoder.encode(texts, batch_size=16, show_progress_bar=False)
            _write_embeddings(conn, rows, embeddings)
            done += len(rows)
            bar.update(len(rows))

    remaining = _pending_count(conn)
    print(f"[Backfill] Embedded {done} Article(s) this run; {remaining} still pending.")
    if remaining == 0:
        print("[Backfill] All Articles embedded — creating vector index...")
        _create_vector_index(conn)
        print(f"[Backfill] Done. Vector index '{ARTICLE_VECTOR_INDEX}' ready "
              f"({EMBEDDING_DIM}-dim, cosine).")
    else:
        print("[Backfill] Partial run (--limit set or interrupted) — rerun without "
              "--limit to finish before the vector index is created.")
    conn.close()


if __name__ == "__main__":
    main()
