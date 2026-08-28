"""
On-disk cache for LLM responses, keyed by the exact request.

Motivation: the benchmark evaluates several configurations over the same
questions, and configurations frequently converge on an identical prompt (the
same pruned context, the same sub-question). Re-runs after a crash, a metric
change, or an analysis fix would otherwise pay full price for calls whose inputs
have not changed at all.

What is cached
--------------
The key is a SHA-256 over (model, system, user, verbosity, effort). Anything that
changes the request changes the key, so a prompt edit or a model switch misses
cleanly rather than silently serving a stale answer.

Token counts and latency are cached alongside the text. Replaying them is what
keeps the efficiency tables honest: a cache hit reports the tokens and wall-clock
the call actually cost when it was really issued, instead of reporting zero and
flattering the system. Every hit is flagged so the proportion of replayed
measurements is auditable.

Sampling and the cache
----------------------
Serving a cached completion removes sampling noise. That is exactly what you want
for resumes and for ablations that must differ only in the variable under test —
and exactly what you do NOT want when *measuring* run-to-run variance. Set
`LLM_CACHE=0` (or pass `no_cache=True`) for stochasticity replicates.

Control
-------
    LLM_CACHE=1|0            enable/disable (default 1)
    LLM_CACHE_PATH=<path>    sqlite file (default results/llm_cache.sqlite)
"""

import hashlib
import json
import os
import sqlite3
import threading
from typing import Optional

_DEFAULT_PATH = "results/llm_cache.sqlite"
_conn: Optional[sqlite3.Connection] = None
_lock = threading.Lock()

_STATS = {"hits": 0, "misses": 0, "writes": 0}


def enabled() -> bool:
    return os.getenv("LLM_CACHE", "1").lower() not in ("0", "false", "no")


def _path() -> str:
    return os.getenv("LLM_CACHE_PATH", _DEFAULT_PATH)


def _get_conn() -> sqlite3.Connection:
    global _conn
    if _conn is None:
        path = _path()
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        # check_same_thread=False: the KG fan-out runs threads; every access is
        # serialised through _lock below.
        _conn = sqlite3.connect(path, check_same_thread=False, timeout=30.0)
        # WAL + a busy timeout so several benchmark *processes* (e.g. one per
        # dataset, run in parallel to halve wall-clock) can share one cache
        # without "database is locked". Readers do not block the writer under
        # WAL, which is the access pattern here: many hits, occasional write.
        _conn.execute("PRAGMA journal_mode=WAL")
        _conn.execute("PRAGMA busy_timeout=30000")
        _conn.execute("PRAGMA synchronous=NORMAL")
        _conn.execute("""
            CREATE TABLE IF NOT EXISTS responses (
                key           TEXT PRIMARY KEY,
                model         TEXT,
                text          TEXT,
                input_tokens  INTEGER,
                output_tokens INTEGER,
                latency_s     REAL,
                created_at    REAL
            )
        """)
        _conn.commit()
    return _conn


def make_key(model: str, system: str, user: str, verbosity: str, effort: str) -> str:
    payload = json.dumps(
        {"model": model, "system": system, "user": user,
         "verbosity": verbosity, "effort": effort},
        sort_keys=True, ensure_ascii=False,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def get(key: str) -> Optional[dict]:
    if not enabled():
        return None
    with _lock:
        row = _get_conn().execute(
            "SELECT text, input_tokens, output_tokens, latency_s "
            "FROM responses WHERE key = ?", (key,)
        ).fetchone()
    if row is None:
        _STATS["misses"] += 1
        return None
    _STATS["hits"] += 1
    return {"text": row[0], "input_tokens": row[1] or 0,
            "output_tokens": row[2] or 0, "latency_s": row[3] or 0.0}


def put(key: str, model: str, text: str, input_tokens: int,
        output_tokens: int, latency_s: float) -> None:
    if not enabled():
        return
    # Never cache an empty completion: those come from API errors, and caching
    # one would make a transient failure permanent for every later run.
    if not text:
        return
    import time
    with _lock:
        conn = _get_conn()
        conn.execute(
            "INSERT OR REPLACE INTO responses "
            "(key, model, text, input_tokens, output_tokens, latency_s, created_at) "
            "VALUES (?,?,?,?,?,?,?)",
            (key, model, text, input_tokens, output_tokens, latency_s, time.time()),
        )
        conn.commit()
    _STATS["writes"] += 1


def stats() -> dict:
    total = _STATS["hits"] + _STATS["misses"]
    return {**_STATS,
            "hit_rate": round(_STATS["hits"] / total, 3) if total else 0.0}


def reset_stats() -> None:
    for k in _STATS:
        _STATS[k] = 0


def size() -> int:
    if not os.path.exists(_path()):
        return 0
    with _lock:
        return _get_conn().execute("SELECT COUNT(*) FROM responses").fetchone()[0]
