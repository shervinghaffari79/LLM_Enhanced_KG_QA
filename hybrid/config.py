"""Deterministic thresholds and budgets for the hub's policy table (A1).

Everything that decides a route lives here so ablations can swap a single
config, and two runs with the same config take the same route.
"""

import os

# --- LLM (single model everywhere, per thesis constraint) -------------------
MODEL = os.getenv("LLM_MODEL", "gpt-5.4-nano")

# --- Profile-building conversation ------------------------------------------
# Hard cap on Dialog<->User exchanges before planning. Env-tunable so the
# interactive UI can keep profiling short (2) while batch runs go deeper.
MAX_PROFILE_TURNS = int(os.getenv("MAX_PROFILE_TURNS", "8"))
MAX_CLARIFY = 2         # max disambiguation questions per conversation (clarify
                        # whenever needed, but bounded so it can't loop forever)

# --- Staleness (recency + contradiction) ------------------------------------
STALE_TURNS = 3         # an active entry older than this (in profile turns) is
                        # re-validated against the current profile by the Memory Agent

# --- Memory Agent tool loop --------------------------------------------------
MAX_MEMORY_TOOL_STEPS = 6   # bounded tool-calling loop per memory turn (termination)

# --- Cypher fallback agent (Neo4j backend only) ------------------------------
MAX_CYPHER_TOOL_STEPS = 8         # bounded tool-calling loop for the multi-hop Cypher fallback
MIN_TRIPLES_FOR_GOOD_RESULT = 2   # below this, HDQA's fixed-pipeline result counts as "poor/empty"

# --- Multi-query KG fan-out --------------------------------------------------
# Queries run CONCURRENTLY in one hdqa visit (kg_agent), so wall-clock cost is
# the slowest query, not the sum. 2 balances coverage vs. interactive latency;
# env-tunable for batch/benchmark runs that want wider coverage.
MAX_KG_QUERIES = int(os.getenv("MAX_KG_QUERIES", "2"))

# --- Revisor rubric -> PASS (derived by the orchestrator, not the LLM) ------
PASS_FAITHFULNESS = 4
PASS_RELEVANCE = 4
PASS_COVERAGE = 3

# --- Bounded loops (guaranteed termination) ----------------------------------
MAX_RESEARCH = 1        # research-refine cycles
MAX_REFINE = 1          # hdqa-refine cycles

# --- Research agent ------------------------------------------------------------
DDG_MAX_RESULTS = 5

# --- HDQA pool building (mirrors bench/batch_queries.py) ----------------------
SUB_FETCH = 2
N_PER_TOPIC = 50

# --- Persistence (long-range: survives across sessions) ----------------------
KG_PERSIST_PATH = os.getenv("HYBRID_KG_PATH", "results/hybrid_kg.json")
MEM_PERSIST_PATH = os.getenv("HYBRID_MEM_PATH", "results/hybrid_memory.json")

# --- KG ingestion (web write-back) -------------------------------------------
INGEST_MIN_FAITHFULNESS = 3   # only ingest web results if the Revisor's
                              # faithfulness on the web-augmented answer is >= this
                              # (i.e. the web evidence was judged usable/valid)
