"""Selects the graph storage backend via the GRAPH_BACKEND env var.

  local (default) -> LocalGraphStore  (NetworkX + JSON, current OpenAlex demo/eval)
  neo4j           -> Neo4jGraphStore  (remote Citations sandbox, pre-2017 papers)
"""

import os


def get_graph_store():
    backend = os.getenv("GRAPH_BACKEND", "local").lower()
    if backend == "neo4j":
        from kg.neo4j_store import Neo4jGraphStore

        return Neo4jGraphStore()
    from kg.graph_store import LocalGraphStore

    return LocalGraphStore()
