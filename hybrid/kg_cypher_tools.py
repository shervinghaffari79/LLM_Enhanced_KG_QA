"""Neo4jGraphStore methods exposed as LangChain tools for the Cypher fallback
agent (hybrid/kg_cypher_agent.py).

Every tool is a thin wrapper around a fixed, parameterized Neo4jGraphStore
method — the LLM never writes or generates Cypher itself, it only chooses
which deterministic template to call and with what arguments. This keeps the
"KG model" tool-safe (no injection surface) while giving it enough primitives
(schema introspection, vector + keyword search, neighbor/multi-hop traversal,
attribute filtering, shared-neighbor and bounded-path queries) to cover
complex multi-hop questions the fixed HDQA decomposition tree doesn't reach.

Schema-adaptive: describe_graph_schema() re-queries db.labels()/
relationshipTypes() every call, so as the OpenAlex researcher agent adds
Concept/Institution nodes or HAS_CONCEPT/AFFILIATED_WITH edges, the tool
immediately reflects that — no code change needed here.
"""

from __future__ import annotations

from typing import Literal, Optional

from langchain_core.tools import tool

from kg.neo4j_store import Neo4jGraphStore


def make_cypher_tools(store: Neo4jGraphStore) -> list:
    seen_works: dict[str, dict] = {}  # node_id -> node data, for papers surfaced during the run

    @tool
    def describe_graph_schema() -> str:
        """Get the CURRENT graph schema: which node types and relationship
        types actually exist right now, with live counts and properties.
        Always call this first — the graph grows over time (new node types,
        relationships, or properties may exist that weren't here before)."""
        return store.describe_schema()

    @tool
    def vector_search_articles(query: str, top_k: int = 10) -> list[dict]:
        """Semantic similarity search over paper title+abstract (SPECTER2
        embeddings). Best for topical/conceptual queries ('papers about X')."""
        emb = store.encoder.encode([query], show_progress_bar=False)[0]
        ranked = store.vector_search(emb, node_type="Work", top_k=top_k)
        out = []
        for nid, score in ranked:
            node = store.get_node(nid)
            if node:
                seen_works[nid] = node
            out.append({"id": nid, "score": round(float(score), 4),
                        "title": node.get("title") if node else None})
        return out

    @tool
    def keyword_search_articles(query: str, top_k: int = 10) -> list[dict]:
        """Exact/literal full-text search over paper title+abstract. Use this
        for named entities (acronyms, method names, author-coined terms) that
        semantic search might miss, or while embeddings are still being
        computed for some papers."""
        ranked = store.keyword_search(query, top_k=top_k)
        out = []
        for nid, score in ranked:
            node = store.get_node(nid)
            if node:
                seen_works[nid] = node
            out.append({"id": nid, "score": round(float(score), 4),
                        "title": node.get("title") if node else None})
        return out

    @tool
    def get_node_info(node_id: str) -> Optional[dict]:
        """Fetch full attributes (title, abstract, year, citation count,
        author/venue name, etc.) for a node id returned by another tool."""
        node = store.get_node(node_id)
        if node and node.get("node_type") == "Work":
            seen_works[node_id] = node
        return node

    @tool
    def get_neighbors(
        node_id: str,
        edge_type: Literal["AUTHORED_BY", "CITES", "PUBLISHED_IN", "HAS_CONCEPT", "AFFILIATED_WITH"],
        direction: Literal["out", "in", "both"] = "out",
    ) -> list[str]:
        """One-hop neighbors of a node via a specific relationship. E.g.
        edge_type=AUTHORED_BY, direction=out on a paper -> its authors;
        direction=in on an author -> their papers. CITES direction=out ->
        papers this one cites; direction=in -> papers that cite this one."""
        return store.get_neighbors(node_id, edge_type=edge_type, direction=direction)

    @tool
    def multi_hop(start_ids: list[str], hops: list[dict]) -> list[str]:
        """Chain multiple hops from a starting node set in one call. Each hop:
        {"edge": one of AUTHORED_BY/CITES/PUBLISHED_IN/HAS_CONCEPT/AFFILIATED_WITH,
         "direction": "out"|"in", "filter_attr": optional attribute name,
         "filter_value": optional substring the neighbor's attribute must contain}.
        Example: papers -> AUTHORED_BY out -> authors -> AUTHORED_BY in -> their
        other papers (co-authorship expansion, 2 hops)."""
        return store.multi_hop(start_ids, hops)

    @tool
    def filter_by_attribute(
        node_ids: list[str],
        attr: Literal["publication_year", "cited_by_count", "title", "display_name"],
        operator: Literal[">=", "<=", "==", "contains"],
        value: str,
    ) -> list[str]:
        """Keep only the node ids whose attribute satisfies the comparison.
        For publication_year/cited_by_count pass value as a numeric string
        (e.g. "2021"); it's cast automatically."""
        cast_value: object = value
        if attr in ("publication_year", "cited_by_count") and operator != "contains":
            try:
                cast_value = int(value)
            except ValueError:
                pass
        return store.filter_nodes_by_attr(node_ids, attr, operator, cast_value)

    @tool
    def shared_neighbors(
        ids_a: list[str],
        ids_b: list[str],
        edge_type: Literal["AUTHORED_BY", "CITES", "PUBLISHED_IN", "HAS_CONCEPT", "AFFILIATED_WITH"],
        direction: Literal["out", "in"] = "out",
    ) -> list[str]:
        """Nodes reachable via edge_type from BOTH group A and group B in one
        query — e.g. authors common to two paper sets (co-authorship overlap:
        'researchers who work on both X and Y'), or papers citing both of two
        prior works. More reliable than intersecting two separate traversals."""
        return store.shared_neighbors(ids_a, ids_b, edge_type=edge_type, direction=direction)

    @tool
    def bounded_path(src_id: str, dst_id: str, max_hops: int = 4) -> Optional[list[str]]:
        """Shortest path between two nodes (any relationship type, either
        direction), capped at max_hops (max 6). Use for 'how are X and Y
        connected' / citation-distance / collaboration-distance questions.
        Returns None if no path exists within the cap."""
        return store.bounded_path(src_id, dst_id, max_hops=max_hops)

    tools = [
        describe_graph_schema,
        vector_search_articles,
        keyword_search_articles,
        get_node_info,
        get_neighbors,
        multi_hop,
        filter_by_attribute,
        shared_neighbors,
        bounded_path,
    ]
    return tools, seen_works
