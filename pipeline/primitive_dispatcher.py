"""
Stage 2 — Primitive Dispatcher.
Routes each DecompositionNode to the appropriate KG retrieval primitive
and executes nodes in topological order.
"""

import os
from typing import Any

import numpy as np
from sentence_transformers import SentenceTransformer

from kg.graph_store import LocalGraphStore
from pipeline.query_decomposer import DecompositionNode, DecompositionTree

_encoder: SentenceTransformer | None = None


def _get_encoder() -> SentenceTransformer:
    global _encoder
    if _encoder is None:
        model_name = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
        _encoder = SentenceTransformer(model_name)
    return _encoder


def dispatch_tree(tree: DecompositionTree, graph: LocalGraphStore) -> dict[str, list[str]]:
    """
    Execute all nodes in topological order.
    Returns a dict mapping node_id → list of retrieved entity IDs.
    """
    results: dict[str, list[str]] = {}
    for node in tree.execution_order():
        results[node.id] = _dispatch_node(node, graph, results)
        print(f"[Dispatcher] {node.id} ({node.type}): {len(results[node.id])} results")
    return results


def _dispatch_node(
    node: DecompositionNode,
    graph: LocalGraphStore,
    prev_results: dict[str, list[str]],
) -> list[str]:
    if node.type == "entity_lookup":
        return _entity_lookup(node, graph)
    elif node.type == "relational_traversal":
        return _relational_traversal(node, graph, prev_results)
    elif node.type == "intersection":
        return _intersection(node, prev_results)
    elif node.type == "temporal_filter":
        return _temporal_filter(node, graph, prev_results)
    else:
        print(f"[Dispatcher] Unknown node type: {node.type}")
        return []


def _entity_lookup(node: DecompositionNode, graph: LocalGraphStore) -> list[str]:
    """Vector similarity search over nodes of the specified type.

    Uses the graph store's own encoder when it has one (e.g. Neo4jGraphStore's
    SPECTER2 encoder, which matches its vector index) so query and index
    embeddings always live in the same space; falls back to the generic
    module-level encoder for the local backend.
    """
    encoder = getattr(graph, "encoder", None) or _get_encoder()
    query_emb = encoder.encode([node.description], show_progress_bar=False)[0]
    top_k = int(os.getenv("MAX_ENTITY_RESULTS", "10"))
    ranked = graph.vector_search(query_emb, node_type=node.node_type, top_k=top_k)
    if ranked:
        return [nid for nid, _ in ranked]

    # Vector search came back empty — on backends that expose a keyword/
    # full-text fallback (Neo4jGraphStore, while its vector index is still
    # being backfilled, or for exact-term queries embeddings miss), try that
    # before giving up so the standard pipeline degrades gracefully instead
    # of going fully blind.
    keyword_search = getattr(graph, "keyword_search", None)
    if keyword_search and node.node_type == "Work":
        ranked = keyword_search(node.description, top_k=top_k)
        return [nid for nid, _ in ranked]
    return []


# LLM-planned hop specs are not always schema-perfect: the model sometimes
# emits the backend's native relationship names (AUTHOR/CITED/VENUE) or other
# aliases instead of the logical vocabulary. Normalize deterministically so a
# hop is never silently dropped over a spelling variant.
_EDGE_SYNONYMS = {
    "AUTHORED_BY": "AUTHORED_BY",
    "AUTHOR": "AUTHORED_BY",
    "HAS_AUTHOR": "AUTHORED_BY",
    "WRITTEN_BY": "AUTHORED_BY",
    "CITES": "CITES",
    "CITED": "CITES",
    "CITED_BY": "CITES",  # direction handled by the flip fallback below
    "REFERENCES": "CITES",
    "PUBLISHED_IN": "PUBLISHED_IN",
    "VENUE": "PUBLISHED_IN",
    "PUBLISHED_AT": "PUBLISHED_IN",
    "HAS_CONCEPT": "HAS_CONCEPT",
    "CONCEPT": "HAS_CONCEPT",
    "AFFILIATED_WITH": "AFFILIATED_WITH",
    "AFFILIATION": "AFFILIATED_WITH",
}


def _normalize_hop(hop: dict) -> dict:
    edge = hop.get("edge")
    if edge:
        canonical = _EDGE_SYNONYMS.get(str(edge).strip().upper().replace(" ", "_"))
        if canonical and canonical != edge:
            hop = {**hop, "edge": canonical}
    return hop


def _flip(direction: str) -> str:
    return "in" if direction == "out" else "out"


def _traverse_with_recovery(graph, start_nodes: list[str], hops: list[dict]) -> list[str]:
    """Execute hops one at a time; if a hop yields nothing, retry it once with
    the direction flipped. Edge direction is a fixed property of the KG schema
    (e.g. Work-AUTHORED_BY->Author), but the LLM planner routinely guesses it
    wrong — a wrong guess used to silently zero out the whole traversal."""
    current = list(start_nodes)
    for hop in hops:
        hop = _normalize_hop(hop)
        nxt = graph.multi_hop(current, [hop])
        if not nxt and hop.get("edge"):
            direction = hop.get("direction", "out")
            flipped = {**hop, "direction": _flip(direction)}
            nxt = graph.multi_hop(current, [flipped])
            if nxt:
                print(f"[Dispatcher] hop {hop.get('edge')}/{direction} was empty; "
                      f"recovered by flipping direction to {flipped['direction']}")
        current = nxt
        if not current:
            break
    return current


def _relational_traversal(
    node: DecompositionNode,
    graph: LocalGraphStore,
    prev_results: dict[str, list[str]],
) -> list[str]:
    """Multi-hop graph traversal starting from a prior result set."""
    depends_on = node.depends_on
    if not depends_on or depends_on not in prev_results:
        print(f"[Dispatcher] Missing dependency '{depends_on}' for {node.id}")
        return []
    start_nodes = prev_results[depends_on]
    if not start_nodes:
        return []

    hops = node.hops
    if not hops:
        # Default: one hop outward on AUTHORED_BY
        hops = [{"edge": "AUTHORED_BY", "direction": "out"}]

    # Separate intermediate hops from final constraint hop
    # The last hop that has a filter_value is a constraint (find nodes matching filter),
    # but we want to return the nodes *before* the last hop that pass the constraint.
    # Strategy: if the last hop has a filter, we check that the intermediate node
    # has at least one neighbor matching the filter.
    if len(hops) >= 2 and hops[-1].get("filter_value"):
        constraint_hop = _normalize_hop(hops[-1])
        traversal_hops = hops[:-1]

        # Get intermediate nodes via traversal_hops (with direction recovery)
        intermediate = set(_traverse_with_recovery(graph, start_nodes, traversal_hops))

        # Filter intermediate nodes: keep those that have a neighbor satisfying
        # the constraint. Batched when the store supports it (one round trip
        # per direction instead of one get_neighbors call per node).
        qualified = []
        directions = [constraint_hop.get("direction", "out")]
        for direction in directions + [_flip(directions[0])]:
            get_neighbors_batch = getattr(graph, "get_neighbors_batch", None)
            if get_neighbors_batch:
                neighbor_map = get_neighbors_batch(
                    list(intermediate), edge_type=constraint_hop.get("edge"), direction=direction,
                )
            else:
                neighbor_map = {
                    mid: graph.get_neighbors(mid, edge_type=constraint_hop.get("edge"), direction=direction)
                    for mid in intermediate
                }
            all_neighbors = list({nb for nbs in neighbor_map.values() for nb in nbs})
            get_nodes_batch = getattr(graph, "get_nodes_batch", None)
            if get_nodes_batch:
                nb_data_map = get_nodes_batch(all_neighbors)
            else:
                nb_data_map = {nb: (graph.get_node(nb) or {}) for nb in all_neighbors}

            filter_attr = constraint_hop.get("filter_attr", "display_name")
            filter_value = constraint_hop.get("filter_value", "").lower()
            for mid_node, neighbors in neighbor_map.items():
                for nb in neighbors:
                    attr_val = str(nb_data_map.get(nb, {}).get(filter_attr, "")).lower()
                    if filter_value in attr_val:
                        qualified.append(mid_node)
                        break
            if qualified:
                break  # constraint satisfied in this direction; no flip needed
        return qualified
    else:
        return _traverse_with_recovery(graph, start_nodes, hops)


def _intersection(
    node: DecompositionNode,
    prev_results: dict[str, list[str]],
) -> list[str]:
    """Set intersection of two prior result sets."""
    deps = node.depends_on
    if not isinstance(deps, list) or len(deps) < 2:
        print(f"[Dispatcher] Intersection node {node.id} needs 2 depends_on")
        return []
    sets = [set(prev_results.get(d, [])) for d in deps]
    result = sets[0]
    for s in sets[1:]:
        result = result & s
    # If intersection is empty, fall back to union (graceful degradation)
    if not result:
        print(f"[Dispatcher] Intersection empty for {node.id}, falling back to union")
        result = sets[0]
        for s in sets[1:]:
            result = result | s
    return list(result)


def _temporal_filter(
    node: DecompositionNode,
    graph: LocalGraphStore,
    prev_results: dict[str, list[str]],
) -> list[str]:
    """Filter a prior result set by publication_year."""
    depends_on = node.depends_on
    if not depends_on or depends_on not in prev_results:
        return []
    candidates = prev_results[depends_on]
    return graph.filter_nodes_by_attr(candidates, "publication_year", node.operator, node.year)
