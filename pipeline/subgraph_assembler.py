"""
Stage 3 — Subgraph Assembler.
Merges all retrieved node sets into a single unified subgraph,
deduplicating by OpenAlex entity ID (guaranteed by NetworkX node identity).
"""

import networkx as nx

from kg.graph_store import LocalGraphStore


def assemble(
    dispatch_results: dict[str, list[str]],
    graph: LocalGraphStore,
) -> nx.MultiDiGraph:
    """
    Union all retrieved node ID sets and extract the induced subgraph
    from the full graph. Includes 1-hop neighbourhood of final results
    for richer context triples.
    """
    all_nodes: set[str] = set()
    for node_ids in dispatch_results.values():
        all_nodes.update(node_ids)

    # Expand by 1 hop to include connecting context nodes. Batched (one round
    # trip per label group) when the store supports it — e.g. Neo4jGraphStore
    # against a remote instance, where a one-call-per-node loop would mean
    # hundreds of sequential network round trips for a large result set.
    expanded: set[str] = set(all_nodes)
    get_neighbors_batch = getattr(graph, "get_neighbors_batch", None)
    if get_neighbors_batch:
        neighbor_map = get_neighbors_batch(list(all_nodes), direction="both")
        for nbs in neighbor_map.values():
            expanded.update(nbs)
    else:
        for node_id in list(all_nodes):
            for nb in graph.get_neighbors(node_id, direction="both"):
                expanded.add(nb)

    subgraph = graph.subgraph_from_nodes(list(expanded))
    print(f"[Assembler] Subgraph: {subgraph.number_of_nodes()} nodes, "
          f"{subgraph.number_of_edges()} edges "
          f"(seed={len(all_nodes)}, expanded={len(expanded)})")
    return subgraph


def linearize_subgraph(subgraph: nx.MultiDiGraph) -> list[str]:
    """
    Convert subgraph edges to (subject, predicate, object) triple strings.
    Uses human-readable labels from node attributes where available.
    """
    triples = []
    for src, dst, data in subgraph.edges(data=True):
        src_attrs = subgraph.nodes.get(src, {})
        dst_attrs = subgraph.nodes.get(dst, {})
        src_label = _node_label(src, src_attrs)
        dst_label = _node_label(dst, dst_attrs)
        rel = data.get("rel", "RELATED_TO")
        triples.append(f"({src_label}, {rel}, {dst_label})")
    return triples


def _node_label(node_id: str, attrs: dict) -> str:
    """Build a human-readable label for a node."""
    label = (
        attrs.get("title")
        or attrs.get("display_name")
        or attrs.get("name")
        or node_id
    )
    year = attrs.get("publication_year")
    cited = attrs.get("cited_by_count")
    extras = []
    if year:
        extras.append(str(year))
    if cited is not None:
        extras.append(f"cited:{cited}")
    if extras:
        label = f"{label} [{', '.join(extras)}]"
    return label
