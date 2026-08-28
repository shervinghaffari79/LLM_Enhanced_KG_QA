"""
Local graph store backed by NetworkX MultiDiGraph.
Schema mirrors OpenAlex: Works, Authors, Concepts, Institutions.
Edge types: AUTHORED_BY, HAS_CONCEPT, CITES, AFFILIATED_WITH.
"""

import json
import os
from typing import Any, Optional

import networkx as nx
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity


class LocalGraphStore:
    def __init__(self):
        self.graph = nx.MultiDiGraph()

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        data = nx.node_link_data(self.graph)
        # numpy arrays are not JSON-serializable; convert to lists
        for node in data["nodes"]:
            if "embedding" in node and node["embedding"] is not None:
                node["embedding"] = (
                    node["embedding"].tolist()
                    if hasattr(node["embedding"], "tolist")
                    else node["embedding"]
                )
        with open(path, "w") as f:
            json.dump(data, f)
        print(f"[GraphStore] Saved {self.graph.number_of_nodes()} nodes, "
              f"{self.graph.number_of_edges()} edges → {path}")

    def load(self, path: str) -> bool:
        if not os.path.exists(path):
            return False
        with open(path) as f:
            data = json.load(f)
        self.graph = nx.node_link_graph(data, directed=True, multigraph=True)
        # restore embeddings as numpy arrays
        for node_id, attrs in self.graph.nodes(data=True):
            if attrs.get("embedding") is not None:
                attrs["embedding"] = np.array(attrs["embedding"], dtype=np.float32)
        print(f"[GraphStore] Loaded {self.graph.number_of_nodes()} nodes, "
              f"{self.graph.number_of_edges()} edges ← {path}")
        return True

    # ------------------------------------------------------------------
    # Mutation
    # ------------------------------------------------------------------

    def add_node(self, node_id: str, node_type: str, **attrs) -> None:
        self.graph.add_node(node_id, node_type=node_type, **attrs)

    def add_edge(self, src: str, dst: str, rel: str, **attrs) -> None:
        if src not in self.graph:
            raise KeyError(f"Source node '{src}' not in graph")
        if dst not in self.graph:
            raise KeyError(f"Dest node '{dst}' not in graph")
        self.graph.add_edge(src, dst, rel=rel, **attrs)

    def set_embedding(self, node_id: str, embedding: np.ndarray) -> None:
        if node_id in self.graph:
            self.graph.nodes[node_id]["embedding"] = embedding

    # ------------------------------------------------------------------
    # Query
    # ------------------------------------------------------------------

    def get_node(self, node_id: str) -> Optional[dict]:
        if node_id not in self.graph:
            return None
        return dict(self.graph.nodes[node_id])

    def has_node(self, node_id: str) -> bool:
        return node_id in self.graph

    def get_nodes_by_type(self, node_type: str) -> list[str]:
        return [n for n, d in self.graph.nodes(data=True) if d.get("node_type") == node_type]

    def get_neighbors(
        self,
        node_id: str,
        edge_type: Optional[str] = None,
        direction: str = "out",
    ) -> list[str]:
        """Return neighbor node IDs, optionally filtered by edge rel type."""
        if node_id not in self.graph:
            return []
        if direction == "out":
            edges = self.graph.out_edges(node_id, data=True, keys=True)
            neighbors = [(v, d) for _, v, _, d in edges]
        elif direction == "in":
            edges = self.graph.in_edges(node_id, data=True, keys=True)
            neighbors = [(u, d) for u, _, _, d in edges]
        else:
            out_edges = self.graph.out_edges(node_id, data=True, keys=True)
            in_edges = self.graph.in_edges(node_id, data=True, keys=True)
            neighbors = [(v, d) for _, v, _, d in out_edges] + [(u, d) for u, _, _, d in in_edges]

        if edge_type:
            neighbors = [(n, d) for n, d in neighbors if d.get("rel") == edge_type]
        return [n for n, _ in neighbors]

    def multi_hop(
        self,
        start_nodes: list[str],
        hops: list[dict],
    ) -> list[str]:
        """
        Traverse the graph following a sequence of hop specs.
        Each hop spec: {"edge": str, "direction": "out"|"in", "filter_attr": str (optional), "filter_value": str (optional)}
        Returns the set of reachable nodes after all hops.
        """
        current = set(start_nodes)
        for hop in hops:
            edge_type = hop.get("edge")
            direction = hop.get("direction", "out")
            filter_attr = hop.get("filter_attr")
            filter_value = hop.get("filter_value", "").lower()
            next_nodes = set()
            for node_id in current:
                for neighbor in self.get_neighbors(node_id, edge_type=edge_type, direction=direction):
                    if filter_attr and filter_value:
                        node_data = self.graph.nodes.get(neighbor, {})
                        val = str(node_data.get(filter_attr, "")).lower()
                        if filter_value not in val:
                            continue
                    next_nodes.add(neighbor)
            current = next_nodes
        return list(current)

    def filter_nodes_by_attr(
        self,
        node_ids: list[str],
        attr: str,
        operator: str,
        value: Any,
    ) -> list[str]:
        """Filter a list of node IDs by a node attribute."""
        result = []
        for nid in node_ids:
            node_data = self.graph.nodes.get(nid, {})
            node_val = node_data.get(attr)
            if node_val is None:
                continue
            if operator == ">=" and node_val >= value:
                result.append(nid)
            elif operator == "<=" and node_val <= value:
                result.append(nid)
            elif operator == "==" and node_val == value:
                result.append(nid)
            elif operator == "contains" and value.lower() in str(node_val).lower():
                result.append(nid)
        return result

    def subgraph_from_nodes(self, node_ids: list[str]) -> nx.MultiDiGraph:
        valid = [n for n in node_ids if n in self.graph]
        return self.graph.subgraph(valid).copy()

    def vector_search(
        self,
        query_embedding: np.ndarray,
        node_type: Optional[str] = None,
        top_k: int = 10,
    ) -> list[tuple[str, float]]:
        """Cosine similarity search over nodes with embeddings."""
        candidates = []
        for node_id, attrs in self.graph.nodes(data=True):
            if node_type and attrs.get("node_type") != node_type:
                continue
            emb = attrs.get("embedding")
            if emb is None:
                continue
            candidates.append((node_id, emb))

        if not candidates:
            return []

        ids = [c[0] for c in candidates]
        matrix = np.stack([c[1] for c in candidates])
        q = query_embedding.reshape(1, -1)
        scores = cosine_similarity(q, matrix)[0]
        ranked = sorted(zip(ids, scores.tolist()), key=lambda x: x[1], reverse=True)
        return ranked[:top_k]

    def stats(self) -> dict:
        type_counts: dict[str, int] = {}
        for _, d in self.graph.nodes(data=True):
            t = d.get("node_type", "unknown")
            type_counts[t] = type_counts.get(t, 0) + 1
        rel_counts: dict[str, int] = {}
        for _, _, d in self.graph.edges(data=True):
            r = d.get("rel", "unknown")
            rel_counts[r] = rel_counts.get(r, 0) + 1
        return {
            "nodes": self.graph.number_of_nodes(),
            "edges": self.graph.number_of_edges(),
            "node_types": type_counts,
            "edge_types": rel_counts,
        }
