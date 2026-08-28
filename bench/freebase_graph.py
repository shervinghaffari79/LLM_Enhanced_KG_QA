"""
Adapts a per-question Freebase subgraph (RoG triple list) into the project's
LocalGraphStore, and provides the KGQA retrieval primitives.

Reuses kg.graph_store.LocalGraphStore (the same NetworkX-backed store used by
the scholarly pipeline) so the benchmark exercises the real system, not a mock.
"""

import re
from typing import Optional

import numpy as np

from kg.graph_store import LocalGraphStore


def readable_relation(rel: str) -> str:
    """Freebase 'people.person.place_of_birth' -> 'person place of birth'."""
    parts = rel.split(".")
    tail = parts[-2:] if len(parts) >= 2 else parts
    return " ".join(seg.replace("_", " ") for seg in tail)


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s.strip().lower())


def build_graph(triples: list[list[str]]) -> LocalGraphStore:
    """Build a LocalGraphStore from a list of [head, relation, tail] triples."""
    g = LocalGraphStore()
    for h, r, t in triples:
        if h not in g.graph:
            g.add_node(h, node_type="Entity", name=h)
        if t not in g.graph:
            g.add_node(t, node_type="Entity", name=t)
        g.add_edge(h, t, rel=r)
    return g


def link_entities(graph: LocalGraphStore, topic_entities: list[str]) -> list[str]:
    """
    Map golden topic-entity strings to node ids in the subgraph.
    Exact match first, then normalized match. (Golden-topic regime: the topic
    entity is almost always present verbatim as a node.)
    """
    anchors: list[str] = []
    norm_index = {_norm(n): n for n in graph.graph.nodes}
    for e in topic_entities:
        if e in graph.graph:
            anchors.append(e)
        elif _norm(e) in norm_index:
            anchors.append(norm_index[_norm(e)])
    return anchors


def linearize(graph: LocalGraphStore, edges: list[tuple[str, str, str]]) -> list[str]:
    """Render (head, rel, tail) edge tuples as 'head | readable_rel | tail' strings."""
    return [f"{h} | {readable_relation(r)} | {t}" for h, r, t in edges]


def all_edges(graph: LocalGraphStore) -> list[tuple[str, str, str]]:
    """Every triple in the subgraph as (head, rel, tail)."""
    return [(u, d["rel"], v) for u, v, d in graph.graph.edges(data=True)]


def typed_retrieve(
    graph: LocalGraphStore,
    anchors: list[str],
    question: str,
    encoder,
    hops: int = 2,
    max_rel_per_node: int = 12,
    max_triples: int = 800,
) -> list[tuple[str, str, str]]:
    """
    Relation-guided entity-anchored traversal (the 'typed primitive' retrieval).

    BFS up to `hops` from the linked topic entities. At each frontier node, rank
    its incident relations by semantic similarity to the question and keep only
    the top `max_rel_per_node` — focusing the candidate set structurally before
    cross-encoder pruning. Returns (head, rel, tail) tuples.
    """
    if not anchors:
        return list(all_edges(graph))[:max_triples]

    # Encode unique readable relations once.
    rels = sorted({d["rel"] for _, _, d in graph.graph.edges(data=True)})
    if not rels:
        return []
    rel_emb = encoder.encode(
        [readable_relation(r) for r in rels], batch_size=128, show_progress_bar=False
    )
    q_emb = encoder.encode([question], show_progress_bar=False)[0]
    rel_score = {
        r: float(np.dot(rel_emb[i], q_emb) /
                 ((np.linalg.norm(rel_emb[i]) * np.linalg.norm(q_emb)) + 1e-9))
        for i, r in enumerate(rels)
    }

    collected: list[tuple[str, str, str]] = []
    seen_triples: set[tuple[str, str, str]] = set()
    frontier = set(anchors)
    visited = set(anchors)

    for _ in range(hops):
        next_frontier: set[str] = set()
        for node in frontier:
            incident: list[tuple[str, str, str, str]] = []  # (h, r, t, neighbor)
            for _, v, d in graph.graph.out_edges(node, data=True):
                incident.append((node, d["rel"], v, v))
            for u, _, d in graph.graph.in_edges(node, data=True):
                incident.append((u, d["rel"], node, u))
            # Keep the most question-relevant relations at this node.
            incident.sort(key=lambda x: rel_score.get(x[1], 0.0), reverse=True)
            for h, r, t, neigh in incident[:max_rel_per_node]:
                tri = (h, r, t)
                if tri not in seen_triples:
                    seen_triples.add(tri)
                    collected.append(tri)
                if neigh not in visited:
                    next_frontier.add(neigh)
        visited |= next_frontier
        frontier = next_frontier
        if len(collected) >= max_triples:
            break

    return collected[:max_triples]
