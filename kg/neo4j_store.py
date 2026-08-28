"""Neo4j-backed graph store — same public interface as LocalGraphStore, backed
by parameterized Cypher instead of an in-memory NetworkX graph.

Schema translation (the rest of the pipeline never sees Neo4j's native names):

  logical node_type -> Neo4j label      Work -> Article, Author -> Author,
                                         Venue -> Venue, Concept -> Concept*,
                                         Institution -> Institution*  (* new,
                                         added incrementally by the OpenAlex
                                         researcher agent)
  logical rel        -> Neo4j rel type  AUTHORED_BY -> AUTHOR, CITES -> CITED,
                                         PUBLISHED_IN -> VENUE, HAS_CONCEPT ->
                                         HAS_CONCEPT*, AFFILIATED_WITH ->
                                         AFFILIATED_WITH*

The sandbox's 132K pre-existing nodes already have native uniqueness
constraints (Article.index, Author.name, Venue.name) — no bulk write is
needed to key them. Node ids the rest of the app sees are opaque strings of
the form "Work::<index>" / "Author::<name>" / "Venue::<name>", synthesized
on read from those native keys.

Nodes ADDED by this app (OpenAlex ingestion, web write-back) arrive with their
own caller-chosen opaque id (e.g. an OpenAlex URI) that doesn't match that
convention; those are stored with an explicit `kg_id` property and matched by
it. `get_node`/`get_neighbors` transparently handle both.

All Cypher is fixed, parameterized templates — label/relationship-type names
only ever come from the small internal mapping dicts below, never from
user/LLM-controlled strings, so nothing here is dynamically constructed from
untrusted input.
"""

from __future__ import annotations

import os
import time
from typing import Any, Optional

import numpy as np
from neo4j import GraphDatabase

# The sandbox has shown outage windows that outlast short retry budgets (a
# 40s window killed a 12-minute run). Balance: exponential backoff to ~60s per
# call, then a CIRCUIT BREAKER — after one call exhausts its retries, further
# calls fail fast for a cooldown instead of re-paying full backoff at every
# call site (a flapping host once turned a turn into 10+ minutes of sleeping).
# Spokes degrade gracefully on the fast failure and the turn completes.
_MAX_RUN_RETRIES = int(os.getenv("NEO4J_MAX_RETRIES", "5"))
_CB_COOLDOWN_S = float(os.getenv("NEO4J_CB_COOLDOWN", "90"))

LABEL_TO_NEO4J = {
    "Work": "Article",
    "Author": "Author",
    "Venue": "Venue",
    "Concept": "Concept",
    "Institution": "Institution",
}
NEO4J_TO_LABEL = {v: k for k, v in LABEL_TO_NEO4J.items()}

REL_TO_NEO4J = {
    "AUTHORED_BY": "AUTHOR",
    "CITES": "CITED",
    "PUBLISHED_IN": "VENUE",
    "HAS_CONCEPT": "HAS_CONCEPT",
    "AFFILIATED_WITH": "AFFILIATED_WITH",
}
NEO4J_TO_REL = {v: k for k, v in REL_TO_NEO4J.items()}

# Native unique key property per Neo4j label (pre-existing sandbox schema).
KEY_PROP = {
    "Article": "index",
    "Author": "name",
    "Venue": "name",
}

# Labels the researcher agent grows incrementally; small enough to build a
# dedicated vector index lazily as soon as they have embedded nodes.
_LAZY_INDEX_LABELS = {"Concept", "Institution"}

ARTICLE_VECTOR_INDEX = "article_embedding"


class Neo4jGraphStore:
    def __init__(self):
        self._uri = os.getenv("NEO4J_URI")
        self._user = os.getenv("NEO4J_USER")
        self._password = os.getenv("NEO4J_PASSWORD")
        self.database = os.getenv("NEO4J_DATABASE", "neo4j")
        if not (self._uri and self._user and self._password):
            raise RuntimeError(
                "NEO4J_URI/NEO4J_USER/NEO4J_PASSWORD must be set to use GRAPH_BACKEND=neo4j"
            )
        self.driver = GraphDatabase.driver(self._uri, auth=(self._user, self._password))

        from kg.specter2_encoder import get_specter2_encoder

        self.encoder = get_specter2_encoder()
        self._ensured_indexes: set[str] = set()
        self._cb_open_until = 0.0  # circuit-breaker: fail fast until this time
        self.refresh_schema()

    def close(self) -> None:
        self.driver.close()

    def load(self, path: str) -> bool:
        """No-op: Neo4j is already the persistent store (path unused)."""
        return True

    def save(self, path: str) -> None:
        """No-op: writes already land in Neo4j via add_node/add_edge/set_embedding."""
        return None

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _session(self):
        return self.driver.session(database=self.database)

    def _run(self, query: str, **params) -> list:
        """This sandbox host occasionally drops the bolt connection (both on
        initial connect and mid-transfer); retry transient network errors by
        rebuilding the driver rather than letting one flaky connection fail
        every call site that talks to Neo4j. If a call exhausts its retries,
        open the circuit: subsequent calls fail immediately for the cooldown
        window so callers degrade fast instead of sleeping through backoff at
        every call site during an extended outage."""
        from neo4j.exceptions import ServiceUnavailable, SessionExpired

        now = time.time()
        if now < self._cb_open_until:
            raise ServiceUnavailable(
                f"Neo4j circuit open after recent outage; failing fast for "
                f"{self._cb_open_until - now:.0f}s more"
            )

        last_err = None
        for attempt in range(1, _MAX_RUN_RETRIES + 1):
            try:
                with self._session() as s:
                    rows = list(s.run(query, **params))
                    self._cb_open_until = 0.0
                    return rows
            except (ServiceUnavailable, SessionExpired, OSError) as e:
                last_err = e
                wait = min(30, 2 ** attempt)
                print(f"[Neo4jGraphStore] transient connection error (attempt "
                      f"{attempt}/{_MAX_RUN_RETRIES}): {e}; reconnecting in {wait}s...")
                time.sleep(wait)
                try:
                    self.driver.close()
                except Exception:
                    pass
                self.driver = GraphDatabase.driver(self._uri, auth=(self._user, self._password))
        self._cb_open_until = time.time() + _CB_COOLDOWN_S
        print(f"[Neo4jGraphStore] retries exhausted — circuit OPEN for {_CB_COOLDOWN_S:.0f}s "
              f"(calls fail fast; spokes degrade gracefully)")
        raise last_err

    @staticmethod
    def _parse_native(node_id: str) -> Optional[tuple[str, str]]:
        """Parse the synthesized 'Label::key' id back into (neo4j_label, key)."""
        if "::" not in node_id:
            return None
        label, key = node_id.split("::", 1)
        neo4j_label = LABEL_TO_NEO4J.get(label)
        if neo4j_label is None or neo4j_label not in KEY_PROP:
            return None
        return neo4j_label, key

    def _match_fragment(self, var: str, node_id: str, param: str) -> tuple[Optional[str], Any]:
        """Return (cypher pattern for `var`, bound value) or (None, None) if
        the id can't be resolved to a known label/scheme."""
        parsed = self._parse_native(node_id)
        if parsed:
            neo4j_label, key = parsed
            key_prop = KEY_PROP[neo4j_label]
            return f"{var}:{neo4j_label} {{{key_prop}: ${param}}}", key
        return f"{var} {{kg_id: ${param}}}", node_id

    @staticmethod
    def _node_id_of(neo4j_labels: list[str], props: dict) -> Optional[str]:
        if "kg_id" in props:
            return props["kg_id"]
        for lbl in neo4j_labels:
            if lbl in KEY_PROP and KEY_PROP[lbl] in props:
                logical = NEO4J_TO_LABEL.get(lbl, lbl)
                return f"{logical}::{props[KEY_PROP[lbl]]}"
        return None

    @staticmethod
    def _translate_attrs(neo4j_labels: list[str], props: dict) -> dict:
        """Translate native Neo4j property names to the logical vocabulary the
        rest of the pipeline expects, coalescing native and app-written spellings."""
        label = neo4j_labels[0] if neo4j_labels else None
        node_type = NEO4J_TO_LABEL.get(label, label)
        out: dict[str, Any] = {"node_type": node_type}

        out["title"] = props.get("title")
        out["abstract"] = props.get("abstract")
        out["publication_year"] = props.get("publication_year", props.get("year"))
        out["cited_by_count"] = props.get("cited_by_count", props.get("n_citation", 0))
        out["display_name"] = props.get("display_name", props.get("name"))
        out["doi"] = props.get("doi")
        out["level"] = props.get("level")

        emb = props.get("embedding")
        out["embedding"] = np.array(emb, dtype=np.float32) if emb is not None else None
        return out

    def _ensure_lazy_vector_index(self, neo4j_label: str) -> None:
        if neo4j_label not in _LAZY_INDEX_LABELS or neo4j_label in self._ensured_indexes:
            return
        dim = int(os.getenv("NEO4J_EMBEDDING_DIM", "768"))
        index_name = f"{neo4j_label.lower()}_embedding"
        self._run(
            f"""
            CREATE VECTOR INDEX {index_name} IF NOT EXISTS
            FOR (n:{neo4j_label}) ON (n.embedding)
            OPTIONS {{indexConfig: {{`vector.dimensions`: $dim, `vector.similarity_function`: 'cosine'}}}}
            """,
            dim=dim,
        )
        self._ensured_indexes.add(neo4j_label)

    # ------------------------------------------------------------------
    # Query
    # ------------------------------------------------------------------

    def get_node(self, node_id: str) -> Optional[dict]:
        frag, key = self._match_fragment("n", node_id, "key")
        if frag is None:
            return None
        rows = self._run(f"MATCH ({frag}) RETURN labels(n) AS lbls, n AS n", key=key)
        if not rows:
            return None
        rec = rows[0]
        return self._translate_attrs(rec["lbls"], dict(rec["n"]))

    def has_node(self, node_id: str) -> bool:
        return self.get_node(node_id) is not None

    def get_nodes_by_type(self, node_type: str, limit: int = 5000) -> list[str]:
        neo4j_label = LABEL_TO_NEO4J.get(node_type)
        if neo4j_label is None or neo4j_label not in self._existing_labels:
            return []
        key_prop = KEY_PROP.get(neo4j_label)
        if key_prop:
            rows = self._run(
                f"MATCH (n:{neo4j_label}) RETURN n.{key_prop} AS key, n.kg_id AS kg_id LIMIT $limit",
                limit=limit,
            )
        else:
            rows = self._run(
                f"MATCH (n:{neo4j_label}) RETURN n.kg_id AS key, n.kg_id AS kg_id LIMIT $limit",
                limit=limit,
            )
        out = []
        for r in rows:
            if r["kg_id"]:
                out.append(r["kg_id"])
            elif r["key"] is not None:
                out.append(f"{node_type}::{r['key']}")
        return out

    def get_neighbors(
        self,
        node_id: str,
        edge_type: Optional[str] = None,
        direction: str = "out",
    ) -> list[str]:
        frag, key = self._match_fragment("n", node_id, "key")
        if frag is None:
            return []

        rel_frag = ""
        if edge_type:
            neo4j_rel = REL_TO_NEO4J.get(edge_type)
            if neo4j_rel is None:
                return []
            rel_frag = f":{neo4j_rel}"

        if direction == "out":
            pattern = f"({frag})-[r{rel_frag}]->(m)"
        elif direction == "in":
            pattern = f"({frag})<-[r{rel_frag}]-(m)"
        else:
            pattern = f"({frag})-[r{rel_frag}]-(m)"

        rows = self._run(f"MATCH {pattern} RETURN DISTINCT labels(m) AS lbls, m AS m", key=key)
        neighbors = []
        for row in rows:
            nid = self._node_id_of(row["lbls"], dict(row["m"]))
            if nid:
                neighbors.append(nid)
        return neighbors

    def get_neighbors_batch(
        self,
        node_ids: list[str],
        edge_type: Optional[str] = None,
        direction: str = "out",
    ) -> dict[str, list[str]]:
        """Same semantics as get_neighbors, but one Cypher round trip per
        label group instead of one per node — this is what makes multi_hop
        and subgraph assembly viable against a remote instance: a query
        touching hundreds of nodes would otherwise be hundreds of sequential
        network calls."""
        result: dict[str, list[str]] = {nid: [] for nid in node_ids}
        rel_frag = ""
        if edge_type:
            neo4j_rel = REL_TO_NEO4J.get(edge_type)
            if neo4j_rel is None:
                return result
            rel_frag = f":{neo4j_rel}"

        if direction == "out":
            arrow = f"-[r{rel_frag}]->(m)"
        elif direction == "in":
            arrow = f"<-[r{rel_frag}]-(m)"
        else:
            arrow = f"-[r{rel_frag}]-(m)"

        by_label = self._group_by_label(node_ids)
        for label, keyed in by_label.items():
            key_prop = KEY_PROP[label]
            rows = self._run(
                f"""
                UNWIND $keys AS k
                MATCH (n:{label} {{{key_prop}: k}}){arrow}
                RETURN k AS src_key, labels(m) AS lbls, m AS m
                """,
                keys=list(keyed.keys()),
            )
            for row in rows:
                src_id = keyed[row["src_key"]]
                nid = self._node_id_of(row["lbls"], dict(row["m"]))
                if nid:
                    result[src_id].append(nid)

        kg_ids = [nid for nid in node_ids if self._parse_native(nid) is None]
        if kg_ids:
            rows = self._run(
                f"""
                UNWIND $ids AS sid
                MATCH (n {{kg_id: sid}}){arrow}
                RETURN sid AS src_key, labels(m) AS lbls, m AS m
                """,
                ids=kg_ids,
            )
            for row in rows:
                nid = self._node_id_of(row["lbls"], dict(row["m"]))
                if nid:
                    result[row["src_key"]].append(nid)
        return result

    def get_nodes_batch(self, node_ids: list[str]) -> dict[str, dict]:
        """Batched get_node — one round trip per label group instead of one
        per node (used by multi_hop's filter hops and filter_nodes_by_attr)."""
        result: dict[str, dict] = {}
        by_label = self._group_by_label(node_ids)
        for label, keyed in by_label.items():
            key_prop = KEY_PROP[label]
            rows = self._run(
                f"MATCH (n:{label}) WHERE n.{key_prop} IN $keys RETURN n.{key_prop} AS key, n AS n",
                keys=list(keyed.keys()),
            )
            for row in rows:
                src_id = keyed[row["key"]]
                result[src_id] = self._translate_attrs([label], dict(row["n"]))

        kg_ids = [nid for nid in node_ids if self._parse_native(nid) is None]
        if kg_ids:
            rows = self._run(
                "MATCH (n) WHERE n.kg_id IN $ids RETURN n.kg_id AS key, labels(n) AS lbls, n AS n",
                ids=kg_ids,
            )
            for row in rows:
                result[row["key"]] = self._translate_attrs(row["lbls"], dict(row["n"]))
        return result

    def multi_hop(self, start_nodes: list[str], hops: list[dict]) -> list[str]:
        """Same semantics as LocalGraphStore.multi_hop, but batched: one
        get_neighbors_batch call per hop (grouped by label) instead of one
        get_neighbors call per node — see get_neighbors_batch for why."""
        current = set(start_nodes)
        for hop in hops:
            edge_type = hop.get("edge")
            direction = hop.get("direction", "out")
            filter_attr = hop.get("filter_attr")
            filter_value = hop.get("filter_value", "").lower()

            neighbor_map = self.get_neighbors_batch(list(current), edge_type=edge_type, direction=direction)
            all_neighbors = {nb for nbs in neighbor_map.values() for nb in nbs}

            if filter_attr and filter_value:
                node_data_map = self.get_nodes_batch(list(all_neighbors))
                next_nodes = {
                    nb for nb in all_neighbors
                    if filter_value in str(node_data_map.get(nb, {}).get(filter_attr, "")).lower()
                }
            else:
                next_nodes = all_neighbors
            current = next_nodes
        return list(current)

    def filter_nodes_by_attr(
        self,
        node_ids: list[str],
        attr: str,
        operator: str,
        value: Any,
    ) -> list[str]:
        """Batched: one get_nodes_batch round trip instead of one get_node
        call per candidate (temporal_filter routinely runs over dozens of
        candidates)."""
        node_data_map = self.get_nodes_batch(node_ids)
        result = []
        for nid in node_ids:
            node_data = node_data_map.get(nid)
            if not node_data:
                continue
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

    def subgraph_from_nodes(self, node_ids: list[str]):
        """Build a small in-memory NetworkX MultiDiGraph induced on node_ids,
        so linearize_subgraph (pipeline/subgraph_assembler.py) works unchanged."""
        import networkx as nx

        g = nx.MultiDiGraph()
        # Batched node fetch: one round trip per label group instead of one
        # get_node call per node. This runs over the POST-expansion node set
        # (often ~1000 nodes), so a per-node loop here was the dominant cost
        # of every query against the remote instance.
        node_data_map = self.get_nodes_batch(node_ids)
        valid_ids = []
        for nid in node_ids:
            data = node_data_map.get(nid)
            if data:
                g.add_node(nid, **data)
                valid_ids.append(nid)

        by_label: dict[str, dict[str, str]] = {}  # neo4j_label -> {native_key: node_id}
        kg_ids = []
        for nid in valid_ids:
            parsed = self._parse_native(nid)
            if parsed:
                neo4j_label, key = parsed
                by_label.setdefault(neo4j_label, {})[key] = nid
            else:
                kg_ids.append(nid)

        for logical_rel, neo4j_rel in REL_TO_NEO4J.items():
            if neo4j_rel not in self._existing_rel_types:
                continue
            for src_label, keyed in by_label.items():
                src_keys = list(keyed.keys())
                if not src_keys:
                    continue
                dst_labels = set(by_label.keys())
                for dst_label in dst_labels:
                    dst_key_prop = KEY_PROP.get(dst_label)
                    if not dst_key_prop:
                        continue
                    rows = self._run(
                        f"""
                        UNWIND $src_keys AS sk
                        MATCH (a:{src_label} {{{KEY_PROP[src_label]}: sk}})-[r:{neo4j_rel}]->(b:{dst_label})
                        WHERE b.{dst_key_prop} IN $dst_keys
                        RETURN sk AS src_key, b.{dst_key_prop} AS dst_key
                        """,
                        src_keys=src_keys,
                        dst_keys=list(by_label[dst_label].keys()),
                    )
                    for row in rows:
                        src_id = by_label[src_label][row["src_key"]]
                        dst_id = by_label[dst_label][row["dst_key"]]
                        g.add_edge(src_id, dst_id, rel=logical_rel)

            # kg_id-addressed (newly ingested) nodes: match purely by kg_id.
            if kg_ids:
                rows = self._run(
                    f"""
                    UNWIND $ids AS sid
                    MATCH (a {{kg_id: sid}})-[r:{neo4j_rel}]->(b)
                    WHERE b.kg_id IN $ids
                    RETURN sid AS src_id, b.kg_id AS dst_id
                    """,
                    ids=kg_ids,
                )
                for row in rows:
                    g.add_edge(row["src_id"], row["dst_id"], rel=logical_rel)

        return g

    def vector_search(
        self,
        query_embedding: np.ndarray,
        node_type: Optional[str] = None,
        top_k: int = 10,
    ) -> list[tuple[str, float]]:
        results: list[tuple[str, float]] = []
        vec = query_embedding.tolist()

        search_types = [node_type] if node_type else list(LABEL_TO_NEO4J.keys())
        for ntype in search_types:
            neo4j_label = LABEL_TO_NEO4J.get(ntype)
            if neo4j_label is None or neo4j_label not in self._existing_labels:
                continue

            if neo4j_label == "Article":
                try:
                    rows = self._run(
                        f"""
                        CALL db.index.vector.queryNodes('{ARTICLE_VECTOR_INDEX}', $top_k, $vec)
                        YIELD node, score
                        RETURN node.index AS key, node.kg_id AS kg_id, score
                        """,
                        top_k=top_k,
                        vec=vec,
                    )
                    # Pre-existing sandbox Articles are keyed by `index`;
                    # OpenAlex-enriched ones only have `kg_id`.
                    results.extend(
                        (r["kg_id"] if r["key"] is None else f"Work::{r['key']}", r["score"])
                        for r in rows
                        if r["key"] is not None or r["kg_id"]
                    )
                    continue
                except Exception as e:
                    print(f"[Neo4jGraphStore] Article vector index unavailable "
                          f"({e}); run scripts/neo4j_backfill_embeddings.py first.")
                    continue

            # Small/incremental labels: brute-force cosine over embedded nodes.
            key_prop = KEY_PROP.get(neo4j_label)
            key_expr = f"n.{key_prop}" if key_prop else "n.kg_id"
            rows = self._run(
                f"""
                MATCH (n:{neo4j_label}) WHERE n.embedding IS NOT NULL
                RETURN {key_expr} AS key, n.kg_id AS kg_id, n.embedding AS emb
                """
            )
            if not rows:
                continue
            embs = np.stack([np.array(r["emb"], dtype=np.float32) for r in rows])
            q = np.array(vec, dtype=np.float32).reshape(1, -1)
            from sklearn.metrics.pairwise import cosine_similarity

            scores = cosine_similarity(q, embs)[0]
            for r, score in zip(rows, scores.tolist()):
                nid = r["kg_id"] or f"{ntype}::{r['key']}"
                results.append((nid, score))

        results.sort(key=lambda x: x[1], reverse=True)
        return results[:top_k]

    # ------------------------------------------------------------------
    # Schema introspection (keeps tool-calling agents in sync as the graph
    # gains new labels/rel types/properties from the researcher agent)
    # ------------------------------------------------------------------

    def refresh_schema(self) -> None:
        self._existing_labels = {r["label"] for r in self._run("CALL db.labels()")}
        self._existing_rel_types = {r["relationshipType"] for r in self._run("CALL db.relationshipTypes()")}

    def describe_schema(self) -> str:
        """Human-readable, always-current schema summary for LLM tool-calling
        prompts: only lists labels/rel types/properties that actually exist
        right now, so it stays accurate as the researcher agent adds to the
        graph (new Concept/Institution nodes, HAS_CONCEPT/AFFILIATED_WITH
        edges, etc.) without any code change here."""
        self.refresh_schema()
        lines = ["Node labels (logical name -> count):"]
        for logical, neo4j_label in LABEL_TO_NEO4J.items():
            if neo4j_label not in self._existing_labels:
                continue
            c = self._run(f"MATCH (n:{neo4j_label}) RETURN count(n) AS c")[0]["c"]
            props = self._run(
                "CALL db.schema.nodeTypeProperties() YIELD nodeLabels, propertyName "
                "WHERE $lbl IN nodeLabels RETURN DISTINCT propertyName",
                lbl=neo4j_label,
            )
            prop_names = sorted(p["propertyName"] for p in props if p["propertyName"])
            lines.append(f"  {logical} ({c} nodes): properties = {prop_names}")
        lines.append("Relationship types (logical name -> count):")
        for logical, neo4j_rel in REL_TO_NEO4J.items():
            if neo4j_rel not in self._existing_rel_types:
                continue
            c = self._run(f"MATCH ()-[r:{neo4j_rel}]->() RETURN count(r) AS c")[0]["c"]
            lines.append(f"  {logical} ({c} edges)")
        return "\n".join(lines)

    # ------------------------------------------------------------------
    # Abstract-aware keyword search (complements vector_search: exact-term
    # recall, and full coverage while the embedding backfill is incomplete)
    # ------------------------------------------------------------------

    def _ensure_fulltext_index(self) -> None:
        if "Article" not in self._existing_labels:
            return
        self._run(
            """
            CREATE FULLTEXT INDEX article_fulltext IF NOT EXISTS
            FOR (a:Article) ON EACH [a.title, a.abstract]
            """
        )

    def keyword_search(self, query: str, top_k: int = 10) -> list[tuple[str, float]]:
        """Lucene full-text search over Article title+abstract. Literal-term
        recall for names/acronyms embeddings can miss, and a working fallback
        for entity_lookup while the vector index backfill is still running."""
        import re

        self._ensure_fulltext_index()
        # Lucene's query syntax treats (), :, "", ~, ^, etc. as operators —
        # free-text descriptions (LLM-generated or user-typed) routinely
        # contain them and would otherwise throw a parse error. Strip to
        # plain terms (implicit OR under Lucene's default analyzer), mirroring
        # the same sanitization kg/data_loader.py applies to OpenAlex search.
        safe_terms = re.sub(r"[^A-Za-z0-9 ]", " ", query).split()
        if not safe_terms:
            return []
        safe_query = " ".join(safe_terms)
        try:
            rows = self._run(
                """
                CALL db.index.fulltext.queryNodes('article_fulltext', $q, {limit: $top_k})
                YIELD node, score
                RETURN node.index AS key, score
                """,
                q=safe_query,
                top_k=top_k,
            )
        except Exception as e:
            print(f"[Neo4jGraphStore] keyword_search unavailable: {e}")
            return []
        return [(f"Work::{r['key']}", r["score"]) for r in rows]

    # ------------------------------------------------------------------
    # Complex multi-hop patterns (single deterministic Cypher query each,
    # not a chain of get_neighbors calls — genuine graph-native aggregation)
    # ------------------------------------------------------------------

    def shared_neighbors(
        self,
        node_ids_a: list[str],
        node_ids_b: list[str],
        edge_type: str,
        direction: str = "out",
    ) -> list[str]:
        """Nodes reachable via `edge_type` from BOTH group A and group B —
        e.g. authors common to two paper sets, or works citing both of two
        prior-art papers. One aggregate query instead of two traversals plus
        a Python-side intersection."""
        neo4j_rel = REL_TO_NEO4J.get(edge_type)
        if neo4j_rel is None:
            return []
        a_by_label = self._group_by_label(node_ids_a)
        b_by_label = self._group_by_label(node_ids_b)
        rel_pattern = f"-[:{neo4j_rel}]->" if direction != "in" else f"<-[:{neo4j_rel}]-"

        found: dict[str, str] = {}  # native key/kg_id -> node_id string
        for a_label, a_keyed in a_by_label.items():
            for b_label, b_keyed in b_by_label.items():
                rows = self._run(
                    f"""
                    UNWIND $a_keys AS ak
                    MATCH (a:{a_label} {{{KEY_PROP[a_label]}: ak}}){rel_pattern}(m)
                    WITH m, ak
                    UNWIND $b_keys AS bk
                    MATCH (b:{b_label} {{{KEY_PROP[b_label]}: bk}}){rel_pattern}(m)
                    RETURN DISTINCT labels(m) AS lbls, m AS m
                    """,
                    a_keys=list(a_keyed.keys()),
                    b_keys=list(b_keyed.keys()),
                )
                for row in rows:
                    nid = self._node_id_of(row["lbls"], dict(row["m"]))
                    if nid:
                        found[nid] = nid
        return list(found.values())

    def bounded_path(self, src_id: str, dst_id: str, max_hops: int = 4) -> Optional[list[str]]:
        """Shortest undirected path between two nodes, capped at max_hops —
        e.g. citation distance or collaboration distance. Hop cap keeps this
        a bounded, deterministic query regardless of graph size."""
        src_frag, src_key = self._match_fragment("a", src_id, "src_key")
        dst_frag, dst_key = self._match_fragment("b", dst_id, "dst_key")
        if src_frag is None or dst_frag is None:
            return None
        max_hops = min(max_hops, 6)
        rows = self._run(
            f"""
            MATCH ({src_frag}), ({dst_frag})
            MATCH p = shortestPath((a)-[*..{max_hops}]-(b))
            RETURN [n IN nodes(p) | labels(n)] AS lbls, [n IN nodes(p) | properties(n)] AS props
            """,
            src_key=src_key,
            dst_key=dst_key,
        )
        if not rows:
            return None
        lbls_seq, props_seq = rows[0]["lbls"], rows[0]["props"]
        return [self._node_id_of(lbls, props) for lbls, props in zip(lbls_seq, props_seq)]

    def _group_by_label(self, node_ids: list[str]) -> dict[str, dict[str, str]]:
        """{neo4j_label: {native_key: node_id}} for ids addressable via a
        native label+key (kg_id-addressed ids are skipped — shared_neighbors
        only supports the pre-existing, natively-keyed schema for now)."""
        by_label: dict[str, dict[str, str]] = {}
        for nid in node_ids:
            parsed = self._parse_native(nid)
            if parsed:
                label, key = parsed
                by_label.setdefault(label, {})[key] = nid
        return by_label

    # ------------------------------------------------------------------
    # Mutation (OpenAlex ingestion + KG write-back)
    # ------------------------------------------------------------------

    def add_node(self, node_id: str, node_type: str, **attrs) -> None:
        neo4j_label = LABEL_TO_NEO4J.get(node_type, node_type)
        attrs = {k: v for k, v in attrs.items() if v is not None and k != "embedding"}
        self._run(
            f"MERGE (n:{neo4j_label} {{kg_id: $id}}) SET n += $attrs",
            id=node_id,
            attrs=attrs,
        )
        self._existing_labels.add(neo4j_label)

    def add_edge(self, src: str, dst: str, rel: str, **attrs) -> None:
        neo4j_rel = REL_TO_NEO4J.get(rel, rel)
        src_frag, src_key = self._match_fragment("a", src, "src_key")
        dst_frag, dst_key = self._match_fragment("b", dst, "dst_key")
        if src_frag is None or dst_frag is None:
            raise KeyError(f"Unknown node id in add_edge: {src!r} / {dst!r}")
        attrs = {k: v for k, v in attrs.items() if v is not None}
        self._run(
            f"""
            MATCH ({src_frag}), ({dst_frag})
            MERGE (a)-[r:{neo4j_rel}]->(b)
            SET r += $attrs
            """,
            src_key=src_key,
            dst_key=dst_key,
            attrs=attrs,
        )
        self._existing_rel_types.add(neo4j_rel)

    def set_embeddings_batch(self, pairs: list[tuple[str, np.ndarray]]) -> None:
        """Batched set_embedding — one round trip per id scheme instead of two
        per node (the OpenAlex loader writes ~50 work embeddings per topic)."""
        native_rows: dict[str, list[dict]] = {}
        kg_rows: list[dict] = []
        for node_id, emb in pairs:
            emb_list = emb.tolist() if hasattr(emb, "tolist") else list(emb)
            parsed = self._parse_native(node_id)
            if parsed:
                label, key = parsed
                native_rows.setdefault(label, []).append({"key": key, "emb": emb_list})
            else:
                kg_rows.append({"key": node_id, "emb": emb_list})
        for label, rows in native_rows.items():
            self._run(
                f"""
                UNWIND $rows AS row
                MATCH (n:{label} {{{KEY_PROP[label]}: row.key}})
                SET n.embedding = row.emb
                """,
                rows=rows,
            )
        if kg_rows:
            self._run(
                """
                UNWIND $rows AS row
                MATCH (n {kg_id: row.key})
                SET n.embedding = row.emb
                """,
                rows=kg_rows,
            )
            # A batch may include lazily-indexed labels (Concept/Institution).
            lbl_rows = self._run(
                "MATCH (n) WHERE n.kg_id IN $ids RETURN DISTINCT labels(n) AS lbls",
                ids=[r["key"] for r in kg_rows],
            )
            for row in lbl_rows:
                for lbl in row["lbls"]:
                    self._ensure_lazy_vector_index(lbl)

    def set_embedding(self, node_id: str, embedding: np.ndarray) -> None:
        frag, key = self._match_fragment("n", node_id, "key")
        if frag is None:
            return
        emb_list = embedding.tolist() if hasattr(embedding, "tolist") else list(embedding)
        self._run(f"MATCH ({frag}) SET n.embedding = $emb", key=key, emb=emb_list)

        parsed = self._parse_native(node_id)
        neo4j_label = parsed[0] if parsed else None
        if neo4j_label is None:
            # kg_id-addressed node: look up its label to consider a lazy index.
            rows = self._run("MATCH (n {kg_id: $id}) RETURN labels(n) AS lbls", id=node_id)
            if rows and rows[0]["lbls"]:
                neo4j_label = rows[0]["lbls"][0]
        if neo4j_label:
            self._ensure_lazy_vector_index(neo4j_label)

    # ------------------------------------------------------------------
    # Stats
    # ------------------------------------------------------------------

    def stats(self) -> dict:
        node_types = {}
        for logical, neo4j_label in LABEL_TO_NEO4J.items():
            if neo4j_label not in self._existing_labels:
                continue
            rows = self._run(f"MATCH (n:{neo4j_label}) RETURN count(n) AS c")
            c = rows[0]["c"] if rows else 0
            if c:
                node_types[logical] = c
        edge_types = {}
        for logical, neo4j_rel in REL_TO_NEO4J.items():
            if neo4j_rel not in self._existing_rel_types:
                continue
            rows = self._run(f"MATCH ()-[r:{neo4j_rel}]->() RETURN count(r) AS c")
            c = rows[0]["c"] if rows else 0
            if c:
                edge_types[logical] = c
        return {
            "nodes": sum(node_types.values()),
            "edges": sum(edge_types.values()),
            "node_types": node_types,
            "edge_types": edge_types,
        }
