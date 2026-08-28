"""
Loads scholarly data from the OpenAlex REST API into LocalGraphStore.
Fetches Works, Authors, and Concepts for given topic queries.
Embeds Work abstracts with sentence-transformers for vector search.
"""

import re
import time
from typing import Optional

import numpy as np
import requests
from sentence_transformers import SentenceTransformer

from .graph_store import LocalGraphStore


def _set_embeddings(graph, ids, embeddings) -> None:
    """Write embeddings via the store's batch API when it has one (one round
    trip on Neo4j instead of two per node); per-node otherwise."""
    setter = getattr(graph, "set_embeddings_batch", None)
    if setter:
        setter(list(zip(ids, embeddings)))
    else:
        for nid, emb in zip(ids, embeddings):
            graph.set_embedding(nid, emb)

OPENALEX_BASE = "https://api.openalex.org"
# Real mailto -> OpenAlex "polite pool" (higher, more lenient rate limits).
CONTACT = "shervinghaffari79@gmail.com"
HEADERS = {"User-Agent": f"HDQA-Research/1.0 (mailto:{CONTACT})"}


class OpenAlexLoader:
    def __init__(self, graph: LocalGraphStore, embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"):
        self.graph = graph
        # If the graph store owns its own encoder (e.g. Neo4jGraphStore's
        # SPECTER2 encoder, matching its vector index), reuse it so ingested
        # embeddings stay comparable to what's already indexed.
        store_encoder = getattr(graph, "encoder", None)
        if store_encoder is not None:
            self.encoder = store_encoder
        else:
            print(f"[Loader] Loading embedding model: {embedding_model}")
            self.encoder = SentenceTransformer(embedding_model)

    def _seen(self, node_id: str) -> bool:
        """Membership check that works on both stores. On LocalGraphStore it
        avoids re-adding nodes; on Neo4jGraphStore (no in-memory .graph) it
        returns False and lets add_node's MERGE handle idempotency — cheaper
        than a network round trip per candidate node."""
        g = getattr(self.graph, "graph", None)
        return node_id in g if g is not None else False

    def _get(self, url: str, params: dict, retries: int = 5) -> Optional[dict]:
        # Gentle pacing so we stay within the polite-pool rate limit.
        time.sleep(0.4)
        for attempt in range(1, retries + 1):
            try:
                r = requests.get(url, params=params, headers=HEADERS, timeout=60)
                if r.status_code == 429:  # rate limited
                    retry_after = int(r.headers.get("Retry-After", 0) or 0)
                    # A huge Retry-After means the daily budget is exhausted
                    # (resets at midnight UTC) — don't sleep for hours; abort.
                    if retry_after > 120:
                        print(f"[Loader] OpenAlex daily budget exhausted "
                              f"(Retry-After={retry_after}s). Aborting fetch — "
                              f"budget resets at midnight UTC.")
                        return None
                    wait = retry_after or min(30, 5 * attempt)
                    print(f"[Loader] 429 rate-limited; sleeping {wait}s "
                          f"(attempt {attempt}/{retries})")
                    time.sleep(wait)
                    continue
                r.raise_for_status()
                return r.json()
            except Exception as e:
                print(f"[Loader] Request failed (attempt {attempt}/{retries}): {e}")
                if attempt < retries:
                    time.sleep(2 * attempt)
        return None

    def load_topic(self, topic: str, n_works: int = 50) -> int:
        """
        Fetch up to n_works papers matching the topic concept,
        then add all Works, Authors, and Concepts to the graph.
        Returns number of works loaded.
        """
        print(f"[Loader] Fetching works for topic: '{topic}' (n={n_works})")

        # Paginate in chunks of 25 (OpenAlex per_page max is 200, but we keep it small)
        per_page = min(n_works, 50)
        params = {
            # Use the dedicated full-text `search` param, with punctuation
            # stripped: OpenAlex rejects '?', parentheses, commas, colons in the
            # search value (HTTP 400). Keep only alphanumerics + spaces.
            "search": re.sub(r"\s+", " ", re.sub(r"[^A-Za-z0-9 ]", " ", topic)).strip(),
            "per_page": per_page,
            "select": "id,title,abstract_inverted_index,authorships,concepts,cited_by_count,publication_year,doi",
            "mailto": CONTACT,
        }
        data = self._get(f"{OPENALEX_BASE}/works", params)
        if not data:
            return 0

        works = data.get("results", [])
        loaded = 0

        texts_to_embed: list[tuple[str, str]] = []  # (work_id, text)

        for work in works:
            work_id = work.get("id", "")
            if not work_id:
                continue
            # Reconstruct abstract from inverted index
            abstract = self._reconstruct_abstract(work.get("abstract_inverted_index") or {})
            title = work.get("title") or ""

            # Add Work node
            self.graph.add_node(
                work_id,
                node_type="Work",
                title=title,
                abstract=abstract,
                cited_by_count=work.get("cited_by_count", 0),
                publication_year=work.get("publication_year"),
                doi=work.get("doi"),
                embedding=None,
            )
            texts_to_embed.append((work_id, f"{title}. {abstract}"))

            # Add Author nodes + AUTHORED_BY edges
            for authorship in work.get("authorships", []):
                author = authorship.get("author", {})
                author_id = author.get("id", "")
                if not author_id:
                    continue
                if not self._seen(author_id):
                    self.graph.add_node(
                        author_id,
                        node_type="Author",
                        display_name=author.get("display_name", ""),
                        embedding=None,
                    )
                # Institution
                for inst_info in authorship.get("institutions", []):
                    inst_id = inst_info.get("id", "")
                    if inst_id and not self._seen(inst_id):
                        self.graph.add_node(
                            inst_id,
                            node_type="Institution",
                            display_name=inst_info.get("display_name", ""),
                        )
                    if inst_id:
                        try:
                            self.graph.add_edge(author_id, inst_id, rel="AFFILIATED_WITH")
                        except KeyError:
                            pass
                try:
                    self.graph.add_edge(work_id, author_id, rel="AUTHORED_BY")
                except KeyError:
                    pass

            # Add Concept nodes + HAS_CONCEPT edges
            for concept in work.get("concepts", []):
                concept_id = concept.get("id", "")
                if not concept_id:
                    continue
                if not self._seen(concept_id):
                    self.graph.add_node(
                        concept_id,
                        node_type="Concept",
                        display_name=concept.get("display_name", ""),
                        level=concept.get("level", 0),
                    )
                try:
                    self.graph.add_edge(
                        work_id, concept_id, rel="HAS_CONCEPT",
                        score=concept.get("score", 0.0),
                    )
                except KeyError:
                    pass

            loaded += 1
            time.sleep(0.05)  # respect rate limits

        # Batch embed all work texts
        if texts_to_embed:
            print(f"[Loader] Embedding {len(texts_to_embed)} works...")
            ids, texts = zip(*texts_to_embed)
            embeddings = self.encoder.encode(list(texts), batch_size=32, show_progress_bar=False)
            _set_embeddings(self.graph, ids, embeddings)

        print(f"[Loader] Loaded {loaded} works for topic '{topic}'")
        return loaded

    def load_multiple_topics(self, topics: list[str], n_works_each: int = 50) -> dict[str, int]:
        """Returns {topic: n_works_loaded}. A 0 means the fetch failed."""
        results = {}
        for topic in topics:
            results[topic] = self.load_topic(topic, n_works=n_works_each)
        return results

    def embed_concepts(self) -> int:
        """
        Embed all Concept nodes by their display_name so concept-typed
        entity_lookup sub-queries (e.g. "protein folding") can resolve to
        the matching concept node via vector search.
        Returns number of concepts embedded.
        """
        cids = self.graph.get_nodes_by_type("Concept")
        get_nodes_batch = getattr(self.graph, "get_nodes_batch", None)
        node_map = get_nodes_batch(cids) if get_nodes_batch else {
            cid: (self.graph.get_node(cid) or {}) for cid in cids
        }
        concepts = [
            (cid, (node_map.get(cid) or {}).get("display_name") or "")
            for cid in cids
            if (node_map.get(cid) or {}).get("embedding") is None
        ]
        concepts = [(cid, name) for cid, name in concepts if name]
        if not concepts:
            return 0
        print(f"[Loader] Embedding {len(concepts)} concepts by display_name...")
        ids, names = zip(*concepts)
        embeddings = self.encoder.encode(list(names), batch_size=64, show_progress_bar=False)
        _set_embeddings(self.graph, ids, embeddings)
        return len(concepts)

    def enrich_authors(self, sample_size: int = 40, n_works_each: int = 15) -> int:
        """
        For the most prolific authors already in the graph, fetch their other
        works. This surfaces cross-topic publications (e.g. a GNN author who
        also publishes on protein folding), creating the relational bridges
        that the multi-hop traversal depends on.
        Returns total number of new works added.
        """
        # Rank authors by current degree (number of works they authored in-graph)
        authors = self.graph.get_nodes_by_type("Author")
        author_degree = []
        for aid in authors:
            deg = len(self.graph.get_neighbors(aid, edge_type="AUTHORED_BY", direction="in"))
            author_degree.append((aid, deg))
        author_degree.sort(key=lambda x: x[1], reverse=True)
        top_authors = [a for a, _ in author_degree[:sample_size]]

        print(f"[Loader] Enriching {len(top_authors)} top authors with cross-topic works...")
        total_new = 0
        for i, aid in enumerate(top_authors, 1):
            n = self.load_author_works(aid, n_works=n_works_each)
            total_new += n
            if i % 10 == 0:
                print(f"[Loader]   enriched {i}/{len(top_authors)} authors, +{total_new} works so far")
            time.sleep(0.05)
        print(f"[Loader] Enrichment added {total_new} new works")
        return total_new

    def load_author_works(self, author_id: str, n_works: int = 20) -> int:
        """Fetch additional works for a specific author (used to find cross-topic authors)."""
        params = {
            "filter": f"authorships.author.id:{author_id}",
            "per_page": min(n_works, 50),
            "select": "id,title,abstract_inverted_index,concepts,cited_by_count,publication_year",
            "mailto": CONTACT,
        }
        data = self._get(f"{OPENALEX_BASE}/works", params)
        if not data:
            return 0

        works = data.get("results", [])
        texts_to_embed = []
        loaded = 0
        for work in works:
            work_id = work.get("id", "")
            if not work_id or self._seen(work_id):
                continue
            title = work.get("title") or ""
            abstract = self._reconstruct_abstract(work.get("abstract_inverted_index") or {})
            self.graph.add_node(
                work_id,
                node_type="Work",
                title=title,
                abstract=abstract,
                cited_by_count=work.get("cited_by_count", 0),
                publication_year=work.get("publication_year"),
                embedding=None,
            )
            texts_to_embed.append((work_id, f"{title}. {abstract}"))
            try:
                self.graph.add_edge(work_id, author_id, rel="AUTHORED_BY")
            except KeyError:
                pass
            for concept in work.get("concepts", []):
                concept_id = concept.get("id", "")
                if not concept_id:
                    continue
                if not self._seen(concept_id):
                    self.graph.add_node(
                        concept_id,
                        node_type="Concept",
                        display_name=concept.get("display_name", ""),
                        level=concept.get("level", 0),
                    )
                try:
                    self.graph.add_edge(work_id, concept_id, rel="HAS_CONCEPT")
                except KeyError:
                    pass
            loaded += 1

        if texts_to_embed:
            ids, texts = zip(*texts_to_embed)
            embeddings = self.encoder.encode(list(texts), batch_size=32, show_progress_bar=False)
            _set_embeddings(self.graph, ids, embeddings)
        return loaded

    @staticmethod
    def _reconstruct_abstract(inverted_index: dict) -> str:
        """Reconstruct abstract text from OpenAlex inverted index format."""
        if not inverted_index:
            return ""
        positions: list[tuple[int, str]] = []
        for word, pos_list in inverted_index.items():
            for pos in pos_list:
                positions.append((pos, word))
        positions.sort(key=lambda x: x[0])
        return " ".join(w for _, w in positions)
