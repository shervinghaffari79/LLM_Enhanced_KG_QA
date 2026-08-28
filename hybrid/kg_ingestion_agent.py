"""KG Ingestion Agent — the write-back loop that makes the system self-improving.

When the Research Agent's open-web results are judged VALID (the Revisor's
web-augmented faithfulness cleared INGEST_MIN_FAITHFULNESS), this dedicated
agent normalizes each result into a schema-identical Work node (+ Concept
nodes/edges), embeds it with the SAME encoder HDQA uses, writes it into the
PERSISTENT KG, and saves to disk.

Consequence: on any upcoming query, HDQA's entity_lookup vector_search finds the
ingested paper in the KG and returns it directly — the KG now returns the same
result the researcher previously obtained via the web.
"""

from __future__ import annotations

import hashlib

from hybrid.config import INGEST_MIN_FAITHFULNESS, KG_PERSIST_PATH
from hybrid.llm import get_llm
from hybrid.schemas import IngestionPlan
from hybrid.state import HybridState

from kg.graph_store import LocalGraphStore

_INGEST_SYSTEM = (
    "You are the KG Ingestion Agent. You are given web search results. For each, "
    "decide if it is a REAL, RELEVANT scholarly work worth adding to a research "
    "knowledge graph (valid=true) or noise/blog/duplicate (valid=false). For valid "
    "ones, produce a clean title, a 1-3 sentence abstract, key concepts, and the "
    "publication year if evident. Reference each by its 0-based index. Be strict: "
    "reject vendor pages, docs, and non-papers."
)


def _work_id(url: str, title: str) -> str:
    """Stable node id from the URL (fallback: hash of title)."""
    key = url.strip() or f"web:{hashlib.md5(title.encode()).hexdigest()[:12]}"
    return key


def make_ingestion_node(loader, persistent_graph: LocalGraphStore, kg_path: str = KG_PERSIST_PATH):
    """Ingestion spoke sharing the loader's encoder + the persistent KG store."""

    def _concept_id(name: str) -> str:
        return f"webconcept:{hashlib.md5(name.lower().encode()).hexdigest()[:12]}"

    def ingestion_node(state: HybridState) -> HybridState:
        web = state.get("research_evidence") or []
        faith = state.get("revisor", {}).get("faithfulness", 0)
        # Deterministic validity gate: only ingest when the Revisor judged the
        # web-augmented answer at least minimally faithful.
        if not web or faith < INGEST_MIN_FAITHFULNESS:
            return {
                **state,
                "kg_ingested": True,
                "ingestion_report": {"ingested": 0, "reason": f"gate not met (faithfulness={faith})"},
                "stage": "INGESTED",
            }

        listing = "\n".join(
            f"[{i}] title={e.get('claim', '')} | url={e.get('source', '')} | snippet={e.get('snippet', '')[:300]}"
            for i, e in enumerate(web)
        )
        plan: IngestionPlan = (
            get_llm("low")
            .with_structured_output(IngestionPlan)
            .invoke([("system", _INGEST_SYSTEM), ("user", listing)])
        )

        added, texts_to_embed, concept_texts = [], [], []
        for p in plan.papers:
            if not p.valid or not (0 <= p.index < len(web)):
                continue
            url = web[p.index].get("source", "")
            wid = _work_id(url, p.title)
            if persistent_graph.has_node(wid):
                continue  # already ingested — idempotent
            persistent_graph.add_node(
                wid, node_type="Work",
                title=p.title, abstract=p.abstract,
                cited_by_count=0, publication_year=p.publication_year,
                doi=url, provenance="web_ingested", embedding=None,
            )
            texts_to_embed.append((wid, f"{p.title}. {p.abstract}"))
            for c in p.concepts:
                cid = _concept_id(c)
                if not persistent_graph.has_node(cid):
                    persistent_graph.add_node(cid, node_type="Concept", display_name=c, level=0)
                    concept_texts.append((cid, c))
                try:
                    persistent_graph.add_edge(wid, cid, rel="HAS_CONCEPT", score=1.0)
                except KeyError:
                    pass
            added.append({"id": wid, "title": p.title, "year": p.publication_year})

        # Embed new Works + Concepts with the SAME encoder HDQA retrieves against.
        for batch in (texts_to_embed, concept_texts):
            if batch:
                ids, texts = zip(*batch)
                embs = loader.encoder.encode(list(texts), batch_size=32, show_progress_bar=False)
                for nid, emb in zip(ids, embs):
                    persistent_graph.set_embedding(nid, emb)

        if added:
            persistent_graph.save(kg_path)  # survives to upcoming sessions

        return {
            **state,
            "kg_ingested": True,
            "ingestion_report": {
                "ingested": len(added),
                "papers": added,
                "kg_size": persistent_graph.stats()["nodes"],
                "path": kg_path,
            },
            "stage": "INGESTED",
        }

    return ingestion_node
