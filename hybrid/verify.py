"""Verification harness for the self-improving loop + long-range memory.

Runs LLM-only (no OpenAlex fetches) so it's fast and budget-safe. Proves:
  A. KG write-back: valid web evidence -> ingested Work nodes -> saved to disk ->
     reloaded in a fresh store -> HDQA's retrieval (vector_search) returns it.
     => "for upcoming queries the KG returns the same result the researcher got."
  B. Long-range memory: a profile written in session 1 is restored in session 2
     and is still semantically retrievable for a later, differently-worded query.
"""

from __future__ import annotations

import os
import tempfile

from dotenv import load_dotenv

load_dotenv()

import hybrid  # noqa: F401
from hybrid.kg_ingestion_agent import make_ingestion_node
from hybrid.memory_agent import make_memory_nodes
from kg.data_loader import OpenAlexLoader
from kg.graph_store import LocalGraphStore

OK, FAIL = "✓", "✗"


def test_kg_writeback():
    print("\n=== A. KG write-back loop ===")
    tmp = tempfile.mkdtemp()
    kg_path = os.path.join(tmp, "kg.json")
    graph = LocalGraphStore()
    loader = OpenAlexLoader(graph)
    ingest = make_ingestion_node(loader, graph, kg_path)

    # Mock a validated web fallback for a query HDQA could not answer from the KG.
    web = [
        {"claim": "YOLO-ReT: Towards High Accuracy Real-Time Object Detection on Edge GPUs",
         "source": "https://arxiv.org/abs/2110.13713",
         "snippet": "A structured pruning and TensorRT-deployable detection head that "
                    "yields real end-to-end latency gains on NVIDIA edge GPUs for the YOLO family."},
        {"claim": "Some vendor product page",
         "source": "https://example.com/buy", "snippet": "Buy our GPU now, best prices."},
    ]
    state = {"research_evidence": web, "revisor": {"faithfulness": 4}}
    out = ingest(state)
    rep = out["ingestion_report"]
    print(f"  ingested={rep['ingested']} (expected 1; the vendor page must be rejected)")
    assert rep["ingested"] == 1, "ingestion should keep exactly the real paper"
    assert os.path.exists(kg_path), "persistent KG must be saved to disk"
    print(f"  {OK} valid paper ingested, noise rejected, saved to disk")

    # Fresh session: reload from disk, retrieve with the SAME mechanism HDQA uses.
    reloaded = LocalGraphStore()
    assert reloaded.load(kg_path)
    q_emb = loader.encoder.encode("real-time YOLO object detection pruning on NVIDIA GPUs")
    ranked = reloaded.vector_search(q_emb, node_type="Work", top_k=3)
    top_id = ranked[0][0]
    top = reloaded.get_node(top_id)
    print(f"  top KG hit after reload: '{top['title']}' (provenance={top.get('provenance')})")
    assert top.get("provenance") == "web_ingested", "ingested paper must be retrievable next session"
    print(f"  {OK} upcoming query retrieves the ingested paper from the persistent KG")


def test_long_range_memory():
    print("\n=== B. Long-range memory (cross-session) ===")
    tmp = tempfile.mkdtemp()
    mem_path = os.path.join(tmp, "mem.json")

    # --- Session 1: establish a preference, then the profile is persisted. ---
    monitor1, mem1, iface1 = make_memory_nodes(persist_path=mem_path)
    s = {"conversation": [
        {"role": "assistant", "content": "What's your area?"},
        {"role": "user", "content": "I work on graph neural networks for drug discovery and "
                                    "molecular property prediction."},
    ]}
    monitor1(s)
    size1 = mem1.store_size()
    print(f"  session1 store: {size1}")
    assert size1["canonical"] >= 1 and os.path.exists(mem_path)
    print(f"  {OK} preference written and profile persisted")

    # --- Session 2: fresh memory, restore from disk, retrieve for a later query. ---
    monitor2, mem2, iface2 = make_memory_nodes(persist_path=mem_path)
    restored = mem2.store_size()["canonical"]
    print(f"  session2 restored {restored} canonical entries")
    assert restored >= 1, "prior-session profile must be restored"
    hits = iface2.retrieve("papers on GNNs for molecules", top_k=5)
    print(f"  retrieval for a differently-worded later query -> top sim={hits[0]['similarity']:.3f}: "
          f"'{hits[0]['content'][:60]}'")
    assert hits and hits[0]["similarity"] > 0.3, "early preference must resurface for a related later query"
    print(f"  {OK} long-range dependency: session-1 preference retrieved in session 2")


if __name__ == "__main__":
    test_kg_writeback()
    test_long_range_memory()
    print("\nAll verification checks passed.")
