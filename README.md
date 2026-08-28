# HDQA: Hierarchical Decomposition + Adaptive Subgraph Assembly

A **training-free, fully-traceable** KG-augmented LLM retrieval system for scholarly
paper recommendation. Extends the KG-augmented inference paradigm (ToG, RoG, StructGPT,
KnowGPT) with three novel components.

## Novelty (vs. existing methods)

| Property | ToG | RoG | StructGPT | KnowGPT | **HDQA (ours)** |
|---|---|---|---|---|---|
| Query decomposition | ✗ | ✗ | ✗ | ✗ | ✓ tree-structured |
| Typed retrieval primitives | ✗ | ✗ | Fixed set | ✗ | ✓ dynamic dispatch |
| Subgraph pruning | ✗ | ✗ | ✗ | ✗ | ✓ budget-aware |
| Heterogeneous scholarly KG | ✗ | Partial | ✗ | ✗ | ✓ designed for it |
| Training-free | ✓ | ✗ | ✓ | ✓ | ✓ |
| Traceable | Partial | ✓ | Partial | ✗ | ✓ full provenance |

## Architecture (5 stages)

1. **Query Decomposer** (`pipeline/query_decomposer.py`) — LLM decomposes the query
   into a typed tree of sub-queries (`entity_lookup`, `relational_traversal`,
   `intersection`, `temporal_filter`). One OpenAI Responses API call.
2. **Primitive Dispatcher** (`pipeline/primitive_dispatcher.py`) — routes each sub-query
   to its matched primitive: vector search (SciBERT/MiniLM), multi-hop graph traversal,
   set intersection, or temporal filter. Executes in topological order.
3. **Subgraph Assembler** (`pipeline/subgraph_assembler.py`) — unions retrieved node
   sets into one NetworkX subgraph, deduplicated by OpenAlex entity ID, linearized to triples.
4. **Context Pruner** (`pipeline/context_pruner.py`) — cross-encoder
   (`ms-marco-MiniLM-L-6-v2`) scores each triple vs. the query; greedily keeps the
   highest-scoring within a token budget. Reports token savings.
5. **Generator** (`pipeline/generator.py`) — final OpenAI Responses API call
   (`gpt-5.4-nano`) with pruned triples + query; emits recommendations with cited triples.

## Local Graph Database

Uses **NetworkX** (`nx.MultiDiGraph`) persisted as JSON — no Neo4j/server needed.
Schema mirrors OpenAlex: `Work`, `Author`, `Concept`, `Institution` nodes;
`AUTHORED_BY`, `HAS_CONCEPT`, `CITES`, `AFFILIATED_WITH` edges.
Data is fetched live from the **OpenAlex REST API** (real scholarly dataset).

## Evaluation (`evaluate/metrics.py`)

Metrics aligned with the KG survey benchmarking protocol (WebQSP/CWQ):
- **Hits@1, Hits@3, Hits@10** (KGQA standard)
- **MRR** (filtered, Bordes et al. 2013)
- **F1** over answer sets
- **Faithfulness** (cited triples ⊆ retrieved triples — hallucination measure)
- **Token efficiency** (pruner savings vs. naive full-subgraph prepending)

SOTA reference baselines (survey §4.6, WebQSP Hits@1): ToG/GPT-4 82.6,
RoG 85.7, GNN-RAG 85.7, GCR 92.2.

## Run

```bash
python3.11 -m pip install -r requirements.txt
python3.11 main.py
```

First run fetches ~150 works from OpenAlex and caches the graph to
`data/graph_store.json`. Subsequent runs reuse the cache.

Config via `.env`: `LLM_MODEL`, `EMBEDDING_MODEL`, `CROSS_ENCODER_MODEL`,
`TOKEN_BUDGET`, `MAX_ENTITY_RESULTS`, `MAX_RELATIONAL_HOPS`.
