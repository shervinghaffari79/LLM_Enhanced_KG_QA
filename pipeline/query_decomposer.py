"""
Stage 1 — Query Decomposer.
Uses the OpenAI Responses API to decompose a natural-language query
into a typed tree of sub-queries (entity_lookup, relational_traversal,
intersection, temporal_filter).
"""

import json
import os
from typing import Any

from openai import OpenAI
from pydantic import BaseModel, field_validator

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"), timeout=120.0, max_retries=4)
MODEL = os.getenv("LLM_MODEL", "gpt-5.4-nano")
# Decomposition is a small structured-planning task; profiling showed medium
# reasoning effort dominated per-query latency (~40-60s of hidden reasoning
# per call on the nano model) with no quality gain over low.
REASONING_EFFORT = os.getenv("LLM_REASONING_EFFORT", "low")

DECOMPOSE_SYSTEM = """You are a query planner for a scholarly knowledge graph.
Given a user query, decompose it into a JSON tree of typed sub-queries.

Node types:
- entity_lookup: find nodes by semantic similarity (vector search)
  Fields: id, type="entity_lookup", description (str), node_type ("Work"|"Author"|"Concept"|"Venue")
  ("Venue" = the journal/conference a paper was published in; only use it if the
  query is clearly about venues, since Concept/Venue coverage varies by KG backend.)
- relational_traversal: hop through edges from a prior result set
  Fields: id, type="relational_traversal", description (str), depends_on (str, parent id),
          hops (list of {edge: str, direction: "out"|"in", filter_attr: str (opt), filter_value: str (opt)})
  Valid edges: AUTHORED_BY, HAS_CONCEPT, CITES, AFFILIATED_WITH, PUBLISHED_IN (Work->Venue)
- intersection: set intersection of two prior result sets
  Fields: id, type="intersection", description (str), depends_on (list of 2 str ids)
- temporal_filter: filter a result set by publication_year
  Fields: id, type="temporal_filter", description (str), depends_on (str), operator (">="|"<="), year (int)

Return ONLY a JSON object with key "nodes": list of node objects (no markdown, no explanation).
Execution order is determined by depends_on dependencies.
Use the FEWEST nodes that answer the query — typically 1-4, at most 6. Do not
create a separate entity_lookup per keyword; one lookup per distinct concept.

Example for "papers on GNNs for drug discovery by authors who also work on protein folding":
{
  "nodes": [
    {"id": "Q1", "type": "entity_lookup", "description": "papers on graph neural networks for drug discovery", "node_type": "Work"},
    {"id": "Q2", "type": "relational_traversal", "description": "authors of Q1 papers who also work on protein folding", "depends_on": "Q1", "hops": [{"edge": "AUTHORED_BY", "direction": "out"}, {"edge": "HAS_CONCEPT", "direction": "out", "filter_attr": "display_name", "filter_value": "protein folding"}]},
    {"id": "Q3", "type": "intersection", "description": "papers by Q2 authors on GNN drug discovery topics", "depends_on": ["Q1", "Q2"]}
  ]
}"""


class DecompositionNode(BaseModel):
    id: str
    type: str
    description: str
    node_type: str = "Work"
    depends_on: Any = None
    hops: list[dict] = []
    operator: str = ">="
    year: int = 2000

    @field_validator("type")
    @classmethod
    def validate_type(cls, v):
        allowed = {"entity_lookup", "relational_traversal", "intersection", "temporal_filter"}
        if v not in allowed:
            raise ValueError(f"Unknown node type: {v}")
        return v


class DecompositionTree(BaseModel):
    nodes: list[DecompositionNode]

    def execution_order(self) -> list[DecompositionNode]:
        """Topological sort respecting depends_on."""
        resolved: list[str] = []
        ordered: list[DecompositionNode] = []
        remaining = list(self.nodes)
        max_iters = len(remaining) * 2
        iters = 0
        while remaining:
            iters += 1
            if iters > max_iters:
                # fallback: return as-is
                ordered.extend(remaining)
                break
            for node in remaining[:]:
                deps = node.depends_on
                if deps is None:
                    ordered.append(node)
                    resolved.append(node.id)
                    remaining.remove(node)
                elif isinstance(deps, str) and deps in resolved:
                    ordered.append(node)
                    resolved.append(node.id)
                    remaining.remove(node)
                elif isinstance(deps, list) and all(d in resolved for d in deps):
                    ordered.append(node)
                    resolved.append(node.id)
                    remaining.remove(node)
        return ordered


def decompose(query: str, graph: Any = None) -> DecompositionTree:
    """
    Call the LLM to decompose query into a typed sub-query tree.
    Returns a validated DecompositionTree.

    If `graph` exposes describe_schema() (e.g. Neo4jGraphStore), its live
    schema is appended to the system prompt so the planner only targets node
    types/edges that actually have data right now (e.g. it won't plan a
    Concept/HAS_CONCEPT hop against a graph that has no Concept nodes yet) —
    plans stay correct as the graph gains new labels/relationships over time.
    """
    system = DECOMPOSE_SYSTEM
    describe_schema = getattr(graph, "describe_schema", None)
    if describe_schema:
        try:
            system = (
                f"{DECOMPOSE_SYSTEM}\n\n"
                f"IMPORTANT: this specific graph currently only has the following node "
                f"types/relationships with real data — do NOT plan entity_lookup/hops "
                f"against a type or edge that isn't listed below, even if mentioned "
                f"above as generally valid:\n{describe_schema()}"
            )
        except Exception as e:
            print(f"[Decomposer] describe_schema() failed, using generic prompt: {e}")

    print(f"[Decomposer] Decomposing query: '{query}'")
    try:
        response = client.responses.create(
            model=MODEL,
            input=[
                {"role": "system", "content": system},
                {"role": "user", "content": f"Query: {query}"},
            ],
            text={"format": {"type": "text"}, "verbosity": "medium"},
            reasoning={"effort": REASONING_EFFORT, "summary": "auto"},
            tools=[],
            store=True,
            include=["reasoning.encrypted_content"],
        )
        raw = response.output_text.strip()
    except Exception as e:
        print(f"[Decomposer] API error: {e}. Using fallback decomposition.")
        return _fallback_decomposition(query)

    # Strip markdown fences if present
    if raw.startswith("```"):
        raw = raw.split("```")[1]
        if raw.startswith("json"):
            raw = raw[4:]

    try:
        data = json.loads(raw)
        tree = DecompositionTree(**data)
        if len(tree.nodes) > 8:
            # Hard cap: oversized plans (one lookup per keyword) multiply
            # dispatch/network cost with no retrieval gain. Nodes whose
            # dependencies got truncated dispatch to [] harmlessly.
            print(f"[Decomposer] Capping oversized tree: {len(tree.nodes)} -> 8 nodes")
            tree = DecompositionTree(nodes=tree.nodes[:8])
        print(f"[Decomposer] Tree: {[n.id + '(' + n.type + ')' for n in tree.nodes]}")
        return tree
    except Exception as e:
        print(f"[Decomposer] Parse error: {e}. Raw: {raw[:200]}. Using fallback.")
        return _fallback_decomposition(query)


def _fallback_decomposition(query: str) -> DecompositionTree:
    """Single entity_lookup fallback when LLM call fails."""
    return DecompositionTree(nodes=[
        DecompositionNode(
            id="Q1",
            type="entity_lookup",
            description=query,
            node_type="Work",
        )
    ])
