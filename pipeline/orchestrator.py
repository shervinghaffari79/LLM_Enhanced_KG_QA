"""
HDQA Orchestrator — ties all 5 stages together.

Pipeline:
  1. Query Decomposer  → typed sub-query tree
  2. Primitive Dispatcher → entity IDs per sub-query node
  3. Subgraph Assembler → unified NetworkX subgraph
  4. Context Pruner    → budget-constrained triple list
  5. Generator         → final LLM answer with cited triples
"""

import os
from typing import Any

from kg.graph_store import LocalGraphStore
from pipeline.query_decomposer import decompose
from pipeline.primitive_dispatcher import dispatch_tree
from pipeline.subgraph_assembler import assemble, linearize_subgraph
from pipeline.context_pruner import prune
from pipeline.generator import generate


class HDQAOrchestrator:
    def __init__(self, graph: LocalGraphStore):
        self.graph = graph
        self.token_budget = int(os.getenv("TOKEN_BUDGET", "600"))

    def _abstract_snippets(self, subgraph, candidate_ids: list[str],
                           max_papers: int = 10, words: int = 55) -> list[str]:
        """Build 'PAPER <title>: <abstract snippet>' context lines for the most
        relevant Work nodes (candidates first, then other Works in the subgraph)."""
        ids = list(dict.fromkeys(list(candidate_ids) + list(subgraph.nodes())))
        lines, n = [], 0
        for nid in ids:
            node = self.graph.get_node(nid)
            if not node or node.get("node_type") != "Work":
                continue
            abstract = (node.get("abstract") or "").strip()
            if not abstract:
                continue
            snippet = " ".join(abstract.split()[:words])
            title = node.get("title") or ""
            lines.append(f"PAPER {title}: {snippet}")
            n += 1
            if n >= max_papers:
                break
        return lines

    def _retrieval_trace(self, tree: Any, dispatch_results: dict[str, list[str]],
                         max_labels: int = 8) -> list[str]:
        """One 'RETRIEVAL <stage>' line per executed plan stage, naming up to
        max_labels of its results. Ground truth of what the plan found; fed to
        the generator un-prunable (see run())."""
        node_meta = {n.id: n for n in tree.nodes}
        shown_ids = {nid for ids in dispatch_results.values() for nid in ids[:max_labels]}
        get_nodes_batch = getattr(self.graph, "get_nodes_batch", None)
        if get_nodes_batch:
            node_map = get_nodes_batch(list(shown_ids))
        else:
            node_map = {nid: self.graph.get_node(nid) for nid in shown_ids}

        lines = []
        for stage_id, ids in dispatch_results.items():
            if not ids:
                continue
            meta = node_meta.get(stage_id)
            desc = f"{meta.type}: {meta.description}" if meta else stage_id
            labels = []
            for nid in ids[:max_labels]:
                d = node_map.get(nid) or {}
                labels.append(str(d.get("title") or d.get("display_name") or nid))
            suffix = "" if len(ids) <= max_labels else f" (+{len(ids) - max_labels} more)"
            lines.append(f"RETRIEVAL {stage_id} [{desc}] -> {len(ids)} results: "
                         + " | ".join(labels) + suffix)
        return lines

    def _templated_summary(self, query: str, subgraph, final_node_ids: list[str]) -> str:
        """Deterministic, LLM-free per-query summary: the top grounded papers
        with year/citation counts. Used for the fan-out hops so we don't spend
        an LLM generation on each intermediate query — the Revisor scores on
        the triples/evidence and the Dialog present node writes the single
        final composition. Saves N+ generation calls per turn."""
        get_nodes_batch = getattr(self.graph, "get_nodes_batch", None)
        node_map = (get_nodes_batch(final_node_ids) if get_nodes_batch
                    else {nid: self.graph.get_node(nid) for nid in final_node_ids})
        lines = []
        for nid in final_node_ids:
            d = node_map.get(nid) or {}
            if d.get("node_type") != "Work" or not d.get("title"):
                continue
            yr = d.get("publication_year") or "n/a"
            cites = d.get("cited_by_count", 0)
            lines.append(f"- {d['title']} ({yr}, cited:{cites})")
            if len(lines) >= 8:
                break
        if not lines:
            return f"No grounded papers retrieved for: {query}"
        return f"Top retrieved papers for '{query}':\n" + "\n".join(lines)

    def run(self, query: str, tree: Any = None, generate_answer: bool = True) -> dict[str, Any]:
        """
        Execute the full HDQA pipeline for a query.
        If `tree` is provided, skip decomposition (decompose once upstream).
        If `generate_answer` is False, skip the Stage-5 LLM call and return a
        deterministic templated paper summary instead (fast fan-out path).

        Returns a result dict containing:
          - answer: generated recommendation text
          - decomposition_tree: list of sub-query node dicts
          - dispatch_results: {node_id: [entity_ids]} per stage
          - triples_kept: the pruned triples fed to the LLM
          - pruning_stats: token savings and score stats
          - generation_metadata: model/usage info
        """
        print(f"\n{'='*60}")
        print(f"[HDQA] Query: {query}")
        print(f"{'='*60}")

        # Stage 1: Decompose (reuse upstream tree if provided)
        if tree is None:
            tree = decompose(query, graph=self.graph)
        tree_repr = [
            {"id": n.id, "type": n.type, "description": n.description, "depends_on": n.depends_on}
            for n in tree.nodes
        ]

        # Stage 2: Dispatch
        dispatch_results = dispatch_tree(tree, self.graph)

        # Collect all final candidate node IDs (last-stage results = most filtered)
        final_node_ids = list(dispatch_results.values())[-1] if dispatch_results else []
        # Graceful degradation: if the final (most-constrained) stage is empty,
        # fall back to the largest non-empty intermediate result set.
        if not final_node_ids and dispatch_results:
            non_empty = [v for v in dispatch_results.values() if v]
            if non_empty:
                final_node_ids = max(non_empty, key=len)
                print(f"[HDQA] Final stage empty — falling back to largest "
                      f"intermediate set ({len(final_node_ids)} entities)")
        print(f"[HDQA] Final candidates: {len(final_node_ids)} entities")

        # Stage 3: Assemble
        subgraph = assemble(dispatch_results, self.graph)
        all_triples = linearize_subgraph(subgraph)

        # Augment with abstract snippets of candidate Works so explanatory
        # ("what/why/how") questions have textual content to draw on — triples
        # alone carry no prose. The cross-encoder pruner then ranks these
        # snippets against the query alongside the triples.
        abstract_lines = self._abstract_snippets(subgraph, final_node_ids)
        all_context = all_triples + abstract_lines

        # Stage 4: Prune
        pruned_triples, pruning_stats = prune(all_context, query, token_budget=self.token_budget)

        # Append the retrieval trace AFTER pruning so it cannot be dropped.
        # The pruner scores context lines by query-text relevance, which can
        # discard the very triples that prove what the multi-hop plan found —
        # e.g. an intersection stage finds 9 overlapping authors, but none of
        # the triples naming them survive the budget, and the generator then
        # denies an overlap the retrieval actually established.
        trace_lines = self._retrieval_trace(tree, dispatch_results)
        generation_context = pruned_triples + trace_lines

        # Stage 5: Generate (LLM) — or a deterministic summary on the fast
        # fan-out path, where the single final composition happens downstream.
        if generate_answer:
            answer, gen_meta = generate(query, generation_context)
            print(f"\n[HDQA] Answer preview: {answer[:200]}...")
        else:
            answer = self._templated_summary(query, subgraph, final_node_ids)
            gen_meta = {"model": "templated_summary", "triples_used": len(generation_context)}
            print(f"\n[HDQA] Retrieval-only summary: {len(final_node_ids)} candidates")

        return {
            "query": query,
            "answer": answer,
            "decomposition_tree": tree_repr,
            "dispatch_results": {k: v[:5] for k, v in dispatch_results.items()},  # truncate for display
            "triples_kept": pruned_triples,
            "pruning_stats": pruning_stats,
            "generation_metadata": gen_meta,
            "final_candidates": final_node_ids[:10],
        }
