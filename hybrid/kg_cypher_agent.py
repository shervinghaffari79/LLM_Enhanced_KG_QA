"""Cypher tool-calling fallback for complex/multi-hop queries the fixed HDQA
decomposition tree (pipeline/query_decomposer.py's 4 node types) returns
poor or empty results for on the Neo4j backend.

Triggered by hybrid/kg_agent.py's kg_node when HDQAOrchestrator.run() comes
back with too few triples (see hybrid.config.MIN_TRIPLES_FOR_GOOD_RESULT).
Rather than a fixed pipeline, an LLM is bound to the deterministic Cypher
tools in hybrid/kg_cypher_tools.py and runs a bounded tool-calling loop
(mirrors hybrid/memory_agent.py's pattern) — giving it schema introspection,
vector + keyword search, neighbor/multi-hop traversal, attribute filtering,
and aggregate multi-hop patterns (shared_neighbors, bounded_path) that
together cover the graph more flexibly than the fixed dispatcher primitives,
and stay in sync as the graph gains new node/relationship types.
"""

from __future__ import annotations

from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage

from hybrid.config import MAX_CYPHER_TOOL_STEPS
from hybrid.kg_cypher_tools import make_cypher_tools
from hybrid.llm import get_llm

_AGENT_SYSTEM = (
    "You are the Cypher Retrieval Agent for a scholarly citation knowledge graph. "
    "The FIXED retrieval pipeline already tried this query and found too little — "
    "you have more flexible tools: schema introspection, semantic + keyword paper "
    "search, neighbor/multi-hop traversal, attribute filtering, and aggregate "
    "patterns (shared_neighbors for 'X and Y' overlap questions, bounded_path for "
    "'how are X and Y connected'). Call describe_graph_schema first so you know "
    "what node/relationship types actually exist right now — the graph grows over "
    "time. Use abstracts (via get_node_info) to judge topical relevance, not just "
    "titles. Work step by step: find candidate papers/authors, then traverse. Stop "
    "calling tools once you have enough to answer, or once you're confident the "
    "graph genuinely doesn't have it — do not loop indefinitely.\n\n"
    "CURRENT GRAPH SCHEMA:\n{schema}"
)

_FINAL_SYSTEM = (
    "Based on the tool calls and results above, write a concise, evidence-grounded "
    "answer to the QUERY. Cite specific paper titles/authors/institutions you found. "
    "If the graph genuinely has nothing relevant, say so plainly rather than "
    "inventing anything."
)


def _flatten(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(b.get("text", "") for b in content if isinstance(b, dict))
    return str(content)


def cypher_fallback(query: str, store) -> dict:
    """Returns {"answer": str, "triples_kept": list[str], "papers": list[str]},
    the same shape hybrid/kg_agent.py's kg_node already appends to kg_results."""
    tools, seen_works = make_cypher_tools(store)
    tool_map = {t.name: t for t in tools}
    llm = get_llm("low").bind_tools(tools)

    schema = store.describe_schema()
    messages = [
        SystemMessage(_AGENT_SYSTEM.format(schema=schema)),
        HumanMessage(f"QUERY: {query}"),
    ]

    evidence: list[str] = []
    for _ in range(MAX_CYPHER_TOOL_STEPS):
        ai = llm.invoke(messages)
        messages.append(ai)
        calls = getattr(ai, "tool_calls", None) or []
        if not calls:
            break
        for tc in calls:
            try:
                result = tool_map[tc["name"]].invoke(tc["args"])
            except Exception as e:
                result = f"ERROR: {e}"
            evidence.append(f"{tc['name']}({tc['args']}) -> {result}")
            messages.append(ToolMessage(content=str(result), tool_call_id=tc["id"]))

    final = get_llm("low").invoke(messages + [HumanMessage(_FINAL_SYSTEM)])
    answer = _flatten(final.content) or "(the graph had no relevant results)"

    papers = [
        f"{d['title']} ({d.get('publication_year') or 'n/a'}, {d.get('cited_by_count', 0)} cites)"
        for d in seen_works.values() if d.get("title")
    ][:8]

    return {"answer": answer, "triples_kept": evidence[-30:], "papers": papers}
