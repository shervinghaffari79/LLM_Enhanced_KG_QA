"""LangGraph-server chat graph for assistant-ui — multi-node, real-time trace.

Each agent step is its own graph node that appends a line to ONE growing
assistant message (stable id). The LangGraph "messages" stream emits the message
after every node, so the browser shows the orchestration trace fill in LIVE —
Dialog → Memory → Orchestrator → HDQA(×k) → Revisor → Research → Ingest →
present — instead of one block at the end. The recommendation is appended to the
same message when it lands.

Per-conversation memory: the Dual-Cylinder store is keyed by thread_id and
created fresh (no cross-session restore), so every NEW chat starts as a brand
new user. The persistent KG (ingested web papers) stays shared — it's a
knowledge base, not user memory.
"""

from __future__ import annotations

import re
import uuid
from typing import Optional

from langchain_core.messages import AIMessage
from langgraph.graph import END, START, MessagesState, StateGraph

import hybrid  # noqa: F401  (activates the _paths shim)
from hybrid.config import KG_PERSIST_PATH, MAX_CLARIFY, MAX_REFINE, MAX_RESEARCH
from hybrid.dialog_agent import dialog_ask_node, dialog_assess_node, dialog_present_node
from hybrid.kg_agent import make_kg_node, plan_queries_node
from hybrid.kg_ingestion_agent import make_ingestion_node
from hybrid.memory_agent import make_memory_nodes
from hybrid.orchestrator import revisor_pass
from hybrid.research_agent import make_research_node
from hybrid.revisor_agent import revisor_node
from kg.data_loader import OpenAlexLoader
from kg.graph_store_factory import get_graph_store


class ChatState(MessagesState):
    conversation: list
    profile_turns_done: int
    profile_complete: bool
    memory_context: str
    pending_queries: list
    current_query: str
    kg_results: list
    revisor: dict
    revisor_pass: bool
    refined_query: Optional[str]
    research_evidence: list
    ingestion_report: dict
    kg_ingested: bool
    route_trace: list
    n_research: int
    n_refine: int
    contradiction: bool
    contradicted_entry_ids: list
    needs_clarification: bool
    clarifying_question: Optional[str]
    clarify_count: int
    stage: str
    final_response: str
    trace: list
    trace_id: str
    phase: str


_META_RE = re.compile(
    r"\b(what|show|list|tell)\b.{0,30}\b(my |your )?(memor|preferenc|profile|know about me|remember about)",
    re.I,
)

# --- shared knowledge base (KG) singletons -----------------------------------
_KG: dict = {}


def _kg():
    if _KG:
        return _KG
    kg = get_graph_store()
    kg.load(KG_PERSIST_PATH)
    loader = OpenAlexLoader(kg)
    _KG.update(
        hdqa=make_kg_node(loader, kg),
        ingest=make_ingestion_node(loader, kg, KG_PERSIST_PATH),
        research=make_research_node(loader, kg, KG_PERSIST_PATH),
    )
    return _KG


# --- per-conversation (per-thread) memory: fresh, no cross-session restore ----
_MEM: dict = {}


def _mem(thread_id: str):
    if thread_id not in _MEM:
        monitor, memory, interface = make_memory_nodes(persist_path=None)
        _MEM[thread_id] = {"monitor": monitor, "memory": memory, "interface": interface}
    return _MEM[thread_id]


def _thread_id(config) -> str:
    try:
        return (config or {}).get("configurable", {}).get("thread_id") or "default"
    except Exception:
        return "default"


def _content_text(c) -> str:
    """Flatten LangChain message content to text. Clients like agent-chat-ui send
    content as a list of blocks (e.g. [{'type':'text','text':...}]); our regex /
    LLM prompts need a plain string."""
    if isinstance(c, str):
        return c
    if isinstance(c, list):
        return "".join(
            (p.get("text", "") if isinstance(p, dict) else str(p)) for p in c
        )
    return "" if c is None else str(c)


def _conversation(msgs) -> list:
    out = []
    for m in msgs:
        role = {"human": "user", "ai": "assistant"}.get(getattr(m, "type", None))
        text = _content_text(getattr(m, "content", None))
        if role and text:
            out.append({"role": role, "content": text})
    return out


def _render_trace(state: dict) -> str:
    return "\n".join(["> 🧭 **Orchestration trace**", *state.get("trace", [])])


def _step(state: dict, new_lines: list, updates: dict | None = None, answer: str | None = None) -> dict:
    """Grow the TRACE message (one bubble that fills in as agents run). When an
    `answer` is produced, emit it as a SEPARATE message AFTER the trace — so the
    agent/tool-call trace is always shown before the final response."""
    updates = dict(updates or {})
    updates["trace"] = list(state.get("trace", [])) + new_lines
    updates["trace_id"] = state["trace_id"]  # downstream nodes address the same trace bubble
    merged = {**state, **updates}
    msgs = [AIMessage(content=_render_trace(merged), id=state["trace_id"])]
    if answer is not None:
        updates["final_response"] = answer
        msgs.append(AIMessage(content=answer, id=uuid.uuid4().hex))  # new bubble, after the trace
    else:
        updates["final_response"] = state.get("final_response", "")
    updates["messages"] = msgs
    return updates


# --- nodes -------------------------------------------------------------------

def _tool_line(tc: dict) -> str:
    name, a = tc["tool"], tc.get("args", {})
    if name == "write_memory":
        d = f"{a.get('cylinder_type', '?')[:4]}/{a.get('layer', '?')[:3]} \"{(a.get('content') or '')[:38]}\""
    elif name == "link_entries":
        d = f"{a.get('source_id')}↔{a.get('target_id')} ({a.get('relation', '')[:18]})"
    elif name == "retire_entry":
        d = f"#{a.get('entry_id')}"
    elif name == "retrieve_memory":
        d = f"\"{(a.get('query') or '')[:30]}\""
    else:
        d = ""
    return f"> &nbsp;&nbsp;&nbsp;↳ 🛠️ `{name}({d})`"


def dialog_memory(state: ChatState, config) -> dict:
    s = _mem(_thread_id(config))
    conv = _conversation(state["messages"])
    last_user = next((m["content"] for m in reversed(conv) if m["role"] == "user"), "")
    # FRESH trace id + cleared answer/trace every turn (these channels are
    # checkpointed; reusing them made new turns overwrite old messages and
    # re-render a previous turn's answer). One assistant message per turn.
    tid = uuid.uuid4().hex
    base = {**state, "trace_id": tid, "trace": [], "final_response": ""}

    w = {"conversation": conv, "memory_context": state.get("memory_context", ""),
         "profile_turns_done": state.get("profile_turns_done", 0)}
    w = dialog_assess_node(w)
    # Clarify WHENEVER the Dialog Agent judges it ambiguous, but cap the number
    # of clarifications per conversation so it can never loop forever.
    clarify_count = state.get("clarify_count", 0)
    if clarify_count >= MAX_CLARIFY:
        w["needs_clarification"] = False
        w["clarifying_question"] = None
    w = s["monitor"](w)

    mr = w.get("memory_report", {})
    ss = mr.get("store_size", {})
    retired = mr.get("retired_contradicted") or []
    lines = [
        f"> - 🗣️ **Dialog Agent** · assessed turn ("
        f"{'contradiction' if w.get('contradiction') else 'no contradiction'}"
        f"{' · needs-clarification' if w.get('needs_clarification') else ''})",
        f"> - 🧠 **Memory Agent** · {len(mr.get('tool_calls') or [])} tool calls"
        f" · links={mr.get('perceived_links', 0)}"
        f" · store raw {ss.get('raw', '?')}→canonical {ss.get('canonical', '?')}"
        f"{(' · forgot ' + str(retired)) if retired else ''}",
    ]
    lines += [_tool_line(tc) for tc in (mr.get("tool_calls") or [])]

    carry = {"conversation": conv, "memory_context": w.get("memory_context", ""),
             "contradiction": w.get("contradiction"), "needs_clarification": w.get("needs_clarification"),
             "clarifying_question": w.get("clarifying_question"), "clarify_count": clarify_count}

    # Meta-query: answer directly from this conversation's profile.
    if _META_RE.search(last_user):
        profile = w.get("memory_context") or ""
        answer = ("Here's what I've learned about your preferences in *this* conversation:\n\n"
                  + profile) if profile and profile != "(empty profile)" else (
                  "I don't have any stored preferences for you yet in this conversation — "
                  "tell me about your interests and I'll remember them.")
        return _step(base, lines + ["> - 🗣️ **Dialog Agent** · answered memory query"],
                     {**carry, "phase": "meta"}, answer=answer)

    if not state.get("profile_complete"):
        w2 = dict(w)
        w2["profile_turns_done"] = state.get("profile_turns_done", 0) + 1
        w2 = dialog_ask_node(w2)
        if w2.get("stage") == "PROFILE_DONE":
            return _step(base, lines + ["> - 🗺️ **Orchestrator** · profile complete → retrieval"],
                         {**carry, "phase": "plan", "profile_complete": True,
                          "profile_turns_done": w2.get("profile_turns_done"),
                          "kg_results": [], "research_evidence": [], "n_research": 0,
                          "n_refine": 0, "kg_ingested": False, "route_trace": []})
        asked_clarification = bool(w.get("needs_clarification"))
        return _step(base, lines + ["> - 🗣️ **Dialog Agent** · asked "
                     + ("clarification" if asked_clarification else "next question")],
                     {**carry, "phase": "ask", "profile_complete": False,
                      "clarify_count": clarify_count + (1 if asked_clarification else 0),
                      "profile_turns_done": state.get("profile_turns_done", 0) + 1},
                     answer=w2.get("last_question", "Tell me more about your interests?"))

    # Already profiled → new message is fresh context; go straight to retrieval.
    return _step(base, lines + ["> - 🗺️ **Orchestrator** · new request → retrieval"],
                 {**carry, "phase": "plan", "kg_results": [], "research_evidence": [],
                  "n_research": 0, "n_refine": 0, "kg_ingested": False, "route_trace": []})


def plan_node(state: ChatState) -> dict:
    w = plan_queries_node({"memory_context": state.get("memory_context", "")})
    return _step(state, [f"> - 🗺️ **Orchestrator** · planned {len(w['pending_queries'])} KG queries"],
                 {"pending_queries": w["pending_queries"], "kg_results": [], "stage": "PLANNED"})


def hdqa_node(state: ChatState) -> dict:
    w = _kg()["hdqa"]({
        "pending_queries": list(state.get("pending_queries", [])),
        "kg_results": list(state.get("kg_results", [])),
        "refined_query": state.get("refined_query"),
        "stage": state.get("stage"),
        "n_refine": state.get("n_refine", 0),
        "memory_context": state.get("memory_context", ""),
    })
    n_before = len(state.get("kg_results", []))
    new = w["kg_results"][n_before:] or [{}]
    lines = [f"> - 🔎 **HDQA** ({len(new)} queries in parallel)"] if len(new) > 1 else []
    lines += [f"> - 🔎 **HDQA** · \"{r.get('query', '')[:50]}\" → {len(r.get('papers', []))} papers"
              for r in new]
    return _step(state,
                 lines,
                 {"pending_queries": w["pending_queries"], "kg_results": w["kg_results"],
                  "current_query": w.get("current_query"), "n_refine": w.get("n_refine", 0),
                  "stage": "KG_DONE"})


def revise_node(state: ChatState) -> dict:
    w = revisor_node({
        "conditioned_query": state.get("memory_context", ""),
        "memory_context": state.get("memory_context", ""),
        "kg_results": state.get("kg_results", []),
        "research_evidence": state.get("research_evidence", []),
    })
    rev = w["revisor"]
    passed = revisor_pass(rev)
    verdict = "PASS" if passed else rev.get("refine_target", "?")
    return _step(state,
                 [f"> - ✅ **Revisor** · faith={rev.get('faithfulness')} rel={rev.get('relevance')}"
                  f" cov={rev.get('coverage')} → {verdict}"],
                 {"revisor": rev, "revisor_pass": passed, "refined_query": w.get("refined_query"),
                  "stage": "REVISED"})


def research_node_w(state: ChatState) -> dict:
    w = _kg()["research"]({
        "refined_query": state.get("refined_query"),
        "current_query": state.get("current_query"),
        "memory_context": state.get("memory_context", ""),
        "research_evidence": list(state.get("research_evidence", [])),
        "kg_results": list(state.get("kg_results", [])),
        "n_research": state.get("n_research", 0),
    })
    rep = w.get("ingestion_report", {})
    src = "OpenAlex" if rep.get("source") == "openalex" else "web"
    line = (f"> - 🌐 **Research Agent** · {src}: +{rep.get('ingested', 0)} works → KG, "
            f"{len(w['research_evidence'])} evidence items")
    return _step(state, [line],
                 {"research_evidence": w["research_evidence"], "n_research": w["n_research"],
                  "kg_results": w.get("kg_results", state.get("kg_results", [])),
                  "kg_ingested": w.get("kg_ingested", state.get("kg_ingested", False)),
                  "ingestion_report": rep or state.get("ingestion_report", {})})


def ingest_node(state: ChatState) -> dict:
    w = _kg()["ingest"]({
        "research_evidence": state.get("research_evidence", []),
        "revisor": state.get("revisor", {}),
    })
    rep = w.get("ingestion_report", {})
    return _step(state, [f"> - 📥 **KG Ingestion** · +{rep.get('ingested', 0)} works → persistent KG"],
                 {"ingestion_report": rep, "kg_ingested": True})


def present_node(state: ChatState) -> dict:
    w = dialog_present_node({
        "memory_context": state.get("memory_context", ""),
        "kg_results": state.get("kg_results", []),
        "research_evidence": state.get("research_evidence", []),
        "revisor": state.get("revisor", {}),
        "revisor_pass": state.get("revisor_pass"),
    })
    return _step(state, ["> - 🗣️ **Dialog Agent** · composed recommendation"],
                 {"stage": "PRESENTED"}, answer=w.get("final_response", "(no recommendation)"))


# --- routers -----------------------------------------------------------------

def _after_dialog(state: ChatState) -> str:
    return "plan" if state.get("phase") == "plan" else END


def _after_hdqa(state: ChatState) -> str:
    return "hdqa" if state.get("pending_queries") else "revise"


def _after_revise(state: ChatState) -> str:
    if not state.get("revisor_pass"):
        target = state.get("revisor", {}).get("refine_target", "none")
        n_refine = state.get("n_refine", 0)
        # Prefer one more KG refinement while budget remains.
        if target == "hdqa" and n_refine < MAX_REFINE and state.get("refined_query"):
            return "hdqa_refine"
        # Escalate to the open web when the Revisor asks for it, OR as the
        # last-resort fallback once KG refinement is exhausted but the answer
        # still isn't good enough — this is what research is for.
        if state.get("n_research", 0) < MAX_RESEARCH and (
            target == "research" or n_refine >= MAX_REFINE
        ):
            return "research"
    if state.get("research_evidence") and not state.get("kg_ingested"):
        return "ingest"
    return "present"


def _hdqa_refine_entry(state: ChatState) -> dict:
    # Mark stage so the HDQA node consumes refine budget and runs the
    # refined_query. Do NOT also queue it in pending_queries — the refine
    # branch reads refined_query directly, and a queued copy caused the
    # refined retrieval to execute twice (router saw non-empty pending).
    return {"stage": "REVISED", "pending_queries": []}


def build_chat_graph():
    g = StateGraph(ChatState)
    g.add_node("dialog_memory", dialog_memory)
    g.add_node("plan", plan_node)
    g.add_node("hdqa", hdqa_node)
    g.add_node("hdqa_refine", _hdqa_refine_entry)
    g.add_node("revise", revise_node)
    g.add_node("research", research_node_w)
    g.add_node("ingest", ingest_node)
    g.add_node("present", present_node)

    g.add_edge(START, "dialog_memory")
    g.add_conditional_edges("dialog_memory", _after_dialog, {"plan": "plan", END: END})
    g.add_edge("plan", "hdqa")
    g.add_conditional_edges("hdqa", _after_hdqa, {"hdqa": "hdqa", "revise": "revise"})
    g.add_conditional_edges("revise", _after_revise,
                            {"hdqa_refine": "hdqa_refine", "research": "research",
                             "ingest": "ingest", "present": "present"})
    g.add_edge("hdqa_refine", "hdqa")
    g.add_edge("research", "revise")
    g.add_edge("ingest", "present")
    g.add_edge("present", END)
    return g.compile()


graph = build_chat_graph()
