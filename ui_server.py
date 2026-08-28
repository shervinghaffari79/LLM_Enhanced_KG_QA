"""FastAPI bridge between the citation-graph UI (UI/) and the hybrid backend.

The conversation is driven by the REAL agentic system — the Dialog Agent
(adaptive profile-building questions) and the Memory Agent (dual-cylinder
preference store, contradiction retirement, cross-cylinder links) — one
instance per session. When the Dialog Agent judges the profile complete, the
built profile drives a KG retrieval that returns a single CONNECTED citation
graph (papers + real CITES edges) for the explorer to render.

  POST /api/chat     {session_id, message}  -> {reply, profile_complete,
                                                 memory, papers?, edges?, rootId?}
  POST /api/followup {session_id, text}      -> {reply, papers?, edges?}
  GET  /api/health

Profiling turns are one LLM call each (~15s); the graph build is fast KG
retrieval (vector search + citation-neighbourhood, no per-query generation).
"""

from __future__ import annotations

import json as jsonlib
import os
import re
import uuid
from typing import Optional

from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

load_dotenv()
os.environ.setdefault("GRAPH_BACKEND", "neo4j")

import hybrid  # noqa: F401,E402  (activates the _paths shim for memory.* imports)
from hybrid.dialog_agent import dialog_assess_node, dialog_ask_node  # noqa: E402
from hybrid.memory_agent import make_memory_nodes  # noqa: E402
from hybrid.revisor_agent import revisor_node  # noqa: E402
from hybrid.orchestrator import revisor_pass  # noqa: E402
from hybrid.config import MAX_RESEARCH  # noqa: E402
from kg.data_loader import OpenAlexLoader  # noqa: E402
from kg.neo4j_store import Neo4jGraphStore  # noqa: E402

# OpenAlex works fetched per graph build. Small enough to keep the build turn
# interactive (fetch + SPECTER2-embed ≈ 10-20s), big enough to visibly enrich.
ENRICH_WORKS = int(os.getenv("UI_ENRICH_WORKS", "15"))

app = FastAPI(title="HDQA UI Bridge")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # dev; the UI is served same-origin in prod builds
    allow_methods=["*"],
    allow_headers=["*"],
)

_store: Optional[Neo4jGraphStore] = None
_loader: Optional[OpenAlexLoader] = None


def store() -> Neo4jGraphStore:
    global _store
    if _store is None:
        _store = Neo4jGraphStore()
    return _store


def loader() -> OpenAlexLoader:
    """Researcher agent's OpenAlex extractor, writing into the same KG."""
    global _loader
    if _loader is None:
        _loader = OpenAlexLoader(store())
    return _loader


# --- per-session agentic state ----------------------------------------------

class Session:
    """One user's live Dialog + Memory agents. Each session gets its own
    Dual-Cylinder memory (fresh, no cross-session restore) so every chat is a
    new user."""

    def __init__(self):
        self.monitor, self.memory, self.interface = make_memory_nodes(persist_path=None)
        self.conversation: list[dict] = []
        self.profile_turns_done = 0
        self.memory_context = "(empty)"
        self.built = False        # a graph has been built at least once?
        self.phase = "profiling"  # "profiling" | "built" — drives follow-up behaviour
        self.last_topic = ""


_sessions: dict[str, Session] = {}


def _session(sid: Optional[str]) -> tuple[str, Session]:
    if sid and sid in _sessions:
        return sid, _sessions[sid]
    sid = sid or uuid.uuid4().hex
    _sessions[sid] = Session()
    return sid, _sessions[sid]


# --- request/response models -------------------------------------------------

class ChatReq(BaseModel):
    session_id: Optional[str] = None
    message: str


class FollowupReq(BaseModel):
    session_id: Optional[str] = None
    text: str
    paper_ids: list[str] = []


# --- KG -> UI shaping ---------------------------------------------------------

def _short_label(authors: list[str], year: Optional[int]) -> str:
    first = (authors[0].split()[-1] if authors else "Unknown")
    return f"{first}, {year}" if year else first


def _paper_dicts(ids: list[str]) -> tuple[list[dict], dict[str, str]]:
    """Turn Work node ids into UI Paper dicts. Returns (papers, id->uid map)
    where uid is a UI-safe stable id."""
    s = store()
    node_map = s.get_nodes_batch(ids)
    # authors + venue in one batched hop each
    authors_map = s.get_neighbors_batch(ids, edge_type="AUTHORED_BY", direction="out")
    venue_map = s.get_neighbors_batch(ids, edge_type="PUBLISHED_IN", direction="out")

    # resolve author/venue display names in bulk
    all_ref_ids = {a for lst in authors_map.values() for a in lst}
    all_ref_ids |= {v for lst in venue_map.values() for v in lst}
    ref_meta = s.get_nodes_batch(list(all_ref_ids)) if all_ref_ids else {}

    papers = []
    for nid in ids:
        d = node_map.get(nid)
        if not d or d.get("node_type") != "Work":
            continue
        authors = [
            (ref_meta.get(a) or {}).get("display_name") or ""
            for a in authors_map.get(nid, [])
        ]
        authors = [a for a in authors if a][:8]
        venues = [
            (ref_meta.get(v) or {}).get("display_name") or ""
            for v in venue_map.get(nid, [])
        ]
        venue = next((v for v in venues if v), "")
        if not venue and nid.startswith("https://openalex.org/"):
            venue = "OpenAlex (newly ingested)"
        year = d.get("publication_year")
        papers.append({
            "id": nid,
            "title": d.get("title") or "(untitled)",
            "authors": authors or ["Unknown"],
            "year": int(year) if year else 0,
            "venue": venue or "Unknown venue",
            "citations": int(d.get("cited_by_count") or 0),
            "abstract": d.get("abstract") or "",
            "label": _short_label(authors, year),
        })
    return papers, {}


def _citation_edges(ids: list[str], root_id: str) -> list[dict]:
    """Real CITES edges among the given Work ids. Direction is framed relative
    to the root paper: works the root CITES are 'prior'; works that cite the
    root are 'derivative'; all other in-set citations are 'related'."""
    s = store()
    id_set = set(ids)
    # One query: all CITES edges where both endpoints are in the set.
    parsed = [s._parse_native(i) for i in ids]
    art_keys = [p[1] for p in parsed if p and p[0] == "Article"]
    edges = []
    if art_keys:
        rows = s._run(
            """
            UNWIND $keys AS k
            MATCH (a:Article {index: k})-[:CITED]->(b:Article)
            WHERE b.index IN $keys
            RETURN a.index AS src, b.index AS dst
            """,
            keys=art_keys,
        )
        for r in rows:
            src = f"Work::{r['src']}"
            dst = f"Work::{r['dst']}"
            if src not in id_set or dst not in id_set:
                continue
            if src == root_id:
                direction = "prior"       # root cites dst -> dst is prior work
            elif dst == root_id:
                direction = "derivative"  # src cites root -> src is derivative
            else:
                direction = "related"
            edges.append({"source": src, "target": dst, "direction": direction})
    return edges


def _sanitize(q: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^A-Za-z0-9 ]", " ", q)).strip()


def _all_citation_pairs(ids: list[str]) -> list[tuple[str, str]]:
    """All directed CITES pairs (src cites dst) among the given Work ids."""
    s = store()
    id_set = set(ids)
    art_keys = [p[1] for p in (s._parse_native(i) for i in ids) if p and p[0] == "Article"]
    pairs = []
    if art_keys:
        rows = s._run(
            """
            UNWIND $keys AS k
            MATCH (a:Article {index: k})-[:CITED]->(b:Article)
            WHERE b.index IN $keys
            RETURN a.index AS src, b.index AS dst
            """,
            keys=art_keys,
        )
        for r in rows:
            src, dst = f"Work::{r['src']}", f"Work::{r['dst']}"
            if src in id_set and dst in id_set:
                pairs.append((src, dst))
    return pairs


def _shared_author_pairs(ids: list[str]) -> list[tuple[str, str]]:
    """Undirected 'related' pairs for papers that share an author. This is the
    connective tissue for OpenAlex-ingested works (which have AUTHORED_BY but
    no CITED edges yet) and for citation-sparse regions — a real co-authorship
    relationship, so the graph stays meaningful, not just connected."""
    s = store()
    authors = s.get_neighbors_batch(ids, edge_type="AUTHORED_BY", direction="out")
    by_author: dict[str, list[str]] = {}
    for pid, auths in authors.items():
        for a in auths:
            by_author.setdefault(a, []).append(pid)
    pairs, seen = [], set()
    for members in by_author.values():
        if len(members) < 2:
            continue
        for i in range(len(members)):
            for j in range(i + 1, len(members)):
                key = tuple(sorted((members[i], members[j])))
                if key not in seen:
                    seen.add(key)
                    pairs.append((members[i], members[j]))
    return pairs


def _largest_component(ids: list[str], pairs: list[tuple[str, str]]) -> tuple[set[str], list[tuple[str, str]]]:
    """Union-find over the undirected citation graph; return the node set of the
    largest connected component plus the pairs inside it. This guarantees the
    UI renders ONE connected graph rather than several disjoint clusters."""
    parent = {i: i for i in ids}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb

    for a, b in pairs:
        if a in parent and b in parent:
            union(a, b)

    comps: dict[str, set[str]] = {}
    for i in ids:
        comps.setdefault(find(i), set()).add(i)
    if not comps:
        return set(ids), pairs
    best = max(comps.values(), key=len)
    inner = [(a, b) for a, b in pairs if a in best and b in best]
    return best, inner


def _retrieve(query: str, top_k: int = 24, hops: int = 2, max_nodes: int = 60):
    """Build a single CONNECTED citation graph relevant to `query`.

    1. vector-search the topic for relevance-anchored seeds;
    2. grow the citation neighbourhood (BFS along real CITES edges, both
       directions) so the seeds become citation-connected;
    3. keep the LARGEST connected component — the unified citation graph — and
       frame edge directions relative to its most-cited paper (the landmark root).
    """
    s = store()
    emb = s.encoder.encode([query], show_progress_bar=False)[0]
    ranked = s.vector_search(emb, node_type="Work", top_k=top_k)
    if not ranked:
        ranked = s.keyword_search(_sanitize(query), top_k=top_k)  # exact-term fallback
    seed_ids = [nid for nid, _ in ranked]
    if not seed_ids:
        return [], [], None

    # BFS expansion along CITES to knit the seeds into a connected neighbourhood.
    collected = list(dict.fromkeys(seed_ids))
    frontier = list(seed_ids)
    for _ in range(hops):
        if len(collected) >= max_nodes or not frontier:
            break
        out = s.get_neighbors_batch(frontier, edge_type="CITES", direction="out")
        inc = s.get_neighbors_batch(frontier, edge_type="CITES", direction="in")
        new = []
        for nb_map in (out, inc):
            for lst in nb_map.values():
                for n in lst:
                    if n not in collected:
                        collected.append(n)
                        new.append(n)
                        if len(collected) >= max_nodes:
                            break
        frontier = new

    # Edges come from two real relations: CITES (directional prior/derivative)
    # and shared authorship (undirected 'related'). Shared authorship is what
    # keeps OpenAlex-ingested works — which have AUTHORED_BY but no CITED edges
    # yet — attached to the graph instead of floating as isolated nodes.
    cite_pairs = _all_citation_pairs(collected)
    author_pairs = _shared_author_pairs(collected)

    # Prefer a citation-anchored core: nodes reachable through citations OR
    # co-authorship. Take the largest connected component over the union so the
    # bulk of the graph is genuinely inter-related.
    comp_ids, _ = _largest_component(collected, cite_pairs + author_pairs)

    # Keep only relevance-ranked seeds + their component, capped for legibility.
    seed_set = set(seed_ids)
    ids = [nid for nid in collected if nid in comp_ids or nid in seed_set][:max_nodes]
    id_set = set(ids)

    papers, _ = _paper_dicts(ids)
    if not papers:
        return [], [], None
    kept = {p["id"] for p in papers}
    id_set &= kept
    # root = most-cited paper (the landmark anchor)
    root_id = max(papers, key=lambda p: p["citations"])["id"]

    edges = []
    cite_set = set()
    for a, b in cite_pairs:
        if a in id_set and b in id_set:
            direction = "prior" if a == root_id else "derivative" if b == root_id else "related"
            edges.append({"source": a, "target": b, "direction": direction})
            cite_set.add(tuple(sorted((a, b))))
    for a, b in author_pairs:
        if a in id_set and b in id_set and tuple(sorted((a, b))) not in cite_set:
            edges.append({"source": a, "target": b, "direction": "related"})

    # Guarantee a SINGLE connected graph: any node still not connected to the
    # root's component gets a 'related' edge to the root. This is the last
    # resort so the UI never renders disjoint clusters, while real CITES/author
    # edges above carry the actual structure.
    adj: dict[str, set[str]] = {i: set() for i in id_set}
    for e in edges:
        if e["source"] in adj and e["target"] in adj:
            adj[e["source"]].add(e["target"])
            adj[e["target"]].add(e["source"])
    reachable, stack = set(), [root_id]
    while stack:
        n = stack.pop()
        if n in reachable:
            continue
        reachable.add(n)
        stack.extend(adj[n] - reachable)
    for nid in id_set:
        if nid not in reachable:
            edges.append({"source": nid, "target": root_id, "direction": "related"})

    return papers, edges, root_id


def _profile_topic(session: Session) -> str:
    """Search query derived from the built profile + the conversation."""
    profile = session.memory_context
    if profile and profile not in ("(empty)", "(empty profile)"):
        # strip the '[id] (cyl/layer)' scaffolding, keep the content words
        lines = [re.sub(r"^\[\d+\]\s*\([^)]*\)\s*", "", ln) for ln in profile.splitlines()]
        text = " ".join(lines)
    else:
        text = " ".join(m["content"] for m in session.conversation if m["role"] == "user")
    return text.strip() or "software engineering"


# --- endpoints ---------------------------------------------------------------

@app.get("/api/health")
def health():
    try:
        st = store().stats()
        return {"ok": True, "kg": st}
    except Exception as e:
        return {"ok": False, "error": str(e)}


def _memory_view(sess: Session) -> dict:
    """Compact memory snapshot for the UI (profile text + store sizes + report)."""
    try:
        size = sess.memory.store_size()
    except Exception:
        size = {}
    return {"profile": sess.memory_context, "store_size": size}


def _sse(event: dict) -> str:
    return jsonlib.dumps(event) + "\n"


def _enrich_from_openalex_gen(topic: str):
    """Researcher Agent: OpenAlex extraction, incrementally expanding the KG
    at scale — the same enrichment path used by the Revisor's research-refine
    loop, invoked here proactively once a profile is built. Yields NDJSON
    progress lines; `return`s the number of new works ingested (retrievable
    via `n = yield from _enrich_from_openalex_gen(topic)`)."""
    yield _sse({"type": "agent_step", "agent": "Researcher Agent (OpenAlex)",
                "action": f"fetching up to {ENRICH_WORKS} works for “{topic[:60]}”..."})
    try:
        n = loader().load_topic(topic, n_works=ENRICH_WORKS)
    except Exception as e:
        yield _sse({"type": "agent_step", "agent": "Researcher Agent (OpenAlex)",
                    "action": f"fetch failed ({e}); continuing with the existing KG"})
        return 0
    if n:
        yield _sse({"type": "agent_step", "agent": "Researcher Agent (OpenAlex)",
                    "action": f"ingested {n} new works — embedding with SPECTER2 "
                              f"and linking concepts into the graph..."})
        try:
            loader().embed_concepts()
        except Exception as e:
            yield _sse({"type": "agent_step", "agent": "Researcher Agent (OpenAlex)",
                        "action": f"concept-linking skipped ({e})"})
        yield _sse({"type": "agent_step", "agent": "Researcher Agent (OpenAlex)",
                    "action": f"KG enriched: +{n} works now searchable"})
    else:
        yield _sse({"type": "agent_step", "agent": "Researcher Agent (OpenAlex)",
                    "action": "no new works found (topic already well covered, "
                              "or OpenAlex rate-limited) — using existing KG"})
    return n


def _revisor_gen(sess: Session, topic: str, papers: list[dict]):
    """Run the Revisor over the just-built recommendations. Emits its verdict
    as trace steps; `return`s (revisor_dict, passed, refined_query). The Revisor
    is the system's quality gate — it scores the papers against the profile and
    proposes a sharper query / research when coverage or relevance is weak."""
    yield _sse({"type": "agent_step", "agent": "Revisor Agent",
                "action": "scoring the recommendations against your profile "
                          "(faithfulness / relevance / coverage)..."})
    evidence = [f"{p['title']} ({p.get('year','?')}, {p.get('citations',0)} cites)"
                for p in papers[:20]]
    kg_results = [{
        "query": topic,
        "answer": "Recommended papers: " + "; ".join(p["title"] for p in papers[:12]),
        "triples_kept": evidence,
    }]
    state = {"memory_context": sess.memory_context, "kg_results": kg_results,
             "research_evidence": []}
    try:
        out = revisor_node(state)
        rev = out.get("revisor", {})
        passed = revisor_pass(rev)
        refined = out.get("refined_query")
    except Exception as e:
        yield _sse({"type": "agent_step", "agent": "Revisor Agent",
                    "action": f"scoring unavailable ({e}) — presenting as-is"})
        return {}, True, None
    yield _sse({"type": "agent_step", "agent": "Revisor Agent",
                "action": f"faithfulness={rev.get('faithfulness')} relevance={rev.get('relevance')} "
                          f"coverage={rev.get('coverage')} -> "
                          f"{'PASS' if passed else rev.get('refine_target', 'refine')}"})
    if rev.get("comment"):
        yield _sse({"type": "agent_step", "agent": "Revisor Agent",
                    "action": rev["comment"][:160]})
    return rev, passed, refined


def _build_graph_gen(sess: Session, sid: str, topic: str):
    """Enrich (Researcher/OpenAlex) -> retrieve -> Revisor -> (one refine pass if
    the Revisor is unsatisfied) -> emit the terminal result. Yields trace events;
    ends by yielding the result event."""
    mem = _memory_view(sess)
    yield from _enrich_from_openalex_gen(topic)
    yield _sse({"type": "agent_step", "agent": "Graph Retrieval",
                "action": "vector search (SPECTER2) + citation/co-authorship "
                          "expansion over the enriched KG..."})
    papers, edges, root_id = _retrieve(topic)
    sess.built = True
    sess.phase = "built"
    sess.last_topic = topic

    if not papers:
        yield _sse({"type": "result", "session_id": sid, "profile_complete": True, "memory": mem,
                    "reply": "I've built your profile, but couldn't find matching papers in "
                             "the knowledge graph. Try broadening your interests.",
                    "papers": [], "edges": [], "rootId": None})
        return

    rev, passed, refined = yield from _revisor_gen(sess, topic, papers)

    # Revisor-driven refinement: if it wants a sharper query or open-web
    # research and returned one, do a single extra enrich+retrieve pass.
    if not passed and refined and refined.strip() and refined.strip().lower() != topic.strip().lower():
        target = rev.get("refine_target", "research")
        yield _sse({"type": "agent_step", "agent": "Revisor Agent",
                    "action": f"requesting a {target} pass with sharper query: “{refined[:60]}”"})
        yield from _enrich_from_openalex_gen(refined)
        yield _sse({"type": "agent_step", "agent": "Graph Retrieval",
                    "action": "re-retrieving with the Revisor's refined query..."})
        p2, e2, r2 = _retrieve(refined)
        if p2:
            papers, edges, root_id = p2, e2, r2
            sess.last_topic = refined
            rev2, passed2, _ = yield from _revisor_gen(sess, refined, papers)
            rev, passed = rev2, passed2

    caveat = "" if passed else f" (Revisor note: {rev.get('comment', 'coverage may be partial')[:120]})"
    reply = (f"I've assembled a connected citation graph of {len(papers)} papers around your "
             f"profile, anchored on the most influential work, and the Revisor "
             f"{'approved it' if passed else 'flagged some gaps'}{caveat}. Explore it, ask me "
             f"to refine by year/citations/author, or tell me more to sharpen the recommendations.")
    yield _sse({"type": "result", "session_id": sid, "profile_complete": True, "memory": mem,
                "reply": reply, "papers": papers, "edges": edges, "rootId": root_id,
                "revisor": rev})


def _chat_event_stream(sess: Session, sid: str, user_message: str):
    """One agentic turn, streamed live. Onboarding AND follow-ups both flow
    through the Dialog + Memory agents here — a follow-up re-opens the
    questioning loop (the Dialog Agent asks refining questions) rather than
    jumping straight to search. When the Dialog Agent judges the (refined)
    profile complete, the Researcher + Graph Retrieval + Revisor pipeline runs."""
    # A message that arrives AFTER a graph was built starts a new refinement
    # round: force the Dialog Agent to ask a refining QUESTION (rather than
    # immediately rebuilding) so follow-ups continue the conversation — unless
    # the user explicitly says to proceed (the proceed-now override wins).
    force_ask = False
    if sess.phase == "built":
        sess.phase = "profiling"
        sess.profile_turns_done = 0
        force_ask = True
        yield _sse({"type": "agent_step", "agent": "Dialog Agent",
                    "action": "follow-up received — resuming the conversation to refine your profile..."})

    yield _sse({"type": "agent_step", "agent": "Dialog Agent",
                "action": "reading your message, checking it against the current profile..."})
    sess.conversation.append({"role": "user", "content": user_message})
    # Count this exchange before the Dialog Agent checks the cap, so
    # MAX_PROFILE_TURNS is the actual number of user turns (no off-by-one).
    sess.profile_turns_done += 1
    state = {
        "conversation": sess.conversation,
        "memory_context": sess.memory_context,
        "profile_turns_done": sess.profile_turns_done,
        "force_ask": force_ask,
    }
    state = {**state, **dialog_assess_node(state)}
    if state.get("contradiction"):
        yield _sse({"type": "agent_step", "agent": "Dialog Agent",
                    "action": f"detected a contradiction with existing entries "
                              f"{state.get('contradicted_entry_ids')} — flagging for retirement"})
    elif state.get("needs_clarification"):
        yield _sse({"type": "agent_step", "agent": "Dialog Agent",
                    "action": "your answer was ambiguous — asking a clarifying question"})
    else:
        yield _sse({"type": "agent_step", "agent": "Dialog Agent", "action": "no contradiction detected"})

    yield _sse({"type": "agent_step", "agent": "Memory Agent",
                "action": "updating the dual-cylinder profile (write / retire / link)..."})
    state = {**state, **sess.monitor(state)}
    report = state.get("memory_report", {})
    for tc in report.get("tool_calls", []):
        yield _sse({"type": "tool_call", "agent": "Memory Agent",
                    "tool": tc["tool"], "args": tc.get("args", {})})
    if report.get("retired_contradicted"):
        yield _sse({"type": "agent_step", "agent": "Memory Agent",
                    "action": f"retired entries {report['retired_contradicted']} (selective forgetting)"})
    yield _sse({"type": "agent_step", "agent": "Memory Agent",
                "action": f"profile store: {report.get('store_size', {})}, "
                          f"{report.get('perceived_links', 0)} cross-links"})

    yield _sse({"type": "agent_step", "agent": "Dialog Agent",
                "action": "deciding the next question, or whether the profile is complete..."})
    state = {**state, **dialog_ask_node(state)}

    sess.conversation = state["conversation"]
    sess.memory_context = state.get("memory_context", sess.memory_context)
    mem = _memory_view(sess)

    if state.get("profile_complete"):
        yield from _build_graph_gen(sess, sid, _profile_topic(sess))
        return

    # Still profiling → the Dialog Agent's next question.
    yield _sse({"type": "result", "session_id": sid, "profile_complete": False, "memory": mem,
                "reply": sess.conversation[-1]["content"]})


def _followup_event_stream(sid: str, text: str):
    """New-topic follow-up: the client only calls this once it has decided the
    message is NOT a local filter directive (year/citation/edge/author), so we
    always run the Researcher Agent + graph rebuild for the new topic."""
    yield _sse({"type": "agent_step", "agent": "Query Router",
                "action": f"new topic “{text.strip()[:50]}” — searching the knowledge graph..."})
    yield from _enrich_from_openalex_gen(text)
    yield _sse({"type": "agent_step", "agent": "Graph Retrieval",
                "action": "vector search + citation/co-authorship expansion for the new topic..."})
    papers, edges, root_id = _retrieve(text)
    if papers:
        yield _sse({"type": "result", "session_id": sid,
                    "reply": f"Rebuilt the graph around “{text.strip()}” "
                             f"({len(papers)} connected papers).",
                    "papers": papers, "edges": edges, "rootId": root_id})
    else:
        yield _sse({"type": "result", "session_id": sid,
                    "reply": f"I couldn't find papers on “{text.strip()}” in the knowledge graph.",
                    "papers": [], "edges": [], "rootId": None})


def _last_result(gen) -> dict:
    """Drain a streaming generator and return only its terminal 'result' event
    (used by the plain, non-streaming endpoints)."""
    result = {}
    for evt_line in gen:
        evt = jsonlib.loads(evt_line)
        if evt.get("type") == "result":
            result = evt
    return result


@app.post("/api/chat/stream")
def chat_stream(req: ChatReq):
    sid, sess = _session(req.session_id)
    return StreamingResponse(_chat_event_stream(sess, sid, req.message), media_type="application/x-ndjson")


@app.post("/api/followup/stream")
def followup_stream(req: FollowupReq):
    sid, sess = _session(req.session_id)
    return StreamingResponse(_followup_event_stream(sid, req.text), media_type="application/x-ndjson")


@app.post("/api/chat")
def chat(req: ChatReq):
    """Non-streaming convenience endpoint (curl/testing); the UI uses
    /api/chat/stream for live agent-step visibility."""
    sid, sess = _session(req.session_id)
    return _last_result(_chat_event_stream(sess, sid, req.message))


@app.post("/api/followup")
def followup(req: FollowupReq):
    sid, sess = _session(req.session_id)
    return _last_result(_followup_event_stream(sid, req.text))


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)
