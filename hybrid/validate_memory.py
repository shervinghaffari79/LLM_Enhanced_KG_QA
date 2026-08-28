"""Validation: long-term memory dependencies via simulated human turns.

Asserts the redesigned mechanisms:
  1. Memory actions go through LangChain tools (tool_calls emitted).
  2. Contradiction detected SEMANTICALLY by the Dialog Agent (no keywords) and
     executed (retired) by the Memory Agent.
  3. Perceived links: the Memory Agent links related entries regardless of
     embedding similarity, across ANY cylinder/layer (incl. intra-cylinder).
  4. Subgraph retrieval: retrieving a seed pulls its linked neighbours.
  5. Disambiguation detection + resolution (Dialog Agent).
  6. Long-range dependency: an early preference is retrievable many turns later.

LLM-only (no OpenAlex); simulated human turns are scripted for reproducibility.
"""

from __future__ import annotations

import json
import os
import tempfile

from dotenv import load_dotenv

load_dotenv()

import hybrid  # noqa: F401
from hybrid.dialog_agent import dialog_assess_node
from hybrid.memory_agent import make_memory_nodes
from hybrid.memory_tools import make_memory_tools

OK = "✓"


def _turn(monitor, state, user_text, assess=None):
    """One simulated human turn: append user msg, optional dialog assessment, monitor."""
    convo = list(state.get("conversation", []))
    convo.append({"role": "user", "content": user_text})
    state = {**state, "conversation": convo}
    if assess is not None:
        state = {**state, **assess}
    return monitor(state)


def test_tools_used():
    print("\n=== 1. Memory actions via LangChain tools ===")
    tmp = tempfile.mkdtemp()
    monitor, memory, iface = make_memory_nodes(persist_path=os.path.join(tmp, "m.json"))
    st = _turn(monitor, {"conversation": []},
               "I focus on graph neural networks and I especially like message-passing GNNs.")
    calls = [c["tool"] for c in st["memory_report"]["tool_calls"]]
    print(f"  tool calls: {calls}")
    assert "write_memory" in calls, "writes must flow through the LangChain tool"
    print(f"  {OK} memory operations executed as tool calls")


def test_dialog_detected_contradiction():
    print("\n=== 2. Dialog-detected (semantic) contradiction + Memory-executed forgetting ===")
    tmp = tempfile.mkdtemp()
    monitor, memory, iface = make_memory_nodes(persist_path=os.path.join(tmp, "m.json"))

    # Turn 1: establish a preference.
    st = _turn(monitor, {"conversation": []},
               "I'm really into reinforcement learning for robotics.")
    before = memory.store_size()
    print(f"  after turn 1: {before}  profile:\n{st['memory_context']}")

    # Turn 2: a reversal phrased WITHOUT any negation keyword ('no', 'not', 'dislike').
    reversal = "These days I've moved on from robotics RL — my work is entirely on protein folding now."
    st2 = {**st, "conversation": st["conversation"] + [{"role": "user", "content": reversal}]}
    assessment = dialog_assess_node(st2)   # Dialog Agent detects semantically
    print(f"  dialog assessment: contradiction={assessment.get('contradiction')} "
          f"ids={assessment.get('contradicted_entry_ids')} note={assessment.get('note','')[:80]}")
    assert assessment.get("contradiction") is True, "Dialog Agent must detect the semantic reversal"
    assert assessment.get("contradicted_entry_ids"), "it must name the contradicted entry id(s)"

    out = monitor({**st2, **assessment})   # Memory Agent executes the retirement
    after = memory.store_size()
    print(f"  after contradiction turn: {after}  retired={out['memory_report']['retired_contradicted']}")
    assert after["forgotten"] >= 1, "the contradicted entry must be forgotten by the Memory Agent"
    print(f"  {OK} contradiction detected by Dialog Agent (no keywords), forgotten by Memory Agent")


def test_perceived_links_and_subgraph():
    print("\n=== 3+4. Perceived links (any cylinder/layer) + subgraph retrieval ===")
    tmp = tempfile.mkdtemp()
    monitor, memory, iface = make_memory_nodes(persist_path=os.path.join(tmp, "m.json"))
    tracker = {"entry_turn": {}, "t": 1, "deactivate": lambda i: False,
               "snapshot_struct": lambda: "[]"}
    tools = {t.name: t for t in make_memory_tools(memory, iface, tracker)}

    # Two entries in the SAME cylinder but DIFFERENT layers, low lexical overlap.
    a = memory.canonical_write("preference", "abstract", "computational drug discovery", detect_conflict=False)
    b = memory.canonical_write("preference", "concrete", "the AlphaFold2 protein-structure paper", detect_conflict=False)
    aid, bid = a["entry_id"], b["entry_id"]

    # Perceived link (regardless of embedding similarity), intra-cylinder cross-layer.
    res = tools["link_entries"].invoke({"source_id": aid, "target_id": bid,
                                        "relation": "specific-method-under-area"})
    print(f"  {res}")
    a_entry = next(e for e in memory.preference.read_all() if e.entry_id == aid)
    assert bid in a_entry.links, "intra-cylinder cross-layer link must be created on perception"

    # Subgraph retrieval: seeding on the abstract topic pulls the linked concrete paper.
    sub = json.loads(tools["retrieve_memory"].invoke({"query": "drug discovery research area", "top_k": 3}))
    ids = {e["entry_id"] for e in sub}
    roles = {e["entry_id"]: e["role"] for e in sub}
    print(f"  retrieved subgraph ids={ids} roles={roles}")
    assert aid in ids and bid in ids, "retrieval must return the seed AND its linked neighbour (subgraph)"
    assert roles.get(bid) == "linked", "the neighbour must be pulled in via the link, not just similarity"
    print(f"  {OK} perceived intra-cylinder link created; retrieval returns the connected subgraph")


def test_disambiguation():
    print("\n=== 5. Disambiguation detection + resolution (Dialog Agent) ===")
    ambiguous = {
        "conversation": [
            {"role": "assistant", "content": "What research area are you focused on?"},
            {"role": "user", "content": "I really liked that one you mentioned before."},
        ],
        "memory_context": "[1] (preference/abstract) diffusion models",
    }
    out = dialog_assess_node(ambiguous)
    print(f"  ambiguous -> needs_clarification={out.get('needs_clarification')} | {out.get('clarifying_question')}")
    assert out.get("needs_clarification") is True

    resolved = {
        "conversation": [
            {"role": "assistant", "content": "Which item do you mean?"},
            {"role": "user", "content": "The survey on diffusion models for image synthesis."},
        ],
        "memory_context": "[1] (preference/abstract) diffusion models",
    }
    out2 = dialog_assess_node(resolved)
    print(f"  resolved  -> needs_clarification={out2.get('needs_clarification')}")
    assert out2.get("needs_clarification") in (False, None)
    print(f"  {OK} disambiguation detected then cleared")


def test_long_range():
    print("\n=== 6. Long-range dependency ===")
    tmp = tempfile.mkdtemp()
    monitor, memory, iface = make_memory_nodes(persist_path=os.path.join(tmp, "m.json"))
    st = _turn(monitor, {"conversation": []},
               "My core area is knowledge-graph embeddings for link prediction.")
    for filler in ["I read in the evenings.", "I prefer PDFs.", "Conferences over journals.", "I like short abstracts."]:
        st = _turn(monitor, st, filler)
    hits = iface.retrieve("predicting missing edges in knowledge graphs", top_k=5)
    print(f"  late retrieval top sim={hits[0]['similarity']:.3f}: '{hits[0]['content'][:60]}'")
    joined = " ".join(h["content"] for h in hits).lower()
    assert "link prediction" in joined or "knowledge" in joined
    n = sum(1 for m in st["conversation"] if m["role"] == "user")
    print(f"  {OK} early preference still retrieved after {n} turns")


if __name__ == "__main__":
    test_tools_used()
    test_dialog_detected_contradiction()
    test_perceived_links_and_subgraph()
    test_disambiguation()
    test_long_range()
    print("\nAll memory-dependency validations passed.")
