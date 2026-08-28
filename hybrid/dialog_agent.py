"""Dialog Agent (user-facing only, read-only memory).

Two spokes:
  dialog_ask     — drives the multi-turn profile-building conversation. Each turn
                   it reads the current profile (memory) and asks the next question,
                   or signals the profile is complete. Never writes memory itself.
  dialog_present — final composition: presents the verified, KG-grounded
                   recommendations (+ web fallback, + revisor caveat) to the user.
"""

from __future__ import annotations

import re

from hybrid.config import MAX_PROFILE_TURNS
from hybrid.llm import get_llm
from hybrid.schemas import DialogAssessment, ProfileTurn
from hybrid.state import HybridState

# Deterministic (not LLM-judged) detector for an explicit "stop asking,
# proceed now" signal — a user directive like this must win outright, even
# over an LLM misjudging it as ambiguous or wanting one more clarification.
_PROCEED_NOW = re.compile(
    r"that'?s (it|everything|all)\b|go ahead\b|just recommend\b|i'?m done\b|"
    r"build (my |the )?recommendations\b|proceed( now)?\b|no more questions\b|"
    r"stop asking\b|that should be enough\b|that'?s enough\b",
    re.IGNORECASE,
)

_ASSESS_SYSTEM = (
    "You are the Dialog Agent. Read the user's LATEST answer against the current "
    "PROFILE (each entry shown as '[id] (cylinder/layer) content').\n"
    "1. CONTRADICTION: judge SEMANTICALLY (not by keywords) whether the latest "
    "answer reverses or is incompatible with any existing entry — e.g. the user "
    "now wants what they earlier rejected, dropped a stated interest, or changed a "
    "constraint. If so set contradiction=true and list the contradicted [id]s in "
    "contradicted_entry_ids. Only flag genuine reversals, not mere new topics.\n"
    "2. AMBIGUITY: if the answer has an unresolved reference ('it', 'that one', "
    "'the same') or is too vague to act on, set needs_clarification=true and put a "
    "disambiguation question in clarifying_question."
)

_ASK_SYSTEM = (
    "You are the Dialog Agent building the user's research profile through a short "
    "conversation. Given the PROFILE MEMORY (a connected subgraph of what's known) "
    "and the conversation, ask ONE focused follow-up filling the biggest remaining "
    "gap among: (a) research area/topic, (b) preferred methods or venues, (c) things "
    "to avoid, (d) constraints like recency or paper type. Use the linked/related "
    "entries in memory to make the question contextually relevant. Set "
    "profile_complete=true once you could confidently recommend papers.\n\n"
    "OVERRIDE: if the user's LATEST message explicitly asks you to stop asking and "
    "proceed (e.g. 'that's everything', 'go ahead', 'just recommend something', "
    "'I'm done', 'build my recommendations now'), you MUST set profile_complete=true "
    "immediately and skip further questions — respect their explicit signal over your "
    "own sense of completeness, even if facets remain unexplored."
)

_PRESENT_SYSTEM = (
    "You are the user-facing voice of a scholarly recommendation system. Present "
    "the final recommendations from the VERIFIED KG-GROUNDED ANSWERS, tailored to "
    "the user's PROFILE. Keep every citation. Apply preferences to ordering/tone, "
    "avoid anything in the dispreferences, surface the REVISOR CAVEAT if present, "
    "and never add claims beyond the verified answers. Cite web evidence by URL."
)


def dialog_assess_node(state: HybridState) -> HybridState:
    """Dialog Agent: semantically assess the latest answer vs memory — detect
    contradiction (LLM, no keywords) and ambiguity. Runs before the Memory Agent,
    which executes any retirement the contradiction implies."""
    last_user = next(
        (m["content"] for m in reversed(state.get("conversation", [])) if m["role"] == "user"), ""
    )
    profile = state.get("memory_context", "(empty)")
    if not last_user or profile in ("", "(empty profile)", "(empty)"):
        # Nothing to contradict/disambiguate against yet.
        return {**state, "contradiction": False, "contradicted_entry_ids": [],
                "needs_clarification": False, "clarifying_question": None, "stage": "ASSESSED"}
    a: DialogAssessment = (
        get_llm("low")
        .with_structured_output(DialogAssessment)
        .invoke([("system", _ASSESS_SYSTEM),
                 ("user", f"CURRENT PROFILE:\n{profile}\n\nLATEST ANSWER:\n{last_user}")])
    )
    return {
        **state,
        "contradiction": a.contradiction,
        "contradicted_entry_ids": a.contradicted_entry_ids,
        "needs_clarification": a.needs_clarification,
        "clarifying_question": a.clarifying_question,
        "stage": "ASSESSED",
    }


def dialog_ask_node(state: HybridState) -> HybridState:
    turns = state.get("profile_turns_done", 0)
    conversation = list(state.get("conversation", []))

    # Hard cap: force completion so the profile loop always terminates.
    if turns >= MAX_PROFILE_TURNS:
        return {**state, "profile_complete": True, "stage": "PROFILE_DONE"}

    # Deterministic override: an explicit "stop asking, proceed now" from the
    # user must win outright — including over a (possibly wrong) ambiguity
    # flag from dialog_assess_node, which otherwise short-circuits straight to
    # another question below and never even considers completion.
    last_user = next((m["content"] for m in reversed(conversation) if m["role"] == "user"), "")
    if turns >= 1 and _PROCEED_NOW.search(last_user or ""):
        return {**state, "profile_complete": True, "needs_clarification": False, "stage": "PROFILE_DONE"}

    # force_ask: the caller (e.g. a post-recommendation follow-up round) wants
    # the Dialog Agent to engage with a refining QUESTION rather than
    # immediately rebuilding — unless the user explicitly asked to proceed
    # (handled just above). Ask one focused question and stay in the loop.
    if state.get("force_ask"):
        convo_text = "\n".join(f"{m['role']}: {m['content']}" for m in conversation) or "(no turns yet)"
        parsed: ProfileTurn = (
            get_llm("low")
            .with_structured_output(ProfileTurn)
            .invoke([("system", _ASK_SYSTEM),
                     ("user", f"PROFILE MEMORY:\n{state.get('memory_context', '(empty)')}\n\n"
                              f"CONVERSATION SO FAR:\n{convo_text}\n\n"
                              f"The user just added new information after an earlier set of "
                              f"recommendations. Ask ONE focused question to refine or extend "
                              f"their profile. Do NOT mark the profile complete.")])
        )
        conversation.append({"role": "assistant", "content": parsed.question})
        return {**state, "conversation": conversation, "last_question": parsed.question,
                "needs_clarification": False, "profile_complete": False, "stage": "ASKED"}

    # If the assessment flagged ambiguity, ask its disambiguation question directly.
    if state.get("needs_clarification") and state.get("clarifying_question"):
        conversation.append({"role": "assistant", "content": state["clarifying_question"]})
        return {**state, "conversation": conversation, "last_question": state["clarifying_question"],
                "needs_clarification": False, "profile_complete": False, "stage": "ASKED"}

    convo_text = "\n".join(f"{m['role']}: {m['content']}" for m in conversation) or "(no turns yet)"
    parsed: ProfileTurn = (
        get_llm("low")
        .with_structured_output(ProfileTurn)
        .invoke(
            [
                ("system", _ASK_SYSTEM),
                ("user", f"PROFILE MEMORY:\n{state.get('memory_context', '(empty)')}\n\n"
                         f"CONVERSATION SO FAR:\n{convo_text}"),
            ]
        )
    )
    if parsed.profile_complete and turns >= 1:
        return {**state, "profile_complete": True, "stage": "PROFILE_DONE"}

    conversation.append({"role": "assistant", "content": parsed.question})
    return {
        **state,
        "conversation": conversation,
        "last_question": parsed.question,
        "profile_complete": False,
        "stage": "ASKED",
    }


def dialog_present_node(state: HybridState) -> HybridState:
    answers = "\n\n".join(
        f"[Query: {r['query']}]\n{r['answer']}" for r in state.get("kg_results", [])
    ) or "(no KG answers)"
    web = state.get("research_evidence") or []
    web_block = "\n".join(f"- {e['claim']} ({e['source']})" for e in web[:5])
    rev = state.get("revisor", {})
    caveat = "" if state.get("revisor_pass") else f"\nREVISOR CAVEAT: {rev.get('comment', '')}"
    prompt = (
        f"USER PROFILE:\n{state.get('memory_context', '(empty)')}\n\n"
        f"VERIFIED KG-GROUNDED ANSWERS:\n{answers}\n\n"
        + (f"WEB EVIDENCE (fallback):\n{web_block}\n" if web_block else "")
        + caveat
    )
    # stream=True: the final answer streams token-by-token to agent-chat-ui
    # (internal structured/tool calls stay non-streaming so they don't leak).
    reply = get_llm("medium", stream=True).invoke([("system", _PRESENT_SYSTEM), ("user", prompt)])
    # Responses API returns content as a list of blocks; flatten to text.
    content = reply.content
    if not isinstance(content, str):
        content = "".join(
            b.get("text", "") for b in content if isinstance(b, dict)
        ) or str(content)
    return {**state, "final_response": content, "stage": "PRESENTED"}
