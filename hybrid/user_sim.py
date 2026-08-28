"""Simulated user (LLM persona).

Automates the profile-building conversation for benchmarking: a gpt-5.4-nano
"user" answers the Dialog Agent's latest question in-character from a fixed
persona, so runs are reproducible without a human in the loop.
"""

from __future__ import annotations

from hybrid.llm import get_llm
from hybrid.state import HybridState

_USER_SYSTEM = (
    "You are role-playing a RESEARCHER talking to a scholarly recommendation "
    "assistant. Answer the assistant's latest question briefly and naturally, "
    "staying consistent with your persona below. Reveal concrete preferences, "
    "methods, dislikes, and constraints when asked. Do not break character or "
    "mention that you are an AI.\n\nPERSONA:\n{persona}"
)


def user_sim_node(state: HybridState) -> HybridState:
    conversation = list(state.get("conversation", []))
    convo_text = "\n".join(f"{m['role']}: {m['content']}" for m in conversation)
    reply = get_llm("low").invoke(
        [
            ("system", _USER_SYSTEM.format(persona=state.get("persona", "a machine-learning researcher"))),
            ("user", f"{convo_text}\n\nAnswer the assistant's last question:"),
        ]
    )
    conversation.append({"role": "user", "content": reply.content})
    return {
        **state,
        "conversation": conversation,
        "profile_turns_done": state.get("profile_turns_done", 0) + 1,
        "stage": "ANSWERED",
    }
