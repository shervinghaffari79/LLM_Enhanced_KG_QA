"""Dialog Agent node (read-only).

Panel-2 responsibilities: retrieve context from the dual-cylinder store,
detect counterfactual feedback ("I didn't like it"), and emit disambiguation
queries. It NEVER writes to memory directly — write requests are forwarded to
the Memory Agent via the shared state (`pending_writes`).
"""

from __future__ import annotations

import re
from typing import Any

from .llm import call_responses

# Lexical cues that flag a counterfactual / dispreference signal.
_COUNTERFACTUAL_CUES = (
    "didn't like", "did not like", "dont like", "don't like", "hated",
    "too confusing", "not a fan", "disliked", "boring", "actually i meant",
    "no recommendations",
)

# Cues that the user request is ambiguous and needs clarification.
_AMBIGUITY_CUES = ("it", "that", "the one", "before", "mentioned")

# Phrasings that flag an adversarial / unanswerable recall probe — the system
# must ABSTAIN rather than hallucinate (LoCoMo adversarial -> 67.9 abstention).
_ADVERSARIAL_CUES = (
    "did i ever", "have i ever", "didn't i tell you", "you never", "i never told",
    "remember when i said", "did i mention", "as i told you", "like i said earlier",
)
_RECALL_Q_RE = re.compile(r"^\s*(what|when|where|who|which|whose|how many|how much)\b", re.I)

# Standard abstention response when there is no supporting memory.
ABSTENTION_RESPONSE = (
    "I don't have a record of that in memory, so I can't answer it reliably. "
    "I'm abstaining rather than guessing."
)


def make_dialog_agent(client: Any, memory_interface: Any):
    """Build the dialog_agent node closure with injected dependencies."""

    def dialog_agent_node(state: dict[str, Any]) -> dict[str, Any]:
        user_message = state["user_message"]

        # 1. Read-only semantic retrieval (isolated static context block).
        retrieved = memory_interface.retrieve(user_message, top_k=20)
        memory_block = memory_interface.format_context(retrieved)

        # 2. Counterfactual detection -> queue a dispreference write.
        pending_writes = list(state.get("pending_writes", []))
        counterfactual = _detect_counterfactual(user_message)
        if counterfactual:
            pending_writes.append(
                {
                    "cylinder_type": "dispreference",
                    "layer": "concrete",
                    "op": "write",
                    "content": user_message,
                    "reason": "counterfactual feedback detected by dialog agent",
                }
            )

        # 3. Disambiguation check.
        disambiguation = _needs_disambiguation(user_message, retrieved)

        # 4. Adversarial abstention: if this is an unsupported recall probe,
        #    abstain instead of hallucinating (skip the LLM call).
        if _should_abstain(user_message, retrieved):
            return {
                **state,
                "memory_context": {"retrieved": retrieved, "block": memory_block},
                "dialog_response": ABSTENTION_RESPONSE,
                "dialog_reasoning": "Adversarial/unsupported recall probe — abstained.",
                "counterfactual_detected": counterfactual,
                "disambiguation_query": disambiguation,
                "abstained": True,
                "pending_writes": pending_writes,
            }

        # 5. Generate the dialog response grounded on the retrieved block.
        prompt = (
            f"{memory_block}\n\n"
            f"Evaluation dataset: {state.get('evaluation_dataset', 'n/a')}\n"
            f"User message: {user_message}\n\n"
            "Respond as the read-only Dialog Agent. Use the retrieved memory block "
            "above when it is non-empty; when it is empty, rely on the scholarly "
            "baselines in your system instructions and the Dual-Cylinder design to "
            "give a reasoned, quantitative prediction (do NOT refuse merely because "
            "memory is empty). Always name the relevant metric, compare against the "
            "stated baseline, and report the delta needed to claim improvement. Do "
            "not fabricate citations or invent baseline numbers beyond those given."
        )
        result = call_responses(client, prompt)

        return {
            **state,
            "memory_context": {"retrieved": retrieved, "block": memory_block},
            "dialog_response": result["text"],
            "dialog_reasoning": result["reasoning_summary"],
            "counterfactual_detected": counterfactual,
            "disambiguation_query": disambiguation,
            "abstained": False,
            "pending_writes": pending_writes,
        }

    return dialog_agent_node


def _should_abstain(
    message: str, retrieved: list[dict[str, Any]], abstain_threshold: float = 0.35
) -> bool:
    """Decide whether to abstain on an unsupported / adversarial recall probe.

    Conservative by design: fires only on explicit adversarial phrasings, or on
    SHORT direct factual-recall questions with no supporting memory. Long
    analytical prompts (e.g. methodology-prediction queries) never trigger it.
    """
    low = message.lower().strip()
    if any(cue in low for cue in _ADVERSARIAL_CUES):
        return True
    if _RECALL_Q_RE.match(low) and len(message.split()) <= 25:
        top = retrieved[0].get("similarity", 0.0) if retrieved else 0.0
        return top < abstain_threshold
    return False


def _detect_counterfactual(message: str) -> bool:
    low = message.lower()
    return any(cue in low for cue in _COUNTERFACTUAL_CUES)


def _needs_disambiguation(message: str, retrieved: list[dict[str, Any]]) -> str | None:
    low = message.lower()
    has_pronoun = any(re.search(rf"\b{re.escape(cue)}\b", low) for cue in _AMBIGUITY_CUES)
    weak_retrieval = not retrieved or retrieved[0].get("similarity", 0) < 0.3
    if has_pronoun and weak_retrieval:
        return (
            "Could you clarify which aspect you are referring to "
            "(e.g. the specific dataset, metric, or item)?"
        )
    return None
