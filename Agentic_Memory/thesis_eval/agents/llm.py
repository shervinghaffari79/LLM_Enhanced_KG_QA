"""Thin wrapper around the OpenAI Responses API.

Centralizes the call signature used by both agents so model/params stay
consistent. Returns the output text plus any reasoning summary.
"""

from __future__ import annotations

from typing import Any

from context.scholarly_context import SCHOLARLY_SYSTEM_PROMPT

MODEL = "gpt-5.4-nano"


def call_responses(
    client: Any,
    user_content: str,
    *,
    system_prompt: str = SCHOLARLY_SYSTEM_PROMPT,
    verbosity: str = "medium",
    effort: str = "medium",
) -> dict[str, Any]:
    """Make a single Responses API call and extract text + reasoning summary."""
    response = client.responses.create(
        model=MODEL,
        input=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content},
        ],
        text={"format": {"type": "text"}, "verbosity": verbosity},
        reasoning={"effort": effort, "summary": "auto"},
        tools=[],
        store=True,
        include=["reasoning.encrypted_content"],
    )
    return {
        "text": _extract_text(response),
        "reasoning_summary": _extract_reasoning_summary(response),
    }


def _extract_text(response: Any) -> str:
    # The SDK exposes a convenience `.output_text`; fall back to manual parse.
    text = getattr(response, "output_text", None)
    if text:
        return text
    chunks: list[str] = []
    for item in getattr(response, "output", []) or []:
        for content in getattr(item, "content", []) or []:
            if getattr(content, "type", None) == "output_text":
                chunks.append(getattr(content, "text", ""))
    return "".join(chunks)


def _extract_reasoning_summary(response: Any) -> str:
    parts: list[str] = []
    for item in getattr(response, "output", []) or []:
        if getattr(item, "type", None) == "reasoning":
            for s in getattr(item, "summary", []) or []:
                parts.append(getattr(s, "text", "") or "")
    return "\n".join(p for p in parts if p)
