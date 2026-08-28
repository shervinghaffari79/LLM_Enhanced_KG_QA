"""Real-time progress events for the chat UI.

`progress(text)` pushes a custom event onto the LangGraph stream the instant it
is called — mid-node, before the node returns — so the frontend can log each
delegation and tool call progressively (Orchestrator → Dialog → Memory → tool …)
instead of one block per node. No-op outside a streaming run (e.g. batch/CLI).
"""

from __future__ import annotations


def progress(text: str) -> None:
    try:
        from langgraph.config import get_stream_writer

        get_stream_writer()({"type": "progress", "text": text})
    except Exception:
        pass
