"""Hybrid scholarly recommender — Workflow B (orchestrator-centric hub-and-spoke).

Wires five agents around a central Orchestrator that owns a deterministic
policy table (algorithm A1). Agents never call each other directly; every
spoke returns to the hub, and the hub routes by rule, not by LLM judgment.

    Dialog Agent   — user-facing intake + final composition (read-only memory)
    Memory Agent   — sole writer to the Dual-Cylinder store (gated write)
    HDQA           — 5-stage KG retrieval, emits an evidence-sufficiency signal
    Research Agent — DuckDuckGo open-web fallback (same Evidence schema)
    Revisor Agent  — rubric scores via structured output; verdict derived
                     deterministically by the orchestrator
"""

from hybrid import _paths  # noqa: F401  (must run before memory.* imports)
