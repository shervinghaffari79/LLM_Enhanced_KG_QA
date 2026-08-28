"""Entry point for the hybrid orchestrator (profile-building variant).

    python3.11 -m hybrid.run "<persona describing the researcher>"

A simulated user (the persona) converses with the Dialog Agent to build a
profile; the orchestrator fans HDQA out over profile-derived queries; the
Revisor gates; the Dialog Agent presents the recommendations.
"""

from __future__ import annotations

import sys

from dotenv import load_dotenv

load_dotenv()

import hybrid  # noqa: F401  (activates the _paths shim)
from hybrid.orchestrator import build_graph
from hybrid.state import HybridState

DEFAULT_PERSONA = (
    "A machine-learning PhD student focused on efficient object detection. "
    "Prefers recent (2024+) papers on structural pruning and knowledge "
    "distillation for the YOLO family; dislikes purely theoretical papers with "
    "no code."
)


def run(persona: str, memory=None):
    app, memory, interface, kg = build_graph(memory=memory)
    init: HybridState = {
        "persona": persona,
        "conversation": [],
        "profile_turns_done": 0,
        "n_research": 0,
        "n_refine": 0,
        "stage": "START",
        "route_trace": [],
    }
    final = app.invoke(init, config={"recursion_limit": 80})
    return final, memory


def _print(final: dict) -> None:
    print("\n" + "=" * 70)
    print("ROUTE TRACE:")
    for step in final.get("route_trace", []):
        print(f"   {step}")
    print("\nPROFILE CONVERSATION:")
    for m in final.get("conversation", []):
        print(f"   {m['role']}: {m['content']}")
    print(f"\nPROFILE MEMORY:\n{final.get('memory_context', '(empty)')}")
    print(f"\nMEMORY REPORT: {final.get('memory_report', {})}")
    print("\nKG FAN-OUT:")
    for r in final.get("kg_results", []):
        print(f"   [{r['query'][:60]}] -> {len(r['papers'])} papers, {r['latency_s']}s")
    print(f"\nREVISOR: {final.get('revisor', {})}  -> PASS={final.get('revisor_pass')}")
    print(f"RESEARCH FIRED: {final.get('n_research', 0)}x | REFINE LOOPS: {final.get('n_refine', 0)}x")
    print(f"KG INGESTION: {final.get('ingestion_report', {})}")
    print("\nFINAL RECOMMENDATION:\n" + final.get("final_response", "(none)"))
    print("=" * 70)


def main():
    persona = " ".join(sys.argv[1:]) or DEFAULT_PERSONA
    final, _ = run(persona)
    _print(final)


if __name__ == "__main__":
    main()
