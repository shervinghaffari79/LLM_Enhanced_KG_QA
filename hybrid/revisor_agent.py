"""Revisor Agent — the single verification layer (the evidence gate is removed;
the Revisor is sufficient).

It scores the accumulated KG-grounded answers against the profile and proposes a
helpful comment + a refine target (hdqa | research | none) with a sharper query.
The LLM proposes; the orchestrator's fixed thresholds + budgets decide the route.
"""

from __future__ import annotations

from hybrid.llm import get_llm
from hybrid.schemas import RevisorVerdict
from hybrid.state import HybridState

_REVISOR_SYSTEM = (
    "You are the Revisor of a scholarly recommendation system and the ONLY quality "
    "gate. Score the accumulated ANSWERS against the user's PROFILE and EVIDENCE.\n"
    "- faithfulness: 5 = every claim traceable to a listed triple/snippet/URL.\n"
    "- relevance: 5 = answers match the profile's need incl. constraints.\n"
    "- coverage: 5 = evidence spans all profile facets; 1 = core facet missing.\n"
    "Then propose ONE next action as refine_target:\n"
    "  'none'     -> answers are good enough to present.\n"
    "  'hdqa'     -> the KG has the right material but a sharper query would surface "
    "it better (give it in refined_query). Use this when relevance is the issue but "
    "coverage looks reachable in the KG.\n"
    "  'research' -> the KG simply lacks the needed papers (low coverage) even though "
    "what it returned is faithful; go to the open web (give a web query in "
    "refined_query). PREFER this when coverage is low (<=2) and faithfulness is "
    "already fine — that pattern means the KG doesn't have it, so re-querying it "
    "won't help.\n"
    "Always include a concrete comment explaining the proposal to the orchestrator."
)


def revisor_node(state: HybridState) -> HybridState:
    answers = "\n\n".join(
        f"[Query: {r['query']}]\n{r['answer']}\nEVIDENCE:\n" + "\n".join(r["triples_kept"][:20])
        for r in state.get("kg_results", [])
    ) or "(no KG answers)"
    web = state.get("research_evidence") or []
    web_block = "\n".join(f"- {e['claim']} | {e['source']}" for e in web) or "(none)"
    prompt = (
        f"PROFILE:\n{state.get('memory_context', '(empty)')}\n\n"
        f"ACCUMULATED ANSWERS + KG EVIDENCE:\n{answers}\n\n"
        f"WEB EVIDENCE:\n{web_block}"
    )
    verdict: RevisorVerdict = (
        get_llm("medium")
        .with_structured_output(RevisorVerdict)
        .invoke([("system", _REVISOR_SYSTEM), ("user", prompt)])
    )
    return {
        **state,
        "revisor": verdict.model_dump(),
        "refined_query": verdict.refined_query,
        "stage": "REVISED",
    }
