"""
Stage 5 — Generator.
Calls the OpenAI Responses API with the pruned KG context + original query.
Returns the answer text and the raw response for provenance logging.
"""

import os

from openai import OpenAI

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"), timeout=120.0, max_retries=4)
MODEL = os.getenv("LLM_MODEL", "gpt-5.4-nano")
# Grounded summarization over ~600 tokens of pruned context; low reasoning
# effort halves latency with no quality gain (see query_decomposer.py note).
REASONING_EFFORT = os.getenv("LLM_REASONING_EFFORT", "low")

GENERATION_SYSTEM = """You are a scholarly research assistant with access to a knowledge graph.

The context contains three kinds of evidence:
  - TRIPLES:  head | relation | tail  (e.g. Paper | HAS_CONCEPT | colorization)
  - PAPER lines:  "PAPER <title>: <abstract snippet>"  (use these to explain
    concepts and answer 'what/why/how' questions, not just to recommend).
  - RETRIEVAL lines: "RETRIEVAL <stage> [<plan step>] -> N results: ..." —
    the executed multi-hop retrieval plan's per-stage results. These are
    ground truth about what the graph search found: e.g. if an intersection
    stage returns 9 authors, those ARE the overlapping authors the question
    asks about, even if no individual triple in the context restates that.
    Never claim "no results / no overlap" when a RETRIEVAL line shows results
    for that stage.

Rules:
1. Use ONLY the provided context (triples and paper abstracts). Never invent
   papers, authors, or facts that are not present in the context.
2. Cite the specific triples or paper titles that support each statement.
3. Give the BEST-GROUNDED answer you can from the retrieved papers. If a
   specific constraint in the question (e.g. a venue, year, or preprint status)
   cannot be verified from the context, still surface the most relevant
   retrieved papers and briefly note which part you could not verify — do NOT
   refuse outright when relevant papers are present.
4. For conceptual questions, synthesize an explanation from the paper abstracts.
5. Order recommendations by relevance (and citation count where available).
6. Be concise."""


def generate(query: str, triples: list[str]) -> tuple[str, dict]:
    """
    Generate a recommendation given the query and pruned KG triples.

    Returns:
        answer: the generated text
        metadata: dict with model, token usage, triples_used count
    """
    kg_context = "\n".join(triples) if triples else "(No knowledge graph context available)"

    input_messages = [
        {"role": "system", "content": GENERATION_SYSTEM},
        {
            "role": "user",
            "content": (
                f"KNOWLEDGE GRAPH CONTEXT:\n{kg_context}\n\n"
                f"USER QUERY:\n{query}"
            ),
        },
    ]

    try:
        response = client.responses.create(
            model=MODEL,
            input=input_messages,
            text={"format": {"type": "text"}, "verbosity": "medium"},
            reasoning={"effort": REASONING_EFFORT, "summary": "auto"},
            tools=[],
            store=True,
            include=["reasoning.encrypted_content"],
        )
        answer = response.output_text.strip()
        metadata = {
            "model": MODEL,
            "triples_used": len(triples),
            "usage": getattr(response, "usage", None),
        }
        return answer, metadata
    except Exception as e:
        error_msg = f"[Generator] API error: {e}"
        print(error_msg)
        return error_msg, {"model": MODEL, "error": str(e)}
