"""
LLM stages for the KGQA benchmark: question decomposition and answer generation.
Both use the OpenAI Responses API with gpt-5.4-nano (the exact pattern used by
the scholarly pipeline in pipeline/generator.py).
"""

import json
import os
import re
import time

from openai import OpenAI

from bench import cache

# max_retries covers 429/5xx with exponential backoff inside the SDK. Under a
# saturated TPM limit four retries are routinely exhausted, so this is raised —
# a call that gives up is not merely slow, it silently becomes a false
# abstention (see _respond).
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY") or "EMPTY", timeout=120.0,
                max_retries=int(os.getenv("LLM_MAX_RETRIES", "8")))
MODEL = os.getenv("LLM_MODEL", "gpt-5.4-nano")

# When set, an exhausted call raises instead of returning "". Use it wherever a
# higher layer can retry the whole unit of work (Modal shard retries), so a rate
# limit costs a re-run rather than a corrupted record.
FAIL_LOUD = os.getenv("LLM_FAIL_LOUD", "0").lower() not in ("0", "false", "no")


class LLMCallFailed(RuntimeError):
    """Raised when a call exhausts its retries and FAIL_LOUD is set."""


# Thread-local call + token counters (reset per question by the pipeline).
import threading
_tl = threading.local()

def reset_counters() -> None:
    _tl.calls = 0
    _tl.input_tokens = 0
    _tl.output_tokens = 0
    _tl.latency_s = 0.0
    _tl.cache_hits = 0
    _tl.api_errors = 0

def get_counters() -> dict:
    return {
        "llm_calls": getattr(_tl, "calls", 0),
        "input_tokens": getattr(_tl, "input_tokens", 0),
        "output_tokens": getattr(_tl, "output_tokens", 0),
        # Model time only, summed across the calls this question made. Unlike
        # wall-clock it is unaffected by cache replay, so efficiency tables stay
        # comparable between cached and uncached runs.
        "model_latency_s": round(getattr(_tl, "latency_s", 0.0), 2),
        "cache_hits": getattr(_tl, "cache_hits", 0),
        # Non-zero means at least one call for this question returned nothing.
        # Any record carrying api_errors > 0 must be excluded from accuracy and
        # coverage statistics: an empty completion is indistinguishable from a
        # refusal once it reaches parse_answer(), and would be counted as an
        # abstention, biasing exactly the selective-prediction numbers the
        # evaluation turns on.
        "api_errors": getattr(_tl, "api_errors", 0),
    }


def _account(input_tokens: int, output_tokens: int, latency_s: float,
             cache_hit: bool) -> None:
    _tl.calls = getattr(_tl, "calls", 0) + 1
    _tl.input_tokens = getattr(_tl, "input_tokens", 0) + (input_tokens or 0)
    _tl.output_tokens = getattr(_tl, "output_tokens", 0) + (output_tokens or 0)
    _tl.latency_s = getattr(_tl, "latency_s", 0.0) + (latency_s or 0.0)
    if cache_hit:
        _tl.cache_hits = getattr(_tl, "cache_hits", 0) + 1


def _respond(system: str, user: str, verbosity: str = "low", effort: str = "low",
             no_cache: bool = False) -> str:
    """
    Single Responses API call; returns output_text (empty string on error).

    Served from the on-disk cache when an identical request was made before.
    Cached token counts and model latency are replayed into the counters, so a
    resumed or re-analysed run reports the cost the calls really incurred rather
    than zero. Pass no_cache=True for stochasticity replicates, where a fresh
    sample is the point of the measurement.
    """
    key = cache.make_key(MODEL, system, user, verbosity, effort)
    if not no_cache:
        hit = cache.get(key)
        if hit is not None:
            _account(hit["input_tokens"], hit["output_tokens"], hit["latency_s"], True)
            return hit["text"]

    t0 = time.time()
    try:
        resp = client.responses.create(
            model=MODEL,
            input=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            text={"format": {"type": "text"}, "verbosity": verbosity},
            reasoning={"effort": effort, "summary": "auto"},
            tools=[],
            store=True,
            include=["reasoning.encrypted_content"],
        )
        elapsed = time.time() - t0
        usage = getattr(resp, "usage", None)
        in_tok = getattr(usage, "input_tokens", 0) if usage else 0
        out_tok = getattr(usage, "output_tokens", 0) if usage else 0
        text = resp.output_text.strip()
        _account(in_tok, out_tok, elapsed, False)
        if not no_cache:
            cache.put(key, MODEL, text, in_tok, out_tok, elapsed)
        return text
    except Exception as e:  # surface, don't crash the batch
        print(f"[LLM] API error: {e}")
        _account(0, 0, time.time() - t0, False)
        _tl.api_errors = getattr(_tl, "api_errors", 0) + 1
        if FAIL_LOUD:
            raise LLMCallFailed(str(e)) from e
        return ""


# --------------------------------------------------------------------------
# Stage 1 — Decomposition
# --------------------------------------------------------------------------

DECOMPOSE_SYSTEM = """You decompose a complex question into an ordered list of \
minimal sub-questions for step-by-step knowledge-graph lookup.

Rules:
- Output ONLY a JSON object: {"sub_questions": ["...", "..."]}.
- Each sub-question must be answerable by a single relational hop.
- Later sub-questions may refer to the answer of an earlier one in words.
- Simple single-hop questions yield a list with one element (the question itself).
- No markdown, no commentary."""


def decompose(question: str, no_cache: bool = False) -> list[str]:
    """Return a list of sub-questions (>=1). Falls back to [question] on any failure."""
    raw = _respond(DECOMPOSE_SYSTEM, f"Question: {question}", verbosity="low",
                   effort="low", no_cache=no_cache)
    if not raw:
        return [question]
    if raw.startswith("```"):
        raw = raw.split("```")[1]
        raw = raw[4:] if raw.startswith("json") else raw
    try:
        data = json.loads(raw)
        subs = [s.strip() for s in data.get("sub_questions", []) if s and s.strip()]
        return subs or [question]
    except Exception:
        return [question]


# --------------------------------------------------------------------------
# Stage 5 — Answer generation
# --------------------------------------------------------------------------

# --- Prompt policy: strict (v1) vs complementary (v2) -----------------------
# The strict policy forbids the model from using anything but the retrieved
# triples. Measured on WebQSP/CWQ this is net-negative: on questions the backbone
# answers correctly with no retrieval at all, strict grounding LOSES 217/757
# (WebQSP) and 282/465 (CWQ) of them, against 145/85 gained on the questions the
# backbone could not answer. The instruction suppresses correct parametric
# knowledge whenever the retrieved subgraph is thin — the "context over-reliance"
# failure documented in the knowledge-conflict literature.
#
# The complementary policy keeps the graph authoritative where it speaks, permits
# parametric knowledge where it is silent, and requires the model to declare
# which it used. Declaring the source is what preserves the provenance claim:
# a parametric answer is still labelled unfaithful/ungrounded, so faithfulness
# stays measurable rather than being quietly diluted.
ANSWER_SYSTEM_STRICT = """You answer a question using ONLY the provided knowledge-graph triples.

Each triple is numbered and formatted as:  [n] head | relation | tail

Rules:
1. Reason over the triples to find the answer entity (or entities).
2. Use ONLY information in the triples. If they are insufficient, answer "unknown".
3. Do NOT invent entities not present in the triples.
4. End your reply with exactly two lines:
   ANSWER: entity1; entity2; ...
   CITED: n1, n2, ...
   ANSWER lists every correct entity separated by semicolons (or "unknown").
   CITED lists the numbers of the triples that support your answer (or "none")."""

ANSWER_SYSTEM_COMPLEMENTARY = """You answer a question using the provided knowledge-graph triples, \
falling back on your own knowledge only where the triples are silent.

Each triple is numbered and formatted as:  [n] head | relation | tail

Rules:
1. Reason over the triples first. When they support an answer, that answer wins —
   even if it contradicts what you believe.
2. When the triples do NOT contain the answer, answer from your own knowledge
   rather than refusing. Only write "unknown" if you genuinely do not know.
3. Never cite a triple that does not support your answer, and never invent
   triple numbers. Citing nothing is correct when you answered from your own
   knowledge.
4. End your reply with exactly three lines:
   ANSWER: entity1; entity2; ...
   CITED: n1, n2, ...
   SOURCE: graph | parametric | mixed
   ANSWER lists every correct entity separated by semicolons (or "unknown").
   CITED lists the triple numbers supporting the answer (or "none").
   SOURCE says where the answer came from: "graph" if the triples gave it,
   "parametric" if your own knowledge did, "mixed" if both contributed."""

# Backwards compatibility for callers importing the old name.
ANSWER_SYSTEM = ANSWER_SYSTEM_STRICT


def _number_triples(triples: list[str]) -> str:
    return "\n".join(f"[{i}] {t}" for i, t in enumerate(triples, start=1))


def answer(question: str, triples: list[str], no_cache: bool = False) -> tuple[str, list[str]]:
    """
    Generate an answer from the pruned triples.
    Returns (full_output_text, parsed_answer_entities).

    Backwards-compatible wrapper around answer_with_citations().
    """
    out, ents, _cited, _src = answer_with_citations(question, triples, no_cache=no_cache)
    return out, ents


def answer_with_citations(
    question: str, triples: list[str], no_cache: bool = False,
    prompt_policy: str = "strict",
) -> tuple[str, list[str], list[str], str]:
    """
    Generate an answer and capture which retrieved triples the model cited.

    Returns (full_output_text, parsed_answer_entities, cited_triple_strings,
    declared_source). Cited strings are resolved from the numbered context, so an
    index the model invents outside the provided range is dropped here and
    counted as an unfaithful citation by bench.metrics.citation_faithfulness.

    prompt_policy:
        "strict"        — v1: use only the retrieved triples, else "unknown"
        "complementary" — v2: graph wins where it speaks, own knowledge where it
                          is silent, and the model declares which it used
    """
    system = (ANSWER_SYSTEM_COMPLEMENTARY if prompt_policy == "complementary"
              else ANSWER_SYSTEM_STRICT)
    kg = _number_triples(triples) if triples else "(no triples retrieved)"
    user = f"KNOWLEDGE GRAPH TRIPLES:\n{kg}\n\nQUESTION:\n{question}"
    out = _respond(system, user, verbosity="low", effort="medium",
                   no_cache=no_cache)
    return out, parse_answer(out), resolve_citations(out, triples), parse_source(out)


def parse_source(output: str) -> str:
    """
    Read the model's declared knowledge source.

    Falls back to inferring from the citations when the line is absent (the
    strict policy does not ask for it): citations present implies the graph
    was used.
    """
    if not output:
        return "none"
    m = re.search(r"SOURCE:\s*(graph|parametric|mixed)", output, flags=re.IGNORECASE)
    if m:
        return m.group(1).lower()
    return "graph" if parse_citation_indices(output) else "unspecified"


def parse_answer(output: str) -> list[str]:
    """Extract entities from the 'ANSWER:' line; fall back to whole text."""
    if not output:
        return []
    m = re.search(r"ANSWER:\s*(.+?)$", output, flags=re.IGNORECASE | re.MULTILINE)
    payload = m.group(1) if m else output
    parts = re.split(r"[;\n]", payload)
    ents = [p.strip(" .\t") for p in parts if p.strip(" .\t")]
    ents = [e for e in ents if e.lower() not in ("unknown", "none")]
    return ents


def parse_citation_indices(output: str) -> list[int]:
    """Extract the integer triple indices from the trailing 'CITED:' line."""
    if not output:
        return []
    m = re.search(r"CITED:\s*(.+?)$", output, flags=re.IGNORECASE | re.MULTILINE)
    if not m:
        return []
    return [int(x) for x in re.findall(r"\d+", m.group(1))]


def resolve_citations(output: str, triples: list[str]) -> list[str]:
    """Map cited indices back to triple strings, dropping out-of-range indices."""
    idxs = parse_citation_indices(output)
    return [triples[i - 1] for i in idxs if 1 <= i <= len(triples)]


def count_invalid_citations(output: str, triples: list[str]) -> int:
    """Number of cited indices that point outside the provided context."""
    idxs = parse_citation_indices(output)
    return sum(1 for i in idxs if not (1 <= i <= len(triples)))


# --------------------------------------------------------------------------
# Baseline — no-KG (parametric only)
# --------------------------------------------------------------------------

IO_SYSTEM = """Answer the question from your own knowledge.
End with a single line exactly of the form:
ANSWER: entity1; entity2; ...
List every correct entity separated by semicolons."""


def answer_no_kg(question: str, no_cache: bool = False) -> tuple[str, list[str]]:
    """IO baseline: same backbone, no knowledge graph."""
    out = _respond(IO_SYSTEM, f"Question: {question}", verbosity="low",
                   effort="medium", no_cache=no_cache)
    return out, parse_answer(out)
