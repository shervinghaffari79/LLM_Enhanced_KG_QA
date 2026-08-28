"""Entry point: benchmark the Dual-Cylinder architecture across scholarly
datasets and conversational memory benchmarks via the OpenAI Responses API,
orchestrated by a LangGraph Memory + Dialog agent graph.

Usage:
    export OPENAI_API_KEY=sk-...        # or put it in .env
    python main.py
"""

from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")  # silence fork warning

from openai import OpenAI

from agents.graph import build_graph
from context.evaluation_queries import ALL_QUERIES
from data.sample_conversation import SAMPLE_CONVERSATION
from evaluators.citation_eval import run_citation_evaluation
from evaluators.conversation_eval import run_conversation_eval
from evaluators.conversational_eval import run_conversational_evaluation
from evaluators.static_eval import run_static_evaluation

try:
    from dotenv import load_dotenv

    load_dotenv()
except Exception:
    pass

OUTPUT_PATH = Path(__file__).parent / "output" / "results.json"


def main() -> None:
    if not os.environ.get("OPENAI_API_KEY"):
        raise SystemExit(
            "OPENAI_API_KEY is not set. Export it or add it to a .env file."
        )

    client = OpenAI()  # reads OPENAI_API_KEY from environment
    compiled_graph, memory, interface = build_graph(client)
    print(f"Memory interface backend: {interface.backend}")

    results: dict[str, dict] = {}

    def _safe(label: str, key: str, fn) -> None:
        """Run one evaluation; record errors instead of aborting the whole run."""
        try:
            results[key] = fn()
        except Exception as exc:  # network/quota/parse errors are non-fatal
            results[key] = {"dataset": key, "error": f"{type(exc).__name__}: {exc}"}
            print(f"  ! {label} failed: {type(exc).__name__}: {exc}")

    # Conversation ingestion + QA: exercises write-time canonicalization
    # (raw -> canonical compression), selective forgetting, and abstention.
    print("[conversation]  locomo-sample (ingestion + QA)")
    _safe(
        "locomo-sample", "locomo-sample",
        lambda: run_conversation_eval(client, memory, interface, SAMPLE_CONVERSATION),
    )
    conv = results.get("locomo-sample", {})
    if "store_size" in conv:
        ss = conv["store_size"]
        print(
            f"  store: raw={ss['raw']} -> canonical={ss['canonical']} "
            f"(forgotten={ss['forgotten']}) | {conv['aggregate']}"
        )

    for dataset, query in ALL_QUERIES["static"].items():
        print(f"[static]        {dataset}")
        _safe(dataset, dataset, lambda d=dataset, q=query: run_static_evaluation(compiled_graph, d, q, memory))

    for dataset, query in ALL_QUERIES["citation"].items():
        print(f"[citation]      {dataset}")
        _safe(dataset, dataset, lambda d=dataset, q=query: run_citation_evaluation(compiled_graph, d, q, memory=memory))

    for benchmark, query in ALL_QUERIES["conversational"].items():
        print(f"[conversational] {benchmark}")
        _safe(benchmark, benchmark, lambda b=benchmark, q=query: run_conversational_evaluation(compiled_graph, b, q, memory))

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(json.dumps(results, indent=2))
    n_ok = sum(1 for r in results.values() if "error" not in r)
    print(f"\nDone -> {OUTPUT_PATH}  ({n_ok}/{len(results)} succeeded)")


if __name__ == "__main__":
    main()
