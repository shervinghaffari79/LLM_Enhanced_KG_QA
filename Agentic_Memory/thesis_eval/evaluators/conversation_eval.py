"""LoCoMo-style ingestion + QA harness.

Phase 1 (ingestion): feed conversation facts through write-time
canonicalization (`DualCylinderMemory.canonical_write`) — deterministic, no
API — and report the raw -> canonical store compression.

Phase 2 (QA): answer each question with the read-only Dialog Agent over the
populated memory (no writes), then score with token-F1 / EM / abstention and an
optional gpt-5.4-nano LLM-Judge J. This is where the achieved-system behaviors
(consolidation, selective forgetting, abstention) show up on a live run.
"""

from __future__ import annotations

from typing import Any, Callable

from agents.dialog_agent import make_dialog_agent
from agents.llm import MODEL
from evaluators.metrics import score_example


def make_llm_judge(client: Any) -> Callable[[str, str, str], float]:
    """gpt-5.4-nano LLM-as-Judge: 1.0 if the prediction is correct vs gold."""

    def judge(question: str, gold: str, prediction: str) -> float:
        prompt = (
            "You are a strict grader. Given a question, the gold answer, and a "
            "model answer, reply with exactly 'CORRECT' or 'INCORRECT'.\n\n"
            f"Question: {question}\nGold: {gold}\nModel answer: {prediction}\n"
            "Verdict:"
        )
        resp = client.responses.create(
            model=MODEL,
            input=[{"role": "user", "content": prompt}],
            text={"format": {"type": "text"}, "verbosity": "low"},
            reasoning={"effort": "low", "summary": "auto"},
            tools=[],
            store=True,
        )
        text = (getattr(resp, "output_text", "") or "").strip().upper()
        return 1.0 if "CORRECT" in text and "INCORRECT" not in text else 0.0

    return judge


def run_conversation_eval(
    client: Any,
    memory: Any,
    interface: Any,
    conversation: dict[str, Any],
    use_judge: bool = True,
) -> dict[str, Any]:
    """Run ingestion + QA over one conversation and return a result record."""
    # --- Phase 1: ingestion through write-time canonicalization -----------
    memory.reset()
    ingestion: list[dict[str, Any]] = []
    for session in conversation["sessions"]:
        for cyl, layer, text, attribute in session["facts"]:
            action = memory.canonical_write(cyl, layer, text, attribute=attribute)
            ingestion.append(
                {"session": session["session"], "text": text, **action}
            )
    memory.generate_semantic_links()
    store_size = memory.store_size()

    # --- Phase 2: read-only QA over the populated memory ------------------
    dialog_node = make_dialog_agent(client, interface)
    judge_fn = make_llm_judge(client) if use_judge else None

    qa_results: list[dict[str, Any]] = []
    for qa in conversation["qa"]:
        is_adv = bool(qa.get("adversarial", False))
        state = {
            "user_message": qa["question"],
            "evaluation_dataset": "locomo-sample",
            "memory_context": {},
            "dialog_response": "",
            "memory_ops": [],
            "pending_writes": [],
            "mode": "end",
        }
        try:
            out = dialog_node(state)
            prediction = out.get("dialog_response", "")
            abstained = out.get("abstained", False)
            scores = score_example(
                prediction,
                qa.get("gold") or "",
                abstained=abstained,
                is_adversarial=is_adv,
                question=qa["question"],
                judge_fn=judge_fn,
            )
            qa_results.append(
                {
                    "category": qa["category"],
                    "question": qa["question"],
                    "gold": qa.get("gold"),
                    "prediction": prediction,
                    "abstained": abstained,
                    **scores,
                }
            )
        except Exception as exc:  # keep the deterministic store_size result
            qa_results.append(
                {
                    "category": qa["category"],
                    "question": qa["question"],
                    "gold": qa.get("gold"),
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )

    return {
        "dataset": "locomo-sample",
        "category": "conversation_ingestion_qa",
        "persona": conversation.get("persona", ""),
        "store_size": store_size,
        "ingestion": ingestion,
        "qa_results": qa_results,
        "aggregate": _aggregate(qa_results),
    }


def _aggregate(qa_results: list[dict[str, Any]]) -> dict[str, Any]:
    answerable = [q for q in qa_results if q.get("token_f1") is not None]
    adversarial = [
        q for q in qa_results
        if q["category"] == "adversarial" and q.get("abstention_correct") is not None
    ]

    def _mean(vals: list[float]) -> float:
        return round(sum(vals) / len(vals), 4) if vals else 0.0

    return {
        "n_answerable": len(answerable),
        "token_f1": _mean([q["token_f1"] for q in answerable]),
        "exact_match": _mean([q["exact_match"] for q in answerable]),
        "judge_j": _mean([q["judge_j"] for q in answerable if q.get("judge_j") is not None]),
        "n_adversarial": len(adversarial),
        "abstention_accuracy": _mean([q["abstention_correct"] for q in adversarial]),
    }
