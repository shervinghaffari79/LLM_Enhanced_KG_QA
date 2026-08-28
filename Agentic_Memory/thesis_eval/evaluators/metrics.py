"""Scoring metrics matching the achieved-results tables.

Implements the metrics reported throughout the PDF: token-level F1, Exact
Match (EM / SubEM), and abstention accuracy for adversarial questions. The
LLM-Judge J score is provided as a thin hook around a judge callable
(gpt-5.4-nano is used as judge in the achieved system).
"""

from __future__ import annotations

import re
import string
from collections import Counter
from typing import Any, Callable

_ARTICLES_RE = re.compile(r"\b(a|an|the)\b", re.IGNORECASE)
_WS_RE = re.compile(r"\s+")


def normalize_answer(s: str) -> str:
    """SQuAD-style normalization: lowercase, strip punctuation/articles/space."""
    s = s.lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = _ARTICLES_RE.sub(" ", s)
    return _WS_RE.sub(" ", s).strip()


def exact_match(prediction: str, gold: str) -> float:
    """1.0 if normalized strings match exactly, else 0.0 (EM / SubEM)."""
    return float(normalize_answer(prediction) == normalize_answer(gold))


def token_f1(prediction: str, gold: str) -> float:
    """Token-level F1 between prediction and gold answer."""
    pred_toks = normalize_answer(prediction).split()
    gold_toks = normalize_answer(gold).split()
    if not pred_toks and not gold_toks:
        return 1.0
    if not pred_toks or not gold_toks:
        return 0.0
    common = Counter(pred_toks) & Counter(gold_toks)
    overlap = sum(common.values())
    if overlap == 0:
        return 0.0
    precision = overlap / len(pred_toks)
    recall = overlap / len(gold_toks)
    return 2 * precision * recall / (precision + recall)


def abstention_correct(abstained: bool, is_adversarial: bool) -> float:
    """1.0 when abstention matches answerability (correct on adversarial,
    correct by answering on answerable)."""
    return float(abstained == is_adversarial)


def llm_judge(
    prediction: str,
    gold: str,
    question: str,
    judge_fn: Callable[[str, str, str], float] | None = None,
) -> float | None:
    """LLM-as-Judge J in [0, 1]. Returns None if no judge is supplied."""
    if judge_fn is None:
        return None
    return judge_fn(question, gold, prediction)


def score_example(
    prediction: str,
    gold: str,
    *,
    abstained: bool = False,
    is_adversarial: bool = False,
    question: str = "",
    judge_fn: Callable[[str, str, str], float] | None = None,
) -> dict[str, Any]:
    """Score one QA example across all reported metrics."""
    if is_adversarial:
        return {
            "abstention_correct": abstention_correct(abstained, is_adversarial),
            "token_f1": None,
            "exact_match": None,
            "judge_j": None,
        }
    return {
        "token_f1": round(token_f1(prediction, gold), 4),
        "exact_match": exact_match(prediction, gold),
        "judge_j": llm_judge(prediction, gold, question, judge_fn),
        "abstention_correct": abstention_correct(abstained, is_adversarial),
    }
