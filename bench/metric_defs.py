"""
Explicit, named answer-matching conventions.

The evaluation compares against two literatures that score answers differently,
and calling both of them "EM" produced a 77-point discrepancy on identical
predictions (KGQAGen LLM-SP: 95.0% under one convention, 18.2% under the other).
Every reported number must therefore name the convention it was computed under.

Most of that particular gap turned out not to be the convention at all: 2,229 of
the KGQAGen predictions carried the Wikidata identifier suffix they were copied
with (`Cuba Gooding Jr. (Q136209)`), which strict set-equality scored as wrong.
Normalising it away (see `_QID`) moves HDQA from 18.2 to 85.8 and leaves the
parametric baseline unchanged. The lesson generalises: before attributing a
metric gap to the convention, look at the strings.

The conventions, from loosest to strictest
------------------------------------------

`containment_output`   gold appears anywhere in the model's FULL output,
                       including its reasoning. This is what `bench.metrics.hit`
                       computes and what every WebQSP/CWQ number in this project
                       was produced with. It is the loosest: a model that
                       enumerates candidates ("could be X, Y or Z") is scored
                       correct if any is gold, so verbose outputs are rewarded.
                       Measured inflation over `containment_answer`: +1.5-3.0 pp
                       for the parametric baseline, +0.7-1.9 pp for HDQA.
                       NOT recomputable from stored records - needs answer_text.

`containment_answer`   gold appears within one of the PARSED answer entities.
                       The KELDaR/RoG family convention as we understand it, with
                       the reasoning text excluded. Recomputable offline.

`em_any_exact`         some gold entity exactly equals some predicted entity
                       after SQuAD normalisation. Credits a correct answer inside
                       a wrong set.

`em_set_strict`        the normalised predicted set equals the normalised gold
                       set exactly. This is KGQAGen-10k's "EM" and is what their
                       published table reports. Punishes extra or missing
                       entities on multi-answer questions.

`lasm`                 KGQAGen's LLM-Assisted Semantic Match: `em_set_strict`,
                       and on failure a judge model decides whether the
                       prediction is semantically equivalent. Worth +5-10 points
                       to every system in their table; comparing our strict EM to
                       their LASM column, or vice versa, is an error.
                       NOT REPORTED. The comparator table drops their LASM
                       column rather than approximate it, so no published number
                       depends on this. `bench/lasm_judge.py` implements it if a
                       referee asks; the judge run is the only cost.

Which convention applies where
------------------------------
WebQSP / CWQ  -> containment (KELDaR Table 2 convention). Cross-paper comparison
                 against ToG/RoG/KELDaR is valid under this convention only.
KGQAGen-10k   -> em_set_strict, with lasm for their headline column. Comparison
                 against their LLM-SP/KG-RAG rows requires BOTH; containment
                 numbers are not comparable to their table in either direction.
Internal ablations -> any single convention, applied consistently. All internal
                 findings in this project hold under both containment and strict
                 EM, which is a stronger result than either alone.
"""

from __future__ import annotations

import re
import string
from typing import Callable, Iterable

_ARTICLES = re.compile(r"\b(a|an|the)\b", re.IGNORECASE)
_WS = re.compile(r"\s+")

# Wikidata identifier suffix, e.g. "Cuba Gooding Jr. (Q136209)".
#
# KGQAGen's subgraphs linearise entities as `label (QID)`, so a grounded answer
# copied faithfully out of the context carries the identifier while the gold set
# holds the bare label. Left in place this is scored as a wrong answer by every
# exact-match convention: it cost HDQA 67.7 points of strict EM on KGQAGen
# (18.2 -> 85.8) while leaving the parametric baseline untouched at 35.3,
# because a model answering from memory never emits a QID. That is a comparison
# between output formats, not between systems.
#
# Stripping it cannot manufacture a correct answer: the remaining label must
# still match exactly, so a wrong entity stays wrong. The rule is applied inside
# normalisation, hence identically to predictions and gold and to every
# configuration.
_QID = re.compile(r"\s*\((?:Q|P)\d+\)\s*$")

# Convention -> the dataset families it is valid for.
CONVENTION_FOR_DATASET = {
    "webqsp": "containment",
    "cwq": "containment",
    "kgqagen": "em_set_strict",
    "kgqagen_pool": "em_set_strict",
}


def norm_squad(s: str) -> str:
    """
    SQuAD normalisation — lowercase, drop punctuation, articles, extra space —
    preceded by removal of a trailing Wikidata identifier (see `_QID`).
    """
    s = _QID.sub("", s.strip()).lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    return _WS.sub(" ", _ARTICLES.sub(" ", s)).strip()


def _sets(pred: Iterable[str], gold: Iterable[str]) -> tuple[set[str], set[str]]:
    return ({norm_squad(p) for p in pred if norm_squad(p)},
            {norm_squad(g) for g in gold if norm_squad(g)})


def containment_answer(pred: list[str], gold: list[str]) -> float:
    """Gold contained in (or containing) some predicted entity. Reasoning excluded."""
    P, G = _sets(pred, gold)
    return float(any(g == p or g in p or p in g for g in G for p in P))


def containment_output(answer_text: str, pred: list[str], gold: list[str]) -> float:
    """
    The convention `bench.metrics.hit` implements: gold anywhere in the full
    output, or matching a parsed entity. Requires answer_text, which older
    result files do not store.
    """
    blob = norm_squad(answer_text or "")
    P, G = _sets(pred, gold)
    return float(any(g in blob for g in G)
                 or any(g == p or g in p or p in g for g in G for p in P))


def em_any_exact(pred: list[str], gold: list[str]) -> float:
    """Some gold entity exactly equals some predicted entity."""
    P, G = _sets(pred, gold)
    return float(bool(P & G))


def em_set_strict(pred: list[str], gold: list[str]) -> float:
    """KGQAGen's EM: normalised predicted set == normalised gold set."""
    P, G = _sets(pred, gold)
    return float(bool(P) and P == G)


def token_f1(pred: list[str], gold: list[str]) -> float:
    """Token-level F1 over the concatenated answer sets."""
    p_toks = norm_squad(" ".join(pred)).split()
    g_toks = norm_squad(" ".join(gold)).split()
    if not p_toks and not g_toks:
        return 1.0
    if not p_toks or not g_toks:
        return 0.0
    common = set(p_toks) & set(g_toks)
    if not common:
        return 0.0
    n_common = sum(min(p_toks.count(t), g_toks.count(t)) for t in common)
    prec, rec = n_common / len(p_toks), n_common / len(g_toks)
    return 2 * prec * rec / (prec + rec)


def lasm(pred: list[str], gold: list[str],
         judge: Callable[[list[str], list[str]], bool] | None = None) -> float:
    """
    KGQAGen's LLM-Assisted Semantic Match: strict EM, with a judge consulted only
    when strict EM fails. Without a judge this degrades to strict EM, and the
    caller MUST say so rather than presenting the result as LASM.
    """
    if em_set_strict(pred, gold):
        return 1.0
    if judge is None:
        return 0.0
    return float(judge(pred, gold))


ALL: dict[str, Callable[[list[str], list[str]], float]] = {
    "containment_answer": containment_answer,
    "em_any_exact": em_any_exact,
    "em_set_strict": em_set_strict,
    "token_f1": token_f1,
}


def score_all(pred: list[str], gold: list[str]) -> dict[str, float]:
    """Every offline-computable convention for one prediction."""
    return {name: fn(pred, gold) for name, fn in ALL.items()}
