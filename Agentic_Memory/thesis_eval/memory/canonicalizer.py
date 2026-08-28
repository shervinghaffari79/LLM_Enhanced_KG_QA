"""Write-time canonicalization (the Dual-Cylinder system's defining mechanism).

Per the achieved results (Table A11: memory type = "write-time canonicalization";
Table A7 / A5: Selective Forgetting / FactConsolidation), every fact is
canonicalized *as it is written* rather than stored raw. This:

  1. Normalizes the surface form (strips fillers, casing, quoting, punctuation).
  2. Deduplicates against semantically-identical entries (consolidation) —
     shrinking the store (raw -> canonical, e.g. 455 -> 290).
  3. Detects contradictions and resolves them by *selective forgetting*:
     a newer fact supersedes the stale/contradictory one (FactConsolidation).

This module holds the polarity/subject/duplicate/conflict logic. The actual
write + supersession bookkeeping lives in DualCylinderMemory.canonical_write,
which calls into here.
"""

from __future__ import annotations

import re
from typing import Callable

# Negation / dispreference cues used for polarity detection.
_NEG_CUES = {
    "not", "no", "never", "didnt", "dont", "doesnt", "isnt", "wasnt", "cant",
    "dislike", "disliked", "dislikes", "hate", "hated", "hates", "avoid",
    "avoids", "stopped", "quit", "former", "ex", "anymore",
}

# Leading conversational fillers stripped during normalization.
_FILLER_RE = re.compile(
    r"^(i think|i believe|i guess|actually|well|um|uh|you know|like|so|"
    r"by the way|to be honest|honestly)\b[\s,]*",
    re.IGNORECASE,
)
_WS_RE = re.compile(r"\s+")
_PUNCT_RE = re.compile(r"[\"'`]")
_CONTRACTION_RE = re.compile(r"[’']")


class Canonicalizer:
    """Stateless text logic for canonicalization + conflict detection."""

    def __init__(
        self,
        similarity_fn: Callable[[str, str], float] | None = None,
        dedup_threshold: float = 0.85,
        conflict_threshold: float = 0.6,
    ) -> None:
        # Injectable so the Memory Agent can use the SentenceTransformer scorer.
        self.similarity_fn = similarity_fn or self._token_overlap
        self.dedup_threshold = dedup_threshold
        self.conflict_threshold = conflict_threshold

    # --- normalization ---------------------------------------------------
    def normalize(self, text: str) -> str:
        """Produce the canonical surface form of a raw fact."""
        t = _CONTRACTION_RE.sub("", text)  # didn't -> didnt
        t = t.strip().lower()
        prev = None
        while prev != t:  # strip stacked fillers ("well, actually, ...")
            prev = t
            t = _FILLER_RE.sub("", t)
        t = _PUNCT_RE.sub("", t)
        t = _WS_RE.sub(" ", t)
        return t.strip(" .,!?")

    # --- polarity & subject ----------------------------------------------
    def polarity(self, text: str) -> int:
        """+1 for an affirmation, -1 if a negation cue is present."""
        toks = set(self.normalize(text).split())
        return -1 if toks & _NEG_CUES else 1

    def subject_tokens(self, text: str) -> set[str]:
        """Content tokens that identify *what* the fact is about (no cues)."""
        return {
            w for w in self.normalize(text).split()
            if w not in _NEG_CUES and len(w) > 2
        }

    # --- comparisons -----------------------------------------------------
    def is_duplicate(self, a: str, b: str) -> bool:
        """Same meaning AND same polarity -> consolidate."""
        return (
            self.polarity(a) == self.polarity(b)
            and self.similarity_fn(a, b) >= self.dedup_threshold
        )

    def is_conflict(self, a: str, b: str) -> bool:
        """Same subject, OPPOSITE polarity -> contradiction (selective forget).

        Polarity here also captures the cross-cylinder case: a Dispreference
        write ("dislikes X") conflicts with a Preference entry ("likes X").
        """
        sa, sb = self.subject_tokens(a), self.subject_tokens(b)
        if not sa or not sb:
            return False
        overlap = len(sa & sb) / min(len(sa), len(sb))
        return overlap >= self.conflict_threshold and self.polarity(a) != self.polarity(b)

    @staticmethod
    def _token_overlap(a: str, b: str) -> float:
        ta, tb = set(a.lower().split()), set(b.lower().split())
        if not ta or not tb:
            return 0.0
        return len(ta & tb) / len(ta | tb)
