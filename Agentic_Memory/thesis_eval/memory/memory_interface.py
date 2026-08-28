"""Memory Interface (Panel-2, lower block).

Streamlined read-only memory access layer used by the Dialog Agent. Wraps a
SentenceTransformer for query encoding and performs cosine-similarity retrieval
across all layers of both cylinders ("Retrieval Engine Component").

If sentence-transformers / torch are unavailable, transparently falls back to a
deterministic token-overlap scorer so the pipeline remains runnable in
low-resource / offline environments.
"""

from __future__ import annotations

from typing import Any

from .cylinders import LAYERS, DualCylinderMemory, MemoryEntry

try:  # Optional heavy dependency.
    from sentence_transformers import SentenceTransformer, util as st_util

    _HAS_ST = True
except Exception:  # pragma: no cover - depends on environment
    _HAS_ST = False


class MemoryInterface:
    """Semantic retrieval over the dual-cylinder store."""

    def __init__(self, memory: DualCylinderMemory, model_name: str = "all-MiniLM-L6-v2") -> None:
        self.memory = memory
        self.model_name = model_name
        self._model = None
        if _HAS_ST:
            try:
                self._model = SentenceTransformer(model_name)
            except Exception:
                self._model = None  # fall back to token overlap

    @property
    def backend(self) -> str:
        return "sentence-transformers" if self._model is not None else "token-overlap"

    # --- scoring ---------------------------------------------------------
    def _score(self, query: str, candidates: list[str]) -> list[float]:
        if self._model is not None:
            q = self._model.encode(query, convert_to_tensor=True)
            c = self._model.encode(candidates, convert_to_tensor=True)
            return st_util.cos_sim(q, c)[0].tolist()
        return [self._token_overlap(query, cand) for cand in candidates]

    @staticmethod
    def _token_overlap(a: str, b: str) -> float:
        ta, tb = set(a.lower().split()), set(b.lower().split())
        if not ta or not tb:
            return 0.0
        return len(ta & tb) / len(ta | tb)

    def similarity(self, a: str, b: str) -> float:
        """Pairwise similarity in [0, 1]; used by the write-time Canonicalizer."""
        return float(self._score(a, [b])[0])

    # --- retrieval -------------------------------------------------------
    def retrieve(
        self,
        query: str,
        top_k: int = 20,  # matches the achieved config (all-MiniLM-L6-v2, top-k=20)
        cylinder_type: str | None = None,
        layer: str | None = None,
    ) -> list[dict[str, Any]]:
        """Return the top-k most similar entries (read-only).

        Optionally restrict to a single cylinder and/or a single layer.
        """
        entries: list[MemoryEntry] = []
        cylinders = (
            [self.memory.cylinder(cylinder_type)]
            if cylinder_type
            else [self.memory.preference, self.memory.dispreference]
        )
        for cyl in cylinders:
            layers = [layer] if layer else list(LAYERS)
            for lyr in layers:
                entries.extend(cyl.read(lyr))

        if not entries:
            return []

        scores = self._score(query, [e.content for e in entries])
        ranked = sorted(
            zip(entries, scores), key=lambda pair: pair[1], reverse=True
        )[:top_k]
        return [
            {**entry.as_dict(), "similarity": round(float(score), 4)}
            for entry, score in ranked
        ]

    def format_context(self, retrieved: list[dict[str, Any]]) -> str:
        """Render retrieved entries as an isolated static context block.

        Isolating retrieved memory per query mitigates API context
        contamination during multi-turn evaluation.
        """
        if not retrieved:
            return "[No relevant memory entries retrieved.]"
        lines = ["[Retrieved Memory Context]"]
        for r in retrieved:
            lines.append(
                f"- ({r['cylinder_type']}/{r['layer']}, sim={r['similarity']}) {r['content']}"
            )
        return "\n".join(lines)
