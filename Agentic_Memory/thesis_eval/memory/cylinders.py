"""Dual-Cylinder Preference Memory store.

Implements the Panel-1 architecture from the thesis: two parallel cylinders
(Preference + Dispreference), each holding three hierarchical abstraction
layers (Abstract -> Intermediate -> Concrete). Cross-cylinder semantic links
are constrained to corresponding abstraction levels.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from typing import Any, Literal

LAYERS = ("abstract", "intermediate", "concrete")

Layer = Literal["abstract", "intermediate", "concrete"]
CylinderType = Literal["preference", "dispreference"]

_id_counter = itertools.count(1)


@dataclass
class MemoryEntry:
    """A single addressable slot in a cylinder layer.

    `active` is False once the entry has been superseded by selective
    forgetting; `support` counts how many raw facts consolidated into it.
    """

    entry_id: int
    layer: Layer
    cylinder_type: CylinderType
    content: str
    metadata: dict[str, Any] = field(default_factory=dict)
    links: list[int] = field(default_factory=list)  # ids of linked entries
    active: bool = True
    support: int = 1
    superseded_by: int | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "entry_id": self.entry_id,
            "layer": self.layer,
            "cylinder_type": self.cylinder_type,
            "content": self.content,
            "metadata": self.metadata,
            "links": list(self.links),
            "active": self.active,
            "support": self.support,
            "superseded_by": self.superseded_by,
        }


class MemoryCylinder:
    """One cylinder (preference or dispreference) with three layers."""

    def __init__(self, cylinder_type: CylinderType) -> None:
        self.cylinder_type: CylinderType = cylinder_type
        self.layers: dict[str, list[MemoryEntry]] = {
            "abstract": [],  # High-level concepts, genre patterns, awards
            "intermediate": [],  # Space operas, time travel, director styles
            "concrete": [],  # Specific items: "Inception", actors
        }

    def _validate_layer(self, layer: str) -> None:
        if layer not in self.layers:
            raise ValueError(f"Unknown layer '{layer}'. Expected one of {LAYERS}.")

    def write(self, layer: Layer, content: str, **metadata: Any) -> MemoryEntry:
        """Create and store a new entry in the given layer."""
        self._validate_layer(layer)
        entry = MemoryEntry(
            entry_id=next(_id_counter),
            layer=layer,
            cylinder_type=self.cylinder_type,
            content=content,
            metadata=metadata,
        )
        self.layers[layer].append(entry)
        return entry

    # `add` is an alias for `write` to match the Memory Agent's op vocabulary.
    add = write

    def read(self, layer: Layer, include_inactive: bool = False) -> list[MemoryEntry]:
        """Return entries in a layer (active only by default).

        Superseded entries are hidden so selective forgetting takes effect on
        the read path; pass include_inactive=True for auditing/snapshots.
        """
        self._validate_layer(layer)
        if include_inactive:
            return list(self.layers[layer])
        return [e for e in self.layers[layer] if e.active]

    def read_all(self, include_inactive: bool = False) -> list[MemoryEntry]:
        """Flatten entries across all layers (active only by default)."""
        return [e for layer in LAYERS for e in self.read(layer, include_inactive)]

    def merge(self, layer: Layer, content: str, **metadata: Any) -> MemoryEntry:
        """Merge into an existing semantically-identical entry if present,
        otherwise write a new one. Matching is exact-content for determinism;
        the semantic interface handles fuzzy retrieval separately."""
        self._validate_layer(layer)
        for entry in self.layers[layer]:
            if entry.content.strip().lower() == content.strip().lower():
                entry.metadata.update(metadata)
                entry.metadata["merge_count"] = entry.metadata.get("merge_count", 1) + 1
                return entry
        return self.write(layer, content, **metadata)

    def update(self, entry_id: int, content: str | None = None, **metadata: Any) -> MemoryEntry:
        """Update an existing entry's content and/or metadata by id."""
        for layer in LAYERS:
            for entry in self.layers[layer]:
                if entry.entry_id == entry_id:
                    if content is not None:
                        entry.content = content
                    entry.metadata.update(metadata)
                    return entry
        raise KeyError(f"No entry with id {entry_id} in {self.cylinder_type} cylinder.")

    def as_dict(self) -> dict[str, Any]:
        return {
            "cylinder_type": self.cylinder_type,
            "layers": {layer: [e.as_dict() for e in self.layers[layer]] for layer in LAYERS},
        }


class DualCylinderMemory:
    """Container pairing the Preference and Dispreference cylinders.

    Owns the write-time Canonicalizer and the raw-write counter so the store
    can report the raw -> canonical compression that is the system's signature
    result (e.g. 455 -> 290).
    """

    def __init__(self, canonicalizer: "Canonicalizer | None" = None) -> None:
        from .canonicalizer import Canonicalizer

        self.preference = MemoryCylinder("preference")
        self.dispreference = MemoryCylinder("dispreference")
        self.canonicalizer = canonicalizer or Canonicalizer()
        self.raw_writes = 0  # total facts ever submitted (pre-canonicalization)

    def reset(self) -> None:
        """Clear both cylinders in place (preserves references held by agents).

        Used to isolate each evaluation query as a static context block,
        preventing cross-benchmark context contamination.
        """
        for cyl in (self.preference, self.dispreference):
            for layer in LAYERS:
                cyl.layers[layer].clear()
        self.raw_writes = 0

    def canonical_write(
        self,
        cylinder_type: CylinderType,
        layer: Layer,
        raw_content: str,
        attribute: str | None = None,
        detect_conflict: bool = True,
    ) -> dict[str, Any]:
        """Write a fact through the write-time canonicalization pipeline.

        `attribute` names a single-valued slot (e.g. "residence", "job"). When
        a new fact targets an attribute already held by an active entry with a
        different value, the old value is forgotten (knowledge-update). This is
        distinct from additive preferences (no attribute), which can coexist.

        Returns a record describing the action taken:
          - "consolidated": merged into an existing duplicate (store unchanged)
          - "superseded":   resolved a contradiction / attribute update
          - "added":        stored as a new canonical entry
        """
        self.raw_writes += 1
        canon = self.canonicalizer.normalize(raw_content)
        if not canon:
            return {"action": "rejected", "reason": "empty after normalization"}

        target = self.cylinder(cylinder_type)
        other = self.dispreference if cylinder_type == "preference" else self.preference

        # 1. Deduplicate within the target layer (consolidation).
        for e in target.read(layer):
            if self.canonicalizer.is_duplicate(canon, e.content):
                e.support += 1
                e.metadata["last_raw"] = raw_content
                return {
                    "action": "consolidated", "entry_id": e.entry_id,
                    "content": e.content, "support": e.support,
                }

        superseded: list[int] = []

        # 2a. Attribute update: same slot, different value -> forget old value.
        if attribute:
            for cyl in (self.preference, self.dispreference):
                for e in cyl.read(layer):
                    if e.metadata.get("attribute") == attribute and e.content != canon:
                        e.active = False
                        superseded.append(e.entry_id)

        # 2b. Polarity conflict across cylinders (e.g. likes X vs dislikes X).
        #     Keyword-polarity based; callers that detect contradiction
        #     semantically upstream (e.g. the hybrid Dialog Agent) pass
        #     detect_conflict=False to disable this predefined-cue path.
        if detect_conflict:
            for cyl in (target, other):
                for e in cyl.read(layer):
                    if self.canonicalizer.is_conflict(canon, e.content):
                        e.active = False
                        superseded.append(e.entry_id)

        # 3. Store the new canonical entry.
        meta: dict[str, Any] = {"last_raw": raw_content}
        if attribute:
            meta["attribute"] = attribute
        entry = target.write(layer, canon, **meta)
        for sid in superseded:
            self._mark_superseded(layer, sid, entry.entry_id)

        return {
            "action": "superseded" if superseded else "added",
            "entry_id": entry.entry_id, "content": canon,
            "superseded": superseded,
        }

    def _mark_superseded(self, layer: Layer, stale_id: int, winner_id: int) -> None:
        for cyl in (self.preference, self.dispreference):
            for e in cyl.layers[layer]:
                if e.entry_id == stale_id:
                    e.superseded_by = winner_id
                    return

    def store_size(self) -> dict[str, int]:
        """Raw facts submitted vs. canonical (active) entries retained."""
        canonical = sum(
            1
            for cyl in (self.preference, self.dispreference)
            for layer in LAYERS
            for e in cyl.layers[layer]
            if e.active
        )
        forgotten = sum(
            1
            for cyl in (self.preference, self.dispreference)
            for layer in LAYERS
            for e in cyl.layers[layer]
            if not e.active
        )
        return {"raw": self.raw_writes, "canonical": canonical, "forgotten": forgotten}

    def cylinder(self, cylinder_type: CylinderType) -> MemoryCylinder:
        if cylinder_type == "preference":
            return self.preference
        if cylinder_type == "dispreference":
            return self.dispreference
        raise ValueError(f"Unknown cylinder type '{cylinder_type}'.")

    def generate_semantic_links(self, similarity_fn=None, threshold: float = 0.5) -> list[tuple[int, int]]:
        """Create cross-cylinder links between entries on the SAME layer only.

        `similarity_fn(a_content, b_content) -> float` decides linking. If not
        provided, falls back to a naive token-overlap heuristic. Links are
        constrained to corresponding abstraction levels per the architecture.
        """
        if similarity_fn is None:
            similarity_fn = self._token_overlap

        created: list[tuple[int, int]] = []
        for layer in LAYERS:
            pref_entries = self.preference.read(layer)  # active only
            disp_entries = self.dispreference.read(layer)
            for a in pref_entries:
                for b in disp_entries:
                    if similarity_fn(a.content, b.content) >= threshold:
                        if b.entry_id not in a.links:
                            a.links.append(b.entry_id)
                        if a.entry_id not in b.links:
                            b.links.append(a.entry_id)
                        created.append((a.entry_id, b.entry_id))
        return created

    @staticmethod
    def _token_overlap(a: str, b: str) -> float:
        ta, tb = set(a.lower().split()), set(b.lower().split())
        if not ta or not tb:
            return 0.0
        return len(ta & tb) / len(ta | tb)

    def as_dict(self) -> dict[str, Any]:
        return {
            "preference": self.preference.as_dict(),
            "dispreference": self.dispreference.as_dict(),
        }
