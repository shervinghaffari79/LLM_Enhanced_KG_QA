"""SPECTER2 encoder for scientific-paper embeddings (Neo4j Article vector search).

Drop-in replacement for `SentenceTransformer`: exposes the same `.encode(texts,
batch_size, show_progress_bar) -> np.ndarray` surface used by kg/data_loader.py,
pipeline/primitive_dispatcher.py, and hybrid/kg_ingestion_agent.py, so any code
that already calls `encoder.encode(...)` works unchanged against this model.

SPECTER2 (allenai/specter2_base + the "proximity" adapter) expects
"<title>[SEP]<abstract>" as input and uses the CLS token of the final hidden
state as the embedding (768-dim). Requires the `adapters` (AdapterHub) library.
"""

from __future__ import annotations

import os
import threading

import numpy as np
import torch
from tqdm.auto import tqdm
from transformers import AutoTokenizer

BASE_MODEL = os.getenv("NEO4J_EMBEDDING_MODEL", "allenai/specter2_base")
ADAPTER = os.getenv("NEO4J_EMBEDDING_ADAPTER", "allenai/specter2")
EMBEDDING_DIM = int(os.getenv("NEO4J_EMBEDDING_DIM", "768"))


class Specter2Encoder:
    def __init__(self, base_model: str = BASE_MODEL, adapter: str = ADAPTER):
        from adapters import AutoAdapterModel  # deferred: heavy optional import

        self.dim = EMBEDDING_DIM
        # Default to CPU: benchmarking showed MPS gives no speedup for this
        # model size, and under the full hybrid loop (SPECTER2 + cross-encoder
        # resident together, repeated batch encodes) it exhausts the MPS pool
        # (RuntimeError: MPS backend out of memory). Opt in via EMBEDDING_DEVICE.
        self.device = os.getenv("EMBEDDING_DEVICE") or ("cuda" if torch.cuda.is_available() else "cpu")
        print(f"[Specter2Encoder] Loading {base_model} + adapter {adapter} on {self.device}...")
        self.tokenizer = AutoTokenizer.from_pretrained(base_model)
        self.model = AutoAdapterModel.from_pretrained(base_model)
        self.model.load_adapter(adapter, source="hf", load_as="specter2", set_active=True)
        self.model.set_active_adapters("specter2")
        self.model.to(self.device)
        self.model.eval()
        # Serialize concurrent encode() calls (the parallel KG fan-out shares
        # this singleton); contention is negligible for per-query texts.
        self._lock = threading.Lock()

    def encode(
        self,
        texts: list[str],
        batch_size: int = 16,
        show_progress_bar: bool = False,
    ) -> np.ndarray:
        """Encode a list of 'title. abstract'-style strings (SEP-joined internally)."""
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)

        sep = self.tokenizer.sep_token
        # Callers pass "title. abstract" (period-joined, matching the rest of the
        # codebase's convention); re-split on the first ". " so SPECTER2 gets its
        # expected title[SEP]abstract format instead of a plain concatenation.
        prepared = []
        for t in texts:
            if ". " in t:
                title, abstract = t.split(". ", 1)
            else:
                title, abstract = t, ""
            prepared.append(f"{title}{sep}{abstract}")

        all_embs = []
        batches = range(0, len(prepared), batch_size)
        iterator = tqdm(batches, desc="[Specter2Encoder] embedding", disable=not show_progress_bar)
        with self._lock, torch.no_grad():
            for start in iterator:
                batch = prepared[start : start + batch_size]
                inputs = self.tokenizer(
                    batch,
                    padding=True,
                    truncation=True,
                    max_length=512,
                    return_tensors="pt",
                    return_token_type_ids=False,
                ).to(self.device)
                output = self.model(**inputs)
                cls_emb = output.last_hidden_state[:, 0, :]  # CLS token pooling
                all_embs.append(cls_emb.cpu().numpy())
        return np.concatenate(all_embs, axis=0).astype(np.float32)


_encoder: Specter2Encoder | None = None


def get_specter2_encoder() -> Specter2Encoder:
    """Process-wide singleton (the model is ~440MB; load once)."""
    global _encoder
    if _encoder is None:
        _encoder = Specter2Encoder()
    return _encoder
