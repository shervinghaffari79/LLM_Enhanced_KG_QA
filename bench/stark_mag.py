"""
Adapter connecting HDQA to the STaRK-MAG semi-structured knowledge base.

STaRK-MAG (snap-stanford/stark) is an in-memory academic KG with:
  node types: author, institution, field_of_study, paper
  edge types: author___writes___paper, paper___cites___paper,
              paper___has_topic___field_of_study,
              author___affiliated_with___institution
Retrieval targets (candidates) are PAPER nodes. Precomputed text-embedding-
ada-002 vectors are downloaded (candidate_emb_dict.pt: node_id -> tensor), so
the only embedding cost we pay is embedding the (few) queries.

This adapter exposes the same primitives HDQA's dispatcher needs (neighbors,
type lookup, attribute filter, vector search, node text), backed by the SKB.
"""

import os
from typing import Optional

import torch
from openai import OpenAI

# logical HDQA relation -> MAG edge-type string
MAG_EDGE = {
    "AUTHORED_BY":     "author___writes___paper",
    "CITES":           "paper___cites___paper",
    "HAS_CONCEPT":     "paper___has_topic___field_of_study",
    "HAS_TOPIC":       "paper___has_topic___field_of_study",
    "AFFILIATED_WITH": "author___affiliated_with___institution",
}

# logical HDQA node type -> MAG node type string
MAG_NODE_TYPE = {
    "Work": "paper", "Paper": "paper",
    "Author": "author",
    "Concept": "field_of_study", "Field": "field_of_study",
    "Institution": "institution",
}

EMB_MODEL = os.getenv("STARK_EMB_MODEL", "text-embedding-ada-002")
_client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"), timeout=60.0, max_retries=4)


class StarkMAG:
    def __init__(self, skb, candidate_emb_path: str):
        self.skb = skb
        print("[StarkMAG] Loading candidate ada-002 embeddings ...")
        emb_dict = torch.load(candidate_emb_path, map_location="cpu")  # {node_id: tensor}
        self.cand_ids: list[int] = list(emb_dict.keys())
        mat = torch.stack([emb_dict[i].float().flatten() for i in self.cand_ids])
        # L2-normalize rows once so cosine == dot product.
        self.cand_mat = torch.nn.functional.normalize(mat, dim=1)
        self._id_pos = {nid: p for p, nid in enumerate(self.cand_ids)}
        print(f"[StarkMAG] {len(self.cand_ids):,} candidate papers, dim={self.cand_mat.shape[1]}")

    # ---- graph primitives (mirror LocalGraphStore) ----------------------
    def neighbors(self, idx: int, relation: str) -> list[int]:
        edge = MAG_EDGE.get(relation, relation)
        return list(self.skb.get_neighbor_nodes(idx, edge))

    def node_type(self, idx: int) -> str:
        return self.skb.get_node_type_by_id(idx)

    def nodes_by_type(self, logical_type: str) -> list[int]:
        return list(self.skb.get_node_ids_by_type(MAG_NODE_TYPE.get(logical_type, logical_type)))

    def year(self, idx: int) -> Optional[int]:
        node = self.skb[idx]
        date = getattr(node, "Date", None)
        if not date:
            return None
        try:
            return int(str(date)[:4])
        except ValueError:
            return None

    def name(self, idx: int) -> str:
        node = self.skb[idx]
        return getattr(node, "title", None) or getattr(node, "DisplayName", None) or str(idx)

    def doc(self, idx: int, add_rel: bool = False) -> str:
        return self.skb.get_doc_info(idx, add_rel=add_rel, compact=True)

    def is_paper(self, idx: int) -> bool:
        return self.skb.get_node_type_by_id(idx) == "paper"

    # ---- ada-002 vector search over candidate papers --------------------
    def embed_query(self, text: str) -> torch.Tensor:
        vec = _client.embeddings.create(model=EMB_MODEL, input=[text]).data[0].embedding
        return torch.nn.functional.normalize(torch.tensor(vec, dtype=torch.float32), dim=0)

    def search_papers(self, query_vec: torch.Tensor, top_k: int = 100) -> list[int]:
        scores = self.cand_mat @ query_vec  # cosine (rows pre-normalized)
        k = min(top_k, len(self.cand_ids))
        top = torch.topk(scores, k)
        return [self.cand_ids[p] for p in top.indices.tolist()]

    def score_papers(self, query_vec: torch.Tensor, paper_ids: list[int]) -> list[tuple[int, float]]:
        """Cosine score a specific set of papers; returns (id, score) sorted desc."""
        pos = [self._id_pos[i] for i in paper_ids if i in self._id_pos]
        if not pos:
            return []
        sub = self.cand_mat[pos]
        scores = (sub @ query_vec).tolist()
        ids = [i for i in paper_ids if i in self._id_pos]
        return sorted(zip(ids, scores), key=lambda x: x[1], reverse=True)
