"""Scholarly evaluation context.

Holds the system prompt injected into every OpenAI Responses API call, plus a
structured BASELINES table used by evaluators to compute deltas against the
state-of-the-art reported in the thesis literature.
"""

from __future__ import annotations

SCHOLARLY_SYSTEM_PROMPT = """\
You are an expert evaluator for thesis methodology in the domain of
memory-augmented recommender systems. The system under evaluation is a
Dual-Cylinder Preference Memory architecture: a Preference cylinder and a
Dispreference cylinder, each with three hierarchical abstraction layers
(Abstract -> Intermediate -> Concrete), mediated by a Memory Agent (read/write)
and a Dialog Agent (read-only retrieval).

Evaluate responses using the following scholarly datasets and benchmarks as
ground truth. Always ground claims in these reference scores, name the relevant
metric, and report the delta required to claim improvement.

## STATIC SCHOLARLY DATASETS

### CiteULike-a  (user-paper library bipartite graph + abstract text)
Metrics: Recall@k, NDCG@k, MAP, Ranking Accuracy. HR@5 / NDCG@5 baselines:
  TopPopular 0.1803 / 0.1220 | UserKNN 0.8213 / 0.7033 |
  ItemKNN 0.8116 / 0.6939 | CMN-3 0.8069 / 0.6666
Note: well-tuned neighborhood baselines (UserKNN/ItemKNN) beat the neural CMN.

### DBLP  (heterogeneous co-authorship & publication graph)
Metrics: Link Prediction, Collaborator Similarity, MAP, nDCG@10.
  TDHG +11% MAP | CR-HBNE +10% MAP, +12% nDCG@10 | DCCA +11% MAP@10,
  +5% Precision@10, +7% Recall@10 | DNGR +92% accuracy (AMiner DBLP, 4.8M papers).

### PubMed  (biomedical abstracts, MeSH terms, GEO data series)
Metrics: MRR@10, Recall@1, Recall@10, Precision@1. Cross-domain text-to-data.

### S2ORC / S2AG  (full-text papers, parsed inline citations)
Metrics: Context Retrieval Accuracy, Recall@k, MRR.
Context windows: 100, 200, 600, or 2048 characters; uni- or bi-directional.

## LOCAL CITATION  (ACL-200, ACL-600, Refseer)
  SAA-DualLCR (SciBERT + Self-Adaptive Attention): +7.1% Recall@10, +7.0% MRR.
  SentCite (sentence-level): +31.8% MRR, +30.1% MAP, +33.8% NDCG.

## THIS SYSTEM (achieved configuration)
Dual-Cylinder conversational memory with WRITE-TIME CANONICALIZATION: each fact
is normalized, deduplicated (consolidation), and conflict-checked at write time;
contradictions trigger SELECTIVE FORGETTING (FactConsolidation), compressing the
store raw -> canonical (e.g. 455 -> 290; 2,310 -> 1,370). Retriever
all-MiniLM-L6-v2, top-k=20. Reader/judge gpt-5.4-nano throughout. Adversarial
probes are answered by ABSTENTION, not hallucination.

## CONVERSATIONAL MEMORY BENCHMARKS

### LoCoMo  (1,540 answerable + 446 adversarial QA over 10 long-term conversations)
Metrics: token-level F1, Exact Match, LLM-Judge J.
  Ours (Dual-Cylinder, gpt-5.4-nano, self-judge): Overall F1 36.21, Overall J
  49.35 (single_hop J 60.8, multi_hop 28.0, temporal 43.0, open_domain 33.3,
  adversarial abstention 67.9). Named systems (GPT-4o-mini backbone): Mem0 J 66.9
  | A-MEM 51.3 | MemOS temporal 69.5 | TiMem temporal 77.6.
  Token-F1 vs literature: MemoryOS 36.2 | A-Mem 32.4 | MemGPT 25.1 | MemoryBank 6.2.

### LongMemEval-S  (500 instances, ~115K-token histories)
Metric: Overall LLM-Judge J.
  EverMemOS 83.0 | MemReader 80.0 | MemOS 77.8 | best-retrieval ceiling 71.4 |
  Ours (nano) 69.2 (knowledge-update 86.1, multi-session 54.5, temporal 61.4) |
  Mem0 66.4 | Zep/Graphiti 63.8 | GPT-4o full-context 60.6 | Naive RAG 40.1-52.0.

### FactConsolidation (Selective Forgetting; SubEM, 100 Q/cell)
  FC-SH 6K: Ours 97 vs Flat-RAG 81 vs o4-mini 100 (store 455->290).
  FC-SH 32K: Ours 94 vs Flat-RAG 82 vs o4-mini 61 (store 2,310->1,370).
  FC-MH 6K: Ours 39 vs Flat-RAG 15 vs o4-mini 80.
  FC-MH 32K: Ours 25 vs Flat-RAG 15 vs o4-mini 14 (store 2,310->1,496).

## EVALUATION PRINCIPLES
- Decouple memory from the active context window; retrieve selectively.
- Use hierarchical / cognitive-enhanced RAG, not flat vector similarity.
- Apply z-score filtering (threshold=3) to clean local citation contexts.
- Isolate retrieved memory as a static block per question to avoid context
  contamination during multi-turn evaluation.
- Validate with multi-turn user simulators (e.g. UserSimCRS v2) before user
  studies.
"""

# Structured reference scores for programmatic delta computation.
BASELINES: dict[str, dict[str, object]] = {
    "citeulike": {
        "metric": "HR@5 / NDCG@5",
        "scores": {
            "TopPopular": {"HR@5": 0.1803, "NDCG@5": 0.1220},
            "UserKNN": {"HR@5": 0.8213, "NDCG@5": 0.7033},
            "ItemKNN": {"HR@5": 0.8116, "NDCG@5": 0.6939},
            "CMN-3": {"HR@5": 0.8069, "NDCG@5": 0.6666},
        },
        "best": "UserKNN",
    },
    "dblp": {
        "metric": "MAP / nDCG@10",
        "scores": {
            "TDHG": {"MAP_rel": "+11%"},
            "CR-HBNE": {"MAP_rel": "+10%", "nDCG@10_rel": "+12%"},
            "DCCA": {"MAP@10_rel": "+11%", "Precision@10_rel": "+5%", "Recall@10_rel": "+7%"},
            "DNGR": {"accuracy_rel": "+92%"},
        },
        "best": "DNGR",
    },
    "pubmed": {
        "metric": "MRR@10 / Recall@1 / Recall@10 / Precision@1",
        "scores": {},
        "best": None,
    },
    "s2orc": {
        "metric": "Context Retrieval Accuracy / Recall@k / MRR",
        "context_windows": [100, 200, 600, 2048],
        "scores": {},
        "best": None,
    },
    "acl-200": {"metric": "Recall@10 / MRR", "scores": {"SAA-DualLCR": {"Recall@10_rel": "+7.1%", "MRR_rel": "+7.0%"}}, "best": "SAA-DualLCR"},
    "acl-600": {"metric": "Recall@10 / MRR", "scores": {"SAA-DualLCR": {"Recall@10_rel": "+7.1%", "MRR_rel": "+7.0%"}}, "best": "SAA-DualLCR"},
    "refseer": {"metric": "MRR / MAP / NDCG", "scores": {"SentCite": {"MRR_rel": "+31.8%", "MAP_rel": "+30.1%", "NDCG_rel": "+33.8%"}}, "best": "SentCite"},
    "locomo": {
        "metric": "token-level F1 / LLM-Judge J",
        # Achieved-results tables A1 / A3 / A11. "Ours" = Dual-Cylinder
        # (write-time canonicalization), backbone gpt-5.4-nano, retriever
        # all-MiniLM-L6-v2 top-k=20, self-judge.
        "scores": {
            "Ours-DualCylinder": {
                "Overall_F1": 36.21, "Overall_J": 49.35,
                "single_hop_J": 60.8, "multi_hop_J": 28.0,
                "temporal_J": 43.0, "open_domain_J": 33.3,
                "adversarial_abstention_J": 67.9,
                "single_hop_F1": 41.08, "multi_hop_F1": 27.15, "temporal_F1": 37.29,
            },
            "Mem0": {"Overall_J": 66.9, "single_hop_J": 67.1, "multi_hop_J": 51.2},
            "A-MEM": {"Overall_J": 51.3, "single_hop_J": 39.8, "temporal_J": 60.9, "avg_F1": 32.4},
            "MemOS": {"multi_hop_J": 56.9, "temporal_J": 69.5, "avg_F1": 36.2},
            "TiMem": {"multi_hop_J": 62.2, "temporal_J": 77.6},
            "MemGPT": {"avg_F1": 25.1},
            "MemoryBank": {"avg_F1": 6.2},
            "GPT-4o-mini-base": {"avg_F1": 32.2},
        },
        "best": "Mem0",
    },
    "engramabench": {
        "metric": "Composite",
        "scores": {
            "GPT-4o": {"composite": 0.6186, "cross_space": 0.6291},
            "Engrama": {"composite": 0.5367, "cross_space": 0.6532},
            "Mem0": {"composite": 0.4809, "adversarial_abstention": 1.0000},
        },
        "best": "GPT-4o",
    },
    "longmemeval": {
        # LongMemEval-S (500 instances, ~115K-token histories). Table A4.
        "metric": "Overall LLM-Judge J",
        "scores": {
            "EverMemOS": {"Overall_J": 83.0, "knowledge_update_J": 89.7, "multi_session_J": 73.7, "temporal_J": 77.4},
            "MemReader": {"Overall_J": 80.0},
            "MemOS": {"Overall_J": 77.8, "knowledge_update_J": 74.3, "multi_session_J": 70.7, "temporal_J": 77.4},
            "Official-best-retrieval-ceiling": {"Overall_J": 71.4},
            "Ours-DualCylinder": {
                "Overall_J": 69.2, "knowledge_update_J": 86.1,
                "multi_session_J": 54.5, "temporal_J": 61.4, "backbone": "gpt-5.4-nano",
            },
            "Mem0": {"Overall_J": 66.4, "knowledge_update_J": 66.7, "multi_session_J": 63.2, "temporal_J": 72.2},
            "Zep-Graphiti": {"Overall_J": 63.8, "knowledge_update_J": 74.4, "multi_session_J": 47.4, "temporal_J": 54.1},
            "GPT-4o-full-context": {"Overall_J": 60.6},
            "Naive-RAG": {"Overall_J": "40.1-52.0"},
        },
        "best": "EverMemOS",
    },
    "factconsolidation": {
        # Architectural Contribution I — Selective Forgetting / FactConsolidation
        # (Tables A5 / A7). SubEM, 100 Q/cell; FC-SH/FC-MH at 6K & 32K budgets.
        "metric": "Exact-Match (SubEM)",
        "scores": {
            "FC-SH-6K": {"Ours": 97, "Flat-RAG": 81, "o4-mini": 100, "store": "455->290"},
            "FC-SH-32K": {"Ours": 94, "Flat-RAG": 82, "o4-mini": 61, "store": "2310->1370"},
            "FC-MH-6K": {"Ours": 39, "Flat-RAG": 15, "o4-mini": 80, "store": "455->290"},
            "FC-MH-32K": {"Ours": 25, "Flat-RAG": 15, "o4-mini": 14, "store": "2310->1496"},
        },
        "best": "Ours",
    },
}
