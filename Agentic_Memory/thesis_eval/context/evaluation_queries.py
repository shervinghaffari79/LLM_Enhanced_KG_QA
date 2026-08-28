"""Structured evaluation queries.

One query per dataset/benchmark, each phrased to make the Dual-Cylinder
architecture predict performance relative to the baselines in
`scholarly_context.BASELINES`.
"""

from __future__ import annotations

STATIC_SCHOLAR_QUERIES: dict[str, str] = {
    "citeulike": (
        "For CiteULike-a (user-paper library bipartite graph + abstract text): "
        "Map each Dual-Cylinder layer (Abstract/Intermediate/Concrete) onto the "
        "user-library interactions. Predict the system's HR@5 and NDCG@5 and state "
        "whether it can exceed the UserKNN baseline (0.8213/0.7033) and the CMN-3 "
        "neural baseline (0.8069/0.6666). Justify with the architecture's strengths "
        "and weaknesses."
    ),
    "dblp": (
        "For DBLP (heterogeneous co-authorship & publication graph): Explain how the "
        "Preference and Dispreference cylinders model author collaboration signals. "
        "Predict MAP / nDCG@10 improvement and compare to TDHG (+11% MAP), "
        "CR-HBNE (+10% MAP, +12% nDCG@10), and DNGR (+92% accuracy)."
    ),
    "pubmed": (
        "For PubMed (biomedical abstracts, MeSH terms, GEO data series): Which "
        "abstraction layer best captures biomedical entity drift for cross-domain "
        "text-to-data retrieval? Predict MRR@10, Recall@10, and Precision@1."
    ),
    "s2orc": (
        "For S2ORC (full-text papers, inline citations): Map the Concrete layer's "
        "specific-item slots onto inline citation placeholders. Compare the 600-char "
        "vs 2048-char context window tradeoffs for Recall@k and MRR, and discuss "
        "z-score (threshold=3) context cleaning."
    ),
}

CITATION_QUERIES: dict[str, str] = {
    "acl-200": (
        "For ACL-200 local citation recommendation: At a 200-character "
        "unidirectional context window, predict the Dual-Cylinder system's Recall@10 "
        "and MRR relative to SAA-DualLCR (+7.1% Recall@10, +7.0% MRR over prior SOTA)."
    ),
    "acl-600": (
        "For ACL-600 local citation recommendation: At a 600-character bidirectional "
        "context window, predict Recall@10 and MRR and compare to SAA-DualLCR."
    ),
    "refseer": (
        "For Refseer local citation recommendation: Predict MRR, MAP, and NDCG and "
        "compare to SentCite (+31.8% MRR, +30.1% MAP, +33.8% NDCG over context-aware "
        "baselines)."
    ),
}

CONVERSATIONAL_QUERIES: dict[str, str] = {
    "locomo": (
        "For LoCoMo (multi-session, up to 35 sessions, 9,000+ tokens): Predict the "
        "Dual-Cylinder system's token-level F1 across single-hop, multi-hop, temporal, "
        "open-domain, and adversarial categories. Compare to gpt-4-turbo (51.6 F1), "
        "Hindsight (89.61%), Mem0 (J=67.13), and the human ceiling (87.9 F1). Explain "
        "how memory isolation per question prevents context contamination."
    ),
    "engramabench": (
        "For EngramaBench: Predict the composite score and cross-space reasoning score. "
        "Compare to GPT-4o (0.6186 composite), Engrama (0.5367, cross-space 0.6532), "
        "and Mem0 (0.4809). Explain how the dual-cylinder design aids cross-space "
        "reconciliation of split information."
    ),
    "longmemeval": (
        "For LongMemEval-V2 (up to 500-trajectory haystack): Predict average accuracy "
        "and compare to AgentRunbook-C (72.5%), Codex (69.3%), and Standard RAG "
        "(40.1%). Discuss how decoupled memory maintains accuracy at depth."
    ),
}

ALL_QUERIES: dict[str, dict[str, str]] = {
    "static": STATIC_SCHOLAR_QUERIES,
    "citation": CITATION_QUERIES,
    "conversational": CONVERSATIONAL_QUERIES,
}
