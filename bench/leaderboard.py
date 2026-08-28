"""
Published reference results for ranking HDQA on WebQSP / CWQ.

Source: KELDaR, Table 2 (Findings of EMNLP 2024, paper 2024.findings-emnlp.670),
"A Framework of KG-Enhanced LLM Based on Question Decomposition and Atomic
Retrieval". EM (%). '*' = golden topic entities used. '-' = not reported.

These are transcribed verbatim from the paper for comparison; they are NOT
produced by our system. Our run inserts a 'HDQA (ours)' row computed live.

Comparability notes:
- Our pipeline uses the dataset-provided golden topic entities (q_entity) as
  retrieval seeds -> the fair comparison rows are the '*' (golden-topic) ones,
  esp. the reasoning-based, training-free group (ToG*, KELDaR*, KELDaR-rel*).
- KELDaR / baselines use gpt-3.5-turbo; ours uses gpt-5.4-nano.
- KELDaR's retriever/reranker are MiniLM (distilbert-base-v3) + ms-marco-MiniLM-
  L-12-v2 — the same family our bi-encoder/cross-encoder come from.
"""

# (group, method, backbone, golden_topics, webqsp_em, cwq_em)
KELDAR_TABLE2 = [
    ("training",  "KV-Mem",        "-",            False, 46.7, 18.4),
    ("training",  "GraftNet",      "-",            False, 66.4, 36.8),
    ("training",  "PullNet",       "-",            False, 68.1, 45.9),
    ("training",  "EmbedKGQA",     "-",            False, 66.6, None),
    ("training",  "TransferNet",   "-",            False, 71.4, 48.6),
    ("training",  "NSM*",          "-",            True,  74.3, 48.8),
    ("training",  "KGT5*",         "-",            True,  56.1, 36.5),
    ("training",  "SR+NSM+E2E*",   "-",            True,  69.5, 49.3),
    ("training",  "TIARA*",        "-",            True,  75.2, None),
    ("training",  "KD-CoT",        "-",            False, 68.6, 55.7),
    ("training",  "UniKGQA*",      "-",            True,  77.2, 51.2),
    ("training",  "ReasoningLM*",  "-",            True,  78.5, 69.0),
    ("training",  "DecAF",         "-",            False, 82.1, 70.4),
    ("training",  "RoG*",          "LLaMA2-7B",    True,  85.7, 62.6),
    ("reasoning", "StructGPT*",    "gpt-3.5-turbo", True, 72.6, None),
    ("reasoning", "KB-BINDER",     "gpt-3.5-turbo", False, 74.4, None),
    ("reasoning", "ToG*",          "gpt-3.5-turbo", True, 63.2, 29.2),
    ("reasoning", "IO",            "gpt-3.5-turbo", False, 64.8, 34.4),
    ("reasoning", "CoT",           "gpt-3.5-turbo", False, 70.3, 40.2),
    ("reasoning", "CoT+SC",        "gpt-3.5-turbo", False, 71.4, 41.6),
    ("reasoning", "KELDaR",        "gpt-3.5-turbo", False, 75.5, 41.9),
    ("reasoning", "KELDaR*",       "gpt-3.5-turbo", True,  76.0, 50.7),
    ("reasoning", "KELDaR-rel",    "gpt-3.5-turbo", False, 76.7, 44.2),
    ("reasoning", "KELDaR-rel*",   "gpt-3.5-turbo", True,  79.4, 53.6),
]

# Test-set sizes (KELDaR Table 1).
TEST_SIZES = {"webqsp": 1639, "cwq": 3531}
