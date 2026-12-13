"""
KGQA-adapted HDQA pipeline with ablation switches.

Stages (mirrors the scholarly orchestrator, re-targeted to Freebase factoid QA):
  1. Decomposition       (llm.decompose)            -- toggle: use_decomposition
  2. Typed retrieval     (freebase_graph.typed_retrieve) -- toggle: use_typed
  3. Subgraph assembly   (union of per-sub-question candidate triples)
  4. Bi-encoder recall filter + cross-encoder budget pruning (context_pruner.prune)
                                                     -- toggle: use_pruning
  5. Answer generation   (llm.answer)

Components are reused from the production code:
  - kg.graph_store.LocalGraphStore
  - pipeline.context_pruner.prune  (cross-encoder, token-budget)
"""

import os
import time
from dataclasses import dataclass

import numpy as np
from sentence_transformers import SentenceTransformer

from pipeline.context_pruner import prune, _estimate_tokens
from bench import llm
from bench import metrics as bench_metrics
from bench.freebase_graph import (
    build_graph, link_entities, typed_retrieve, all_edges, linearize,
)

_encoder: SentenceTransformer | None = None


def get_encoder() -> SentenceTransformer:
    global _encoder
    if _encoder is None:
        name = os.getenv("BI_ENCODER_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
        print(f"[Bench] Loading bi-encoder: {name}")
        _encoder = SentenceTransformer(name)
    return _encoder


@dataclass(frozen=True)
class Config:
    name: str
    use_decomposition: bool = True
    use_typed: bool = True
    use_pruning: bool = True
    # v2 additions -----------------------------------------------------------
    # Fall back to the parametric model when KG retrieval yields no answer.
    # Routing is on emptiness of the prediction only — no gold label is
    # consulted — so this is deployable, not an oracle.
    use_cascade: bool = False
    # "graph" = typed/flat subgraph retrieval; "dense" = bi-encoder top-k over
    # the flat edge set, i.e. dense RAG with no graph structure at a matched
    # token budget (the comparison RAGSearch-style evaluation requires).
    retrieval: str = "graph"
    # Fixed-budget v1 pruner, for the pruner-policy ablation.
    legacy_pruner: bool = False
    # "strict"        = v1, use only retrieved triples (suppresses correct
    #                   parametric answers when the subgraph is thin)
    # "complementary" = v2, graph authoritative where it speaks, own knowledge
    #                   where it is silent, source declared per answer
    prompt_policy: str = "strict"


# The four HDQA variants + IO baseline.
CONFIGS = [
    Config("HDQA (full)", True, True, True),
    Config("w/o decomposition", False, True, True),
    Config("w/o typed retrieval", True, False, True),
    Config("w/o pruning", True, True, False),
]
IO_CONFIG = Config("IO (no-KG)", False, False, False)

# --- v2 configs -------------------------------------------------------------
# R7: dense-retrieval baseline at a matched token budget.
#
# MEASURED DUPLICATE — do not re-enable without changing the retrieval path.
# `retrieval="dense"` takes the bi-encoder top-N_CANDIDATES over the flat edge
# set. `w/o typed retrieval` takes the whole flat edge set and then applies the
# same bi-encoder top-N_CANDIDATES filter. For any subgraph larger than
# N_CANDIDATES these are the same computation, and the run confirmed it: the two
# produced identical predictions on 1000/1000 WebQSP and 999/1000 CWQ questions.
#
# `w/o typed retrieval` therefore IS the matched-budget dense baseline and is
# what should be reported for that comparison. Running this config as well spent
# an eighth of the benchmark restating one number twice.
DENSE_CONFIG = Config("Dense RAG (matched budget)", False, False, True,
                      retrieval="dense")

# R3: pruner-policy ablation — v1 fixed 600-token budget vs. v2 adaptive.
LEGACY_PRUNER_CONFIG = Config("HDQA (v1 fixed-budget pruner)", True, True, True,
                              legacy_pruner=True)

# Prompt-policy ablation. The measured cost of the strict policy is large
# (WebQSP -72 net answers, CWQ -197), so the policy is treated as a variable
# under test rather than silently switched.
COMPLEMENTARY_CONFIG = Config("HDQA + complementary prompt", True, True, True,
                              prompt_policy="complementary")

# DENSE_CONFIG deliberately omitted: it duplicates `w/o typed retrieval`
# (see above). Kept importable so existing result files still parse.
# The pruning ablation was only ever run under the STRICT prompt, where pruning
# costs 4.6/3.3 pp. But the configuration that would actually ship uses the
# complementary prompt, so "does pruning still hurt?" is unanswered for the
# system being proposed. This arm answers it.
COMPLEMENTARY_NOPRUNE_CONFIG = Config(
    "HDQA + complementary prompt, w/o pruning", True, True, False,
    prompt_policy="complementary")

V2_CONFIGS = [LEGACY_PRUNER_CONFIG, COMPLEMENTARY_CONFIG]

# NOTE: the abstention cascades are deliberately NOT runtime configurations.
# `bench.analysis.derive_cascade` synthesises them from any base config plus
# `IO (no-KG)`, both of which are already evaluated on every question — so they
# cost zero additional API calls. Running them here would duplicate both calls
# for no additional information. `CASCADE_CONFIG` remains available for a live
# end-to-end confirmation run on a small subset if a referee asks for one.
CASCADE_CONFIG = Config("HDQA + cascade", True, True, True, use_cascade=True)

TOKEN_BUDGET = int(os.getenv("TOKEN_BUDGET", "600"))
NO_PRUNE_CAP = int(os.getenv("NO_PRUNE_TOKEN_CAP", "6000"))
N_CANDIDATES = int(os.getenv("N_CANDIDATES", "600"))


def _cosine_topk(q_emb, cand_emb, k):
    if len(cand_emb) == 0:
        return []
    sims = cand_emb @ q_emb / (
        np.linalg.norm(cand_emb, axis=1) * np.linalg.norm(q_emb) + 1e-9
    )
    order = np.argsort(-sims)[:k]
    return order.tolist()


class KGQAExample:
    """Precomputes per-question artifacts once; runs any config cheaply."""

    def __init__(self, row: dict):
        self.question: str = row["question"]
        self.gold: list[str] = row["answer"]
        self.encoder = get_encoder()
        self.graph = build_graph(row["graph"])
        self.anchors = link_entities(self.graph, row.get("q_entity", []))

        # Linearize every edge once; cache an index triple-string -> embedding row.
        self._edges = all_edges(self.graph)
        self._edge_strs = linearize(self.graph, self._edges)
        self._str_to_idx = {s: i for i, s in enumerate(self._edge_strs)}
        if self._edge_strs:
            self._edge_emb = np.asarray(
                self.encoder.encode(self._edge_strs, batch_size=256, show_progress_bar=False),
                dtype=np.float32,
            )
        else:
            self._edge_emb = np.zeros((0, 384), dtype=np.float32)
        self._q_emb_cache: dict[str, np.ndarray] = {}
        self._subq: list[str] | None = None  # cached decomposition

    def _decompose(self) -> list[str]:
        if self._subq is None:
            self._subq = llm.decompose(self.question)
        return self._subq

    def _qemb(self, text: str) -> np.ndarray:
        if text not in self._q_emb_cache:
            self._q_emb_cache[text] = np.asarray(
                self.encoder.encode([text], show_progress_bar=False)[0], dtype=np.float32
            )
        return self._q_emb_cache[text]

    def _candidate_strings(self, cfg: Config) -> tuple[list[str], int]:
        """
        Stage 2-3: build the candidate triple-string pool for this config.
        Returns (candidates, plan_size) — plan_size drives the adaptive budget.
        """
        plan_size = 1

        if cfg.retrieval == "dense":
            # Dense RAG baseline: rank the whole flat edge set by bi-encoder
            # similarity to the question. No anchors, no typed primitives, no
            # multi-hop traversal — only vector search over the same evidence.
            top = _cosine_topk(self._qemb(self.question), self._edge_emb, N_CANDIDATES)
            return ([self._edge_strs[i] for i in top], plan_size)

        if not cfg.use_typed:
            cand = list(self._edge_strs)  # flat: the whole subgraph
        else:
            sub_qs = self._decompose() if cfg.use_decomposition else [self.question]
            plan_size = len(sub_qs)
            edges: list[tuple[str, str, str]] = []
            seen: set[tuple[str, str, str]] = set()
            for sq in sub_qs:
                for tri in typed_retrieve(self.graph, self.anchors, sq, self.encoder):
                    if tri not in seen:
                        seen.add(tri)
                        edges.append(tri)
            cand = linearize(self.graph, edges)

        # Bi-encoder recall filter: keep the N most question-relevant candidates.
        if len(cand) > N_CANDIDATES:
            idx = [self._str_to_idx[s] for s in cand if s in self._str_to_idx]
            emb = self._edge_emb[idx] if idx else np.zeros((0, self._edge_emb.shape[1]))
            top = _cosine_topk(self._qemb(self.question), emb, N_CANDIDATES)
            cand = [cand[i] for i in top] if top else cand[:N_CANDIDATES]
        return cand, plan_size

    def run(self, cfg: Config) -> dict:
        llm.reset_counters()
        t0 = time.time()
        if cfg is IO_CONFIG:
            out, pred = llm.answer_no_kg(self.question)
            counters = llm.get_counters()
            return {"config": cfg.name, "answer_text": out, "pred": pred,
                    "n_candidates": 0, "n_context": 0, "context_tokens": 0,
                    "full_tokens": 0, "token_savings": 0.0, "plan_size": 0,
                    # A parametric answer cites nothing and is grounded in
                    # nothing retrievable — recorded explicitly so the
                    # provenance columns are not silently blank.
                    "n_cited": 0, "faithfulness": None, "groundedness": 0.0,
                    "cascaded": False, "source": "parametric",
                    "prompt_policy": "n/a",
                    "api_errors": counters.get("api_errors", 0),
                    "latency_s": round(time.time() - t0, 2), **counters}

        cand, plan_size = self._candidate_strings(cfg)

        if cfg.use_pruning:
            context, stats = prune(
                cand, self.question,
                plan_size=plan_size,
                legacy=cfg.legacy_pruner,
            )
            full_tokens = stats["full_tokens"]
            ctx_tokens = stats["pruned_tokens"]
            savings = stats["token_savings"]
        else:
            # No CE pruning: take the recall-ordered pool up to a larger hard cap.
            context, used = [], 0
            for t in cand:
                c = _estimate_tokens(t)
                if used + c > NO_PRUNE_CAP:
                    break
                context.append(t)
                used += c
            full_tokens = sum(_estimate_tokens(t) for t in cand)
            ctx_tokens = used
            savings = round((full_tokens - ctx_tokens) / max(full_tokens, 1), 3)

        out, pred, cited, source = llm.answer_with_citations(
            self.question, context, prompt_policy=cfg.prompt_policy)
        n_invalid = llm.count_invalid_citations(out, context)

        cascaded = False
        if cfg.use_cascade and not pred:
            # Abstention fallback. Routed on emptiness of the KG-grounded
            # prediction alone — no gold answer is consulted — so this is a
            # deployable policy, not an oracle. The provenance fields below
            # stay at their grounded values so a cascaded answer is never
            # counted as KG-supported.
            out_io, pred_io = llm.answer_no_kg(self.question)
            if pred_io:
                cascaded = True
                out, pred = out_io, pred_io

        counters = llm.get_counters()
        return {
            "config": cfg.name, "answer_text": out, "pred": pred,
            "n_candidates": len(cand), "n_context": len(context),
            "context_tokens": ctx_tokens, "full_tokens": full_tokens,
            "token_savings": savings, "plan_size": plan_size,
            "n_cited": len(cited), "source": source,
            "prompt_policy": cfg.prompt_policy,
            "api_errors": counters.get("api_errors", 0),
            "faithfulness": None if cascaded else bench_metrics.citation_faithfulness(
                cited, context, n_invalid),
            "groundedness": 0.0 if cascaded else bench_metrics.answer_groundedness(
                pred, context),
            "cascaded": cascaded,
            "latency_s": round(time.time() - t0, 2), **counters,
        }
