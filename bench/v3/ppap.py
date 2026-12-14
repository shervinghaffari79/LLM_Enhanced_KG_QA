"""
Path-Preserving Adaptive Pruning (PPAP): budgeted, structure-aware evidence selection over linearised triples.

Baseline (shipped): rank triples independently by cross-encoder score, fill the token budget top-down. A triple that is
only a *bridge* between two reasoning steps (e.g. "SpaceX | founded by | Elon Musk" when the question asks for the
founder's university) scores low on its own and is dropped, so the chain breaks.

PPAP selects S greedily by marginal utility per token under  sum_{e in S} tokens(e) <= B :

    u(e | S) = a*R(e) + b*C(e | S) + g*Q(e | S) + d*Bridge(e) - lam*D(e | S)

    R      question relevance of the triple (cross-encoder, min-max normalised within the candidate pool)
    C      1 if the triple touches a topic entity or a node already connected to one through S (path completeness)
    Q      marginal gain in sub-question coverage: mean_j max(0, s_j(e) - max_{e' in S} s_j(e'))
    Bridge best relevance of any *other* candidate triple sharing an endpoint with e (credit for enabling the next hop)
    D      1 if S already holds >= max_same triples with the same (head, relation) (fan-out / near-duplicate penalty)

Weights are chosen on a DEV split (gold-in-context only, no answer model) and frozen before test evaluation.
No gold labels, no answer-model calls and no oracle information enter the selector.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
import numpy as np


@dataclass(frozen=True)
class PPAPParams:
    alpha: float = 1.0
    beta: float = 0.5
    gamma: float = 0.5
    delta: float = 0.5
    lam: float = 0.5
    max_same: int = 3

    def as_dict(self):
        return asdict(self)


def parse_triple(s: str):
    parts = s.split(" | ")
    if len(parts) < 3:
        return None
    return parts[0], " | ".join(parts[1:-1]), parts[-1]


def norm01(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    if x.size == 0:
        return x
    lo, hi = np.percentile(x, [5, 99])
    if hi - lo < 1e-9:
        return np.zeros_like(x)
    return np.clip((x - lo) / (hi - lo), 0.0, 1.0)


def ce_topk(cands: list[str], s_q: np.ndarray, budget: int, est_tokens) -> list[str]:
    """Shipped selector (identical to colab_qwen_kgqa._prune's selection loop), given precomputed scores."""
    order = np.argsort(-np.asarray(s_q))
    kept, used = [], 0
    for i in order:
        c = est_tokens(cands[i])
        if used + c <= budget:
            kept.append(cands[i])
            used += c
    return kept


def ppap_select(cands: list[str], s_q: np.ndarray, s_sub: np.ndarray | None, anchors: list[str], budget: int,
                est_tokens, p: PPAPParams = PPAPParams(), prep: dict | None = None) -> list[str]:
    """Greedy marginal-utility-per-token selection. `prep` (from `prepare`) caches the structure so a parameter grid is cheap."""
    n = len(cands)
    if n == 0:
        return []
    P = prep or prepare(cands, s_q, s_sub, anchors, est_tokens)
    r, sj, tok, hid, tid, hrid, bridge = P["r"], P["sj"], P["tok"], P["hid"], P["tid"], P["hrid"], P["bridge"]
    reach = P["reach0"].copy()
    cov = np.zeros(sj.shape[0]) if sj is not None else None
    cnt = np.zeros(P["n_hr"], dtype=np.int32)
    taken = np.zeros(n, dtype=bool)
    selected: list[int] = []
    used = 0.0
    while True:
        conn = (reach[hid] | reach[tid]).astype(np.float64)
        qg = np.maximum(sj - cov[:, None], 0.0).mean(axis=0) if sj is not None else 0.0
        red = (cnt[hrid] >= p.max_same).astype(np.float64)
        u = p.alpha * r + p.beta * conn + p.gamma * qg + p.delta * bridge - p.lam * red
        ratio = u / tok
        ratio[taken] = -np.inf
        ratio[used + tok > budget] = -np.inf
        i = int(np.argmax(ratio))
        if not np.isfinite(ratio[i]) or u[i] <= 0:
            break
        taken[i] = True
        selected.append(i)
        used += tok[i]
        if conn[i] > 0:           # the triple extends the connected component rooted at the topic entities
            reach[hid[i]] = True
            reach[tid[i]] = True
        if sj is not None:
            cov = np.maximum(cov, sj[:, i])
        cnt[hrid[i]] += 1
    return [cands[i] for i in selected]


def prepare(cands: list[str], s_q: np.ndarray, s_sub: np.ndarray | None, anchors: list[str], est_tokens) -> dict:
    n = len(cands)
    r = norm01(s_q)
    sj = np.stack([norm01(s_sub[j]) for j in range(s_sub.shape[0])]) if (s_sub is not None and s_sub.shape[0] > 1) else None
    tok = np.array([max(est_tokens(c), 1) for c in cands], dtype=np.float64)
    node_id: dict[str, int] = {}
    hr_id: dict[tuple, int] = {}

    def nid(x):
        return node_id.setdefault(x, len(node_id))
    hid = np.zeros(n, dtype=np.int64); tid = np.zeros(n, dtype=np.int64); hrid = np.zeros(n, dtype=np.int64)
    for i, c in enumerate(cands):
        t = parse_triple(c)
        h, rl, tl = (t[0].lower(), t[1].lower(), t[2].lower()) if t else (f"__h{i}", f"__r{i}", f"__t{i}")
        hid[i], tid[i] = nid(h), nid(tl)
        hrid[i] = hr_id.setdefault((h, rl), len(hr_id))
    for a in anchors:
        nid(a.lower())
    inc: dict[int, list[int]] = {}
    for i in range(n):
        inc.setdefault(int(hid[i]), []).append(i)
        inc.setdefault(int(tid[i]), []).append(i)
    top2 = {nd: sorted(((r[i], i) for i in idxs), reverse=True)[:2] for nd, idxs in inc.items()}
    bridge = np.zeros(n)
    for i in range(n):
        best = 0.0
        for nd in (int(hid[i]), int(tid[i])):
            for val, k in top2.get(nd, []):
                if k != i:
                    best = max(best, val)
                    break
        bridge[i] = best
    reach0 = np.zeros(len(node_id), dtype=bool)
    for a in anchors:
        reach0[node_id[a.lower()]] = True
    return {"r": r, "sj": sj, "tok": tok, "hid": hid, "tid": tid, "hrid": hrid, "bridge": bridge, "reach0": reach0, "n_hr": len(hr_id)}


def param_grid() -> list[PPAPParams]:
    grid = []
    for beta in (0.0, 0.5, 1.0):
        for delta in (0.0, 0.5, 1.0):
            for gamma in (0.0, 0.5):
                for lam in (0.0, 0.5):
                    grid.append(PPAPParams(1.0, beta, gamma, delta, lam))
    return grid
