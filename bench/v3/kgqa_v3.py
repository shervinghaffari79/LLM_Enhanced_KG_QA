"""
v3 experiments on the HDQA side (separate implementation, reuses the audited v2 harness only as a library):

  exp8  Path-Preserving Adaptive Pruning (PPAP) vs the shipped cross-encoder top-k pruner, at MATCHED token budgets.
        Weights chosen on a DEV split by gold-in-context only (no answer model), frozen, then evaluated on held-out TEST
        items (CWQ items 200..400, MetaQA 2/3-hop seed 13) with the strict policy.
  exp9  Evidence-aware source selection: an evidence-sufficiency predictor built only from retrieval features chooses between
        strict / complementary / parametric / abstain.  Thresholds fitted on DEV (WebQSP+CWQ items 400..500), frozen, then
        evaluated on TEST (items 200..400).  Compared against strict, complementary, parametric-only, strict->IO fallback and
        the strict->complementary cascade.

    python bench/v3/kgqa_v3.py --only exp8 --outdir /content/results_v3 --workers 4 --encoder-device cuda
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "bench"))

from bench import data, metrics as bench_metrics                         # noqa: E402
from bench import colab_qwen_kgqa as K                                   # noqa: E402
from bench.freebase_graph import build_graph, link_entities, linearize, typed_retrieve   # noqa: E402
from bench.v3.ppap import PPAPParams, ce_topk, ppap_select, prepare, param_grid          # noqa: E402


# ---------------------------------------------------------------------------------------------------------------
def prep_item(row: dict, hops: int = 2, decompose: bool = True) -> dict:
    """Decompose, retrieve the candidate pool exactly as the shipped relation-guided path does (but stop before pruning),
    and score every candidate with the cross-encoder against the question and each sub-question."""
    q, gold = row["question"], row["answer"]
    g = build_graph(row["graph"])
    anchors = link_entities(g, row.get("q_entity", []))
    sub_qs, d_meta = K._decompose_qwen(q) if decompose else ([q], {})
    seen, edges = set(), []
    for sq in sub_qs:
        with K._bi_lock:
            tris = typed_retrieve(g, anchors, sq, K._bi_encoder, hops=hops, max_rel_per_node=12, max_triples=800)
        for t in tris:
            if t not in seen:
                seen.add(t)
                edges.append(t)
    cands = linearize(g, edges)
    n_ret = len(cands)
    if len(cands) > K.N_CANDIDATES:
        with K._bi_lock:
            q_emb = np.asarray(K._bi_encoder.encode([q], show_progress_bar=False)[0], dtype=np.float32)
            c_emb = np.asarray(K._bi_encoder.encode(cands, batch_size=256, show_progress_bar=False), dtype=np.float32)
        top = K._cosine_topk(q_emb, c_emb, K.N_CANDIDATES)
        cands = [cands[i] for i in top]
    with K._ce_lock:
        s_q = np.asarray(K._ce_encoder.predict([(q, t) for t in cands]).tolist()) if cands else np.zeros(0)
        s_sub = None
        if len(sub_qs) > 1 and cands:
            s_sub = np.stack([np.asarray(K._ce_encoder.predict([(sq, t) for t in cands]).tolist()) for sq in sub_qs])
    return {"row": row, "q": q, "gold": gold, "anchors": anchors, "sub_qs": sub_qs, "d_meta": d_meta,
            "cands": cands, "n_ret": n_ret, "s_q": s_q, "s_sub": s_sub}


def _ctx_stats(ctx: list[str], gold: list[str]) -> dict:
    return {"context_tokens": sum(K._est_tokens(t) for t in ctx), "n_context": len(ctx), "gold_in_context": K._gold_in_strs(gold, ctx)}


# ---------------------------------------------------------------------------------------------------------------
# Exp 8
# ---------------------------------------------------------------------------------------------------------------
def _dev_sets(n_cwq: int, n_meta: int, n_meta_test: int = 100):
    dev = [("cwq", 2, r) for r in data.sample("cwq", 400 + n_cwq, seed=13)[400:]]
    for hop in (2, 3):
        test_ids = {r["id"] for r in data.sample_metaqa(hop, n_meta_test, seed=13)}
        pool = [r for r in data.sample_metaqa(hop, n_meta + n_meta_test + 20, seed=29) if r["id"] not in test_ids]
        dev += [(f"metaqa{hop}", hop, r) for r in pool[:n_meta]]       # dev MetaQA items never overlap the test items
    return dev


def tune_ppap(outdir: Path, n_cwq: int = 120, n_meta: int = 40, workers: int = 4, n_meta_test: int = 100) -> PPAPParams:
    print(f"\n=== EXP 8 / DEV: tuning PPAP weights on gold-in-context (CWQ {n_cwq}, MetaQA 2/3-hop {n_meta} each) ===", flush=True)
    t0 = time.time()
    dev = _dev_sets(n_cwq, n_meta, n_meta_test)
    budgets = (600, 1000)
    grid = param_grid()

    def one(item):
        name, hops, row = item
        P = prep_item(row, hops=hops)
        prep = prepare(P["cands"], P["s_q"], P["s_sub"], P["anchors"], K._est_tokens) if P["cands"] else None
        out = {"ds": name, "base": {}, "grid": {}}
        for b in budgets:
            out["base"][b] = _ctx_stats(ce_topk(P["cands"], P["s_q"], b, K._est_tokens), P["gold"])
            for gi, prm in enumerate(grid):
                ctx = ppap_select(P["cands"], P["s_q"], P["s_sub"], P["anchors"], b, K._est_tokens, prm, prep=prep) if prep else []
                out["grid"][(gi, b)] = _ctx_stats(ctx, P["gold"])
        return out

    res = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        for i, r in enumerate(ex.map(one, dev), 1):
            res.append(r)
            if i % 20 == 0 or i == len(dev):
                print(f"  [exp8 dev] {i}/{len(dev)} ({time.time()-t0:.0f}s)", flush=True)

    def score(get):   # mean gold-in-context (%) averaged over the three dev strata, then over budgets
        per = {}
        for ds in {r["ds"] for r in res}:
            sub = [r for r in res if r["ds"] == ds]
            per[ds] = float(np.mean([get(r, b)["gold_in_context"] for r in sub for b in budgets])) * 100
        return float(np.mean(list(per.values()))), per
    base_score, base_per = score(lambda r, b: r["base"][b])
    table = []
    for gi, prm in enumerate(grid):
        sc, per = score(lambda r, b, gi=gi: r["grid"][(gi, b)])
        tok = float(np.mean([r["grid"][(gi, b)]["context_tokens"] for r in res for b in budgets]))
        table.append({"params": prm.as_dict(), "dev_gold_in_context": round(sc, 2), "per_stratum": {k: round(v, 1) for k, v in per.items()}, "avg_tokens": round(tok, 1)})
    best_i = int(np.argmax([t["dev_gold_in_context"] - 1e-6 * t["avg_tokens"] for t in table]))
    best = grid[best_i]
    out = {"n_dev": len(dev), "budgets": list(budgets), "baseline_ce_topk": {"dev_gold_in_context": round(base_score, 2), "per_stratum": {k: round(v, 1) for k, v in base_per.items()}},
           "grid": table, "chosen": best.as_dict(), "chosen_index": best_i}
    (outdir / "v3_exp8_dev_grid.json").write_text(json.dumps(out, indent=1))
    print(f"  baseline CE top-k dev gold-in-context {base_score:.1f} | chosen {best.as_dict()} -> {table[best_i]['dev_gold_in_context']} | frozen.", flush=True)
    return best


def run_exp8_ppap(outdir: Path, n_cwq: int = 200, n_meta: int = 100, workers: int = 4, n_dev_cwq: int = 120, n_dev_meta: int = 40,
                  no_answer: bool = False, reuse_dev: str = ""):
    """no_answer: retrieval-only TEST (gold-in-context / tokens; the pre-registered primary family needs no reader).
    reuse_dev: path of a finished v3_exp8_dev_grid.json; its frozen `chosen` configuration is used and DEV is not re-run."""
    if reuse_dev and Path(reuse_dev).exists():
        g = json.loads(Path(reuse_dev).read_text())
        prm = PPAPParams(**g["chosen"])
        print(f"\n=== EXP 8 / DEV: re-using the frozen configuration from {reuse_dev} (n_dev={g.get('n_dev')}; CE top-k "
              f"{g['baseline_ce_topk']['dev_gold_in_context']} vs chosen {g['grid'][g['chosen_index']]['dev_gold_in_context']}) ===", flush=True)
    else:
        prm = tune_ppap(outdir, n_dev_cwq, n_dev_meta, workers, n_meta)
    print(f"\n=== EXP 8 / TEST: PPAP{prm.as_dict()} vs CE top-k, {'RETRIEVAL-ONLY (gold-in-context, no reader)' if no_answer else 'strict policy'} ===", flush=True)
    budgets = ("adaptive", 600, 1000)
    arms = [f"{sel} @{b}" for b in budgets for sel in ("CE-topk", "PPAP")]

    def run_set(rows, hops, label):
        t0 = time.time()

        def one(row):
            P = prep_item(row, hops=hops)
            prep = prepare(P["cands"], P["s_q"], P["s_sub"], P["anchors"], K._est_tokens) if P["cands"] else None
            B_ad = K._adaptive_budget(len(P["sub_qs"]))
            res = {}
            for b in budgets:
                B = B_ad if b == "adaptive" else b
                for sel in ("CE-topk", "PPAP"):
                    if sel == "CE-topk":
                        ctx = ce_topk(P["cands"], P["s_q"], B, K._est_tokens)
                    else:
                        ctx = ppap_select(P["cands"], P["s_q"], P["s_sub"], P["anchors"], B, K._est_tokens, prm, prep=prep) if prep else []
                    ans = {} if no_answer else K._answer_cfg(P["q"], P["gold"], ctx, policy="strict", decomp_meta=P["d_meta"] if len(P["sub_qs"]) > 1 else None)
                    res[f"{sel} @{b}"] = {**ans, **_ctx_stats(ctx, P["gold"]), "n_retrieved": P["n_ret"], "plan_size": len(P["sub_qs"]), "budget": B}
            return {"id": row["id"], "question": P["q"], "gold": P["gold"], "sub_questions": P["sub_qs"], "results": res}
        recs = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
            for i, rec in enumerate(ex.map(one, rows), 1):
                recs.append(rec)
                if i % 25 == 0 or i == len(rows):
                    print(f"  [exp8 {label}] {i}/{len(rows)} ({time.time()-t0:.0f}s)", flush=True)
        if no_answer:
            summ = {a: {"acc": None, "gold_recall_context": round(100 * float(np.mean([r["results"][a]["gold_in_context"] for r in recs])), 1),
                        "avg_context_tokens": round(float(np.mean([r["results"][a]["context_tokens"] for r in recs])), 1)} for a in arms}
        else:
            summ = K._summarize_records(recs, arms)
        return {"n": len(recs), "summary": summ, "per_question": recs}

    out = {"model": K._vllm_model, "mode": "retrieval_only" if no_answer else "full", "ppap_params": prm.as_dict(), "sets": {}}
    out["sets"]["cwq_test"] = run_set(data.sample("cwq", 200 + n_cwq, seed=13)[200:], 2, "cwq")
    for hop in (2, 3):
        out["sets"][f"metaqa{hop}_test"] = run_set(data.sample_metaqa(hop, n_meta, seed=13), hop, f"metaqa{hop}")
        (outdir / "v3_exp8_ppap.json").write_text(json.dumps(out, indent=1))
    (outdir / "v3_exp8_ppap.json").write_text(json.dumps(out, indent=1))
    for k, v in out["sets"].items():
        for a in arms:
            acc = v['summary'][a]['acc']
            print(f"    {k:12s} {a:20s} acc={'n/a' if acc is None else format(acc, '5.1f')} ctx_recall={v['summary'][a].get('gold_recall_context')} tok={v['summary'][a]['avg_context_tokens']}", flush=True)
    return out


# ---------------------------------------------------------------------------------------------------------------
# Exp 9: evidence-aware source selection
# ---------------------------------------------------------------------------------------------------------------
FEATS = ["top1", "top3_mean", "margin", "subq_min", "subq_mean", "anchor_conn", "chain_avail", "n_sel", "plan", "conflict", "anchors_found", "anchor_miss"]


def sufficiency_features(P: dict, ctx: list[str]) -> list[float]:
    """Independently measurable retrieval features (no answer-model signal)."""
    idx = {c: i for i, c in enumerate(P["cands"])}
    sel = [idx[c] for c in ctx if c in idx]
    s = P["s_q"][sel] if sel else np.array([-10.0])
    top = np.sort(s)[::-1]
    top1 = float(top[0])
    top3 = float(top[:3].mean())
    margin = float(top[0] - top[:5].mean())
    if P["s_sub"] is not None and sel:
        mx = P["s_sub"][:, sel].max(axis=1)
        subq_min, subq_mean = float(mx.min()), float(mx.mean())
    else:
        subq_min = subq_mean = top1
    A = {a.lower() for a in P["anchors"]}
    from bench.v3.ppap import parse_triple
    tri = [parse_triple(c) for c in ctx]
    tri = [t for t in tri if t]
    touch = [t for t in tri if t[0].lower() in A or t[2].lower() in A]
    anchor_conn = len(touch) / max(len(tri), 1)
    reach = set(A)
    for t in touch:
        reach |= {t[0].lower(), t[2].lower()}
    chain2 = any((t[0].lower() in reach or t[2].lower() in reach) and t not in touch for t in tri)
    chain_avail = 1.0 if (chain2 or len(P["sub_qs"]) == 1) and touch else 0.0
    hr: dict = {}
    for t in tri:
        hr.setdefault((t[0].lower(), t[1].lower()), set()).add(t[2].lower())
    conflict = sum(1 for v in hr.values() if len(v) > 1) / max(len(hr), 1)
    return [top1, top3, margin, subq_min, subq_mean, anchor_conn, chain_avail, float(len(tri)), float(len(P["sub_qs"])), conflict,
            1.0 if A else 0.0, 0.0 if (touch or not A) else 1.0]


def fit_logistic(X: np.ndarray, y: np.ndarray, l2: float = 1.0, iters: int = 3000, lr: float = 0.1):
    mu, sd = X.mean(0), X.std(0) + 1e-6
    Z = (X - mu) / sd
    w, b = np.zeros(Z.shape[1]), 0.0
    for _ in range(iters):
        p = 1 / (1 + np.exp(-(Z @ w + b)))
        g = Z.T @ (p - y) / len(y) + l2 * w / len(y)
        w -= lr * g
        b -= lr * float((p - y).mean())
    return {"w": w.tolist(), "b": b, "mu": mu.tolist(), "sd": sd.tolist()}


def predict_logistic(m: dict, X: np.ndarray) -> np.ndarray:
    Z = (X - np.array(m["mu"])) / np.array(m["sd"])
    return 1 / (1 + np.exp(-(Z @ np.array(m["w"]) + m["b"])))


def _auc(p, y):
    pos, neg = p[y == 1], p[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    return float(np.mean([(a > b) + 0.5 * (a == b) for a in pos for b in neg]))


def policy_outcome(items: list[dict], choose) -> dict:
    """items: stored per-question dicts with answers io/strict/comp and p_hat.  choose(item) -> (answer_dict or None, calls)."""
    n = len(items)
    hits = ans = non_graph = calls = toks = 0
    wrong = 0
    for it in items:
        a, c, tk = choose(it)
        calls += c
        toks += tk
        if a is None or not a.get("pred"):
            continue
        ans += 1
        hits += a["hit"]
        wrong += 1 - a["hit"]
        if a.get("source") not in ("graph",):
            non_graph += 1
    return {"n": n, "acc": round(100 * hits / n, 1), "coverage": round(100 * ans / n, 1), "selective_acc": round(100 * hits / max(ans, 1), 1),
            "wrong_answer_rate": round(100 * wrong / n, 1), "non_graph_answer_rate": round(100 * non_graph / n, 1),
            "avg_llm_calls": round(calls / n, 2), "avg_answer_input_tokens": round(toks / n, 1)}


def build_policies(thr_hi: float, thr_lo: float, low_action: str):
    def evidence_aware(it):
        p = it["p_hat"]
        s, c, io = it["strict"], it["comp"], it["io"]
        if p >= thr_hi:
            if s.get("pred"):
                return s, 1, s["input_tokens"]
            return c, 2, s["input_tokens"] + c["input_tokens"]       # strict abstained -> complementary
        if p >= thr_lo:
            return c, 1, c["input_tokens"]
        if low_action == "io":
            return io, 1, io["input_tokens"]
        return None, 0, 0                                              # abstain (no additional LLM call)
    return evidence_aware


FIXED_POLICIES = {
    "strict": lambda it: (it["strict"], 1, it["strict"]["input_tokens"]),
    "complementary": lambda it: (it["comp"], 1, it["comp"]["input_tokens"]),
    "parametric-only (IO)": lambda it: (it["io"], 1, it["io"]["input_tokens"]),
    "strict -> parametric fallback": lambda it: (it["strict"], 1, it["strict"]["input_tokens"]) if it["strict"].get("pred") else (it["io"], 2, it["strict"]["input_tokens"] + it["io"]["input_tokens"]),
    "cascade strict -> complementary": lambda it: (it["strict"], 1, it["strict"]["input_tokens"]) if it["strict"].get("pred") else (it["comp"], 2, it["strict"]["input_tokens"] + it["comp"]["input_tokens"]),
}


def run_exp9_policy(outdir: Path, n_dev: int = 100, n_test: int = 200, workers: int = 4):
    print("\n=== EXP 9: evidence-aware source selection (dev -> freeze -> test) ===", flush=True)
    t0 = time.time()

    def collect(dataset, lo, hi, label):
        rows = data.sample(dataset, hi, seed=13)[lo:]

        def one(row):
            P = prep_item(row, hops=2)
            B = K._adaptive_budget(len(P["sub_qs"]))
            ctx = ce_topk(P["cands"], P["s_q"], B, K._est_tokens)
            feats = sufficiency_features(P, ctx)
            st = _ctx_stats(ctx, P["gold"])
            io = K._answer_cfg(P["q"], P["gold"], [], policy="io")
            sa = K._answer_cfg(P["q"], P["gold"], ctx, policy="strict", decomp_meta=P["d_meta"] if len(P["sub_qs"]) > 1 else None)
            ca = K._answer_cfg(P["q"], P["gold"], ctx, policy="complementary", decomp_meta=P["d_meta"] if len(P["sub_qs"]) > 1 else None)
            return {"id": row["id"], "dataset": dataset, "question": P["q"], "plan": len(P["sub_qs"]), "feats": feats, "io": io, "strict": sa, "comp": ca, **st}
        out = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
            for i, rec in enumerate(ex.map(one, rows), 1):
                out.append(rec)
                if i % 25 == 0 or i == len(rows):
                    print(f"  [exp9 {label}] {i}/{len(rows)} ({time.time()-t0:.0f}s)", flush=True)
        return out

    dev = collect("cwq", 400, 400 + n_dev, "dev-cwq") + collect("webqsp", 400, 400 + n_dev, "dev-webqsp")
    test = collect("cwq", 200, 200 + n_test, "test-cwq") + collect("webqsp", 200, 200 + n_test, "test-webqsp")
    Xd = np.array([d["feats"] for d in dev]); yd = np.array([d["strict"]["hit"] for d in dev], dtype=float)
    model = fit_logistic(Xd, yd)
    for d in dev:
        d["p_hat"] = float(predict_logistic(model, np.array([d["feats"]]))[0])
    for d in test:
        d["p_hat"] = float(predict_logistic(model, np.array([d["feats"]]))[0])
    auc_dev = _auc(np.array([d["p_hat"] for d in dev]), yd)
    yt = np.array([d["strict"]["hit"] for d in test])
    auc_test = _auc(np.array([d["p_hat"] for d in test]), yt)
    # threshold selection on DEV only: maximise accuracy (io-fallback variant) or utility = acc - 0.5 * wrong-rate (abstain variant)
    qs = sorted({round(float(q), 4) for q in np.quantile([d["p_hat"] for d in dev], np.linspace(0, 1, 21))})
    best = {}
    for low_action in ("io", "abstain"):
        bs, bcfg = -1e9, None
        for lo in qs:
            for hi in qs:
                if hi < lo:
                    continue
                r = policy_outcome(dev, build_policies(hi, lo, low_action))
                u = r["acc"] if low_action == "io" else r["acc"] - 0.5 * r["wrong_answer_rate"]
                if u > bs + 1e-9:
                    bs, bcfg = u, (hi, lo)
        best[low_action] = {"thr_hi": bcfg[0], "thr_lo": bcfg[1], "dev_objective": round(bs, 2)}
    result = {"model": K._vllm_model, "features": FEATS, "logistic": model, "auc_dev": auc_dev, "auc_test": auc_test,
              "thresholds_frozen_on_dev": best, "dev_policies": {}, "test_policies": {}, "by_dataset_test": {}}

    def evaluate(items, store):
        for name, f in FIXED_POLICIES.items():
            store[name] = policy_outcome(items, f)
        for la, label in (("io", "evidence-aware (low -> parametric)"), ("abstain", "evidence-aware (low -> abstain)")):
            c = best[la]
            store[label] = {**policy_outcome(items, build_policies(c["thr_hi"], c["thr_lo"], la)), "thresholds": c}
    evaluate(dev, result["dev_policies"])
    evaluate(test, result["test_policies"])
    for ds in ("cwq", "webqsp"):
        result["by_dataset_test"][ds] = {}
        evaluate([t for t in test if t["dataset"] == ds], result["by_dataset_test"][ds])
    result["items_test"] = test
    result["items_dev"] = dev
    (outdir / "v3_exp9_policy.json").write_text(json.dumps(result, indent=1))
    print(f"  AUC(dev)={auc_dev:.3f} AUC(test)={auc_test:.3f}; frozen {best}", flush=True)
    for k, v in result["test_policies"].items():
        print(f"    {k:42s} acc={v['acc']:5.1f} cov={v['coverage']:5.1f} sel={v['selective_acc']:5.1f} wrong={v['wrong_answer_rate']:5.1f} calls={v['avg_llm_calls']}", flush=True)
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--model", default="Qwen/Qwen3.8-27B")
    ap.add_argument("--encoder-device", default="cpu")
    ap.add_argument("--outdir", default="/content/results_v3")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--only", default="exp8,exp9")
    ap.add_argument("--n-cwq", type=int, default=200)
    ap.add_argument("--n-meta", type=int, default=100)
    ap.add_argument("--n-dev-cwq", type=int, default=120)
    ap.add_argument("--n-dev-meta", type=int, default=40)
    ap.add_argument("--n-dev", type=int, default=100)
    ap.add_argument("--n-test", type=int, default=200)
    ap.add_argument("--exp8-no-answer", action="store_true", help="exp8 TEST retrieval-only: gold-in-context and tokens, no reader calls")
    ap.add_argument("--exp8-reuse-dev", default="", help="path of a finished v3_exp8_dev_grid.json; use its frozen configuration, skip DEV")
    a = ap.parse_args()
    outdir = Path(a.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    K.init_models(a.base_url, a.model, device=a.encoder_device)
    want = {x.strip() for x in a.only.split(",")}
    if "exp8" in want:
        run_exp8_ppap(outdir, n_cwq=a.n_cwq, n_meta=a.n_meta, workers=a.workers, n_dev_cwq=a.n_dev_cwq, n_dev_meta=a.n_dev_meta,
                      no_answer=a.exp8_no_answer, reuse_dev=a.exp8_reuse_dev)
    if "exp9" in want:
        run_exp9_policy(outdir, n_dev=a.n_dev, n_test=a.n_test, workers=a.workers)
    print("\n[V3 KGQA COMPLETE]")


if __name__ == "__main__":
    main()
