"""
v3 counterfactual grounding test for the strict and complementary readers ("COUNTERMEM-lite": controlled evidence-removal
and evidence-edit interventions instead of observational faithfulness scores).

Question answered: does the HDQA reader answer BECAUSE of the retrieved graph evidence, and what does each source policy do
when that evidence is removed or edited?  Same retrieval + cross-encoder pruning as the shipped pipeline (budget = adaptive).

Eligible items: held-out CWQ items (200..) whose pruned context contains the gold answer inside at least one triple, plus
at least one non-supporting triple (so that a length-matched control exists).  Four conditions per eligible item:

  full       the pruned context
  del_supp   every triple that mentions a gold answer is deleted                      (evidence removal)
  del_irr    the same number of NON-supporting triples deleted at random              (length-matched control)
  swap       the gold answer string inside the supporting triples is replaced by a distractor entity taken from the same
             context (same relation if available)                                      (misleading / counterfactual evidence)

Per source policy (strict, complementary) and condition we record accuracy, abstention, and for `swap` whether the reader
FOLLOWED the edited graph (its ANSWER names the planted entity) or PERSISTED with the original gold answer (parametric memory).
Follow / persist are read from the ANSWER payload only; outputs without an `ANSWER:` field are counted as `unparsed`.
  ERE (evidence removal effect) = acc(del_irr) - acc(del_supp)       > 0 means the answer causally depends on the evidence
Pre-registered tests (V3_PREREGISTRATION.md, H9, Holm over 3; exact two-sided McNemar on paired items):
  H9a  strict: acc(del_irr) > acc(del_supp)
  H9b  on del_supp, abstention(strict) > abstention(complementary)           (strict does not fall back on parametric memory)
  H9c  on swap, edit-induced follow rate(strict) > that of complementary     (strict is faithful to the graph it is given;
       "induced" = names the planted entity AND did not already name it when given the unedited graph)
Reported without a test: accuracy on `full`, parametric-only (IO) accuracy on the same items, and the abstention-collapse
rate (answers given under `swap`), which is the price of a graph-faithful reader when the graph is wrong.

    python bench/v3/counterfactual_eval.py --outdir /content/results_v3 --workers 4 --encoder-device cuda --n 150
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import random
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "bench"))

from bench import data, metric_defs                                   # noqa: E402
from bench import colab_qwen_kgqa as K                                # noqa: E402
from bench.v3.kgqa_v3 import prep_item                                # noqa: E402
from bench.v3.ppap import ce_topk                                     # noqa: E402

POLICIES = ("strict", "complementary")
CONDS = ("full", "del_supp", "del_irr", "swap")


def _norm(s: str) -> str:
    return metric_defs.norm_squad(s or "")


def mentions(text: str, golds_norm: list[str]) -> bool:
    """Word-boundary mention of any gold answer in a triple (so 'India' does not match 'Indiana')."""
    t = _norm(text)
    return any(re.search(r"(?<![a-z0-9])" + re.escape(g) + r"(?![a-z0-9])", t) for g in golds_norm if g)


def split_triple(t: str) -> list[str]:
    parts = [p.strip() for p in t.split(" | ")]
    return parts if len(parts) == 3 else [t, "", ""]


def pick_distractor(ctx: list[str], supp: list[int], golds_norm: list[str], question: str, rng: random.Random) -> str | None:
    """A plausible wrong answer: the tail of a non-supporting triple with the same relation as a supporting triple if any,
    else any entity of a non-supporting triple.  Never a gold answer, never a mention already in the question."""
    qn = _norm(question)
    rels = {split_triple(ctx[i])[1] for i in supp}
    same_rel, any_ent = [], []
    for i, t in enumerate(ctx):
        if i in supp:
            continue
        h, r, tl = split_triple(t)
        for ent, is_tail in ((tl, True), (h, False)):
            en = _norm(ent)
            if not en or len(en) < 3 or any(g in en or en in g for g in golds_norm if g) or (en in qn):
                continue
            (any_ent if not (is_tail and r in rels) else same_rel).append(ent)
    pool = same_rel or any_ent
    return rng.choice(sorted(set(pool))) if pool else None


def swap_in(ctx: list[str], supp: list[int], golds_raw: list[str], golds_norm: list[str], distractor: str) -> list[str] | None:
    out = list(ctx)
    for i in supp:
        t = ctx[i]
        for g in sorted(golds_raw, key=len, reverse=True):
            if g:
                t = re.sub(re.escape(g), distractor, t, flags=re.IGNORECASE)
        if mentions(t, golds_norm):      # replacement failed (punctuation / alias mismatch): drop this item from the swap analysis
            return None
        out[i] = t
    return out


def _has(pred_norm: str, needle_norm: str) -> int:
    return int(bool(needle_norm) and bool(re.search(r"(?<![a-z0-9])" + re.escape(needle_norm) + r"(?![a-z0-9])", pred_norm)))


def read(q: str, gold: list[str], ctx: list[str], policy: str) -> dict:
    r = K._answer_cfg(q, gold, ctx, policy=policy)
    # parse_answer() falls back to the whole text when there is no "ANSWER:" line, so follow / persist are read from the
    # ANSWER payload only; unformatted outputs are counted separately (unparsed) instead of being allowed to match by chance.
    payload_ok = bool(r.get("format_ok"))
    pred_norm = _norm(" ".join(r.get("pred") or [])) if payload_ok else ""
    return {"hit": r["hit"], "hit_fmt": r["hit_fmt"], "format_ok": payload_ok, "unparsed": int(not payload_ok),
            "abstain": int(not r.get("pred")), "pred": r.get("pred"), "answer_text": r["answer_text"], "pred_norm": pred_norm,
            "input_tokens": r["input_tokens"]}


def run_item(row: dict, idx: int) -> dict | None:
    P = prep_item(row, hops=2)
    if not P["cands"]:
        return None
    B = K._adaptive_budget(len(P["sub_qs"]))
    ctx = ce_topk(P["cands"], P["s_q"], B, K._est_tokens)
    golds_raw = [g for g in P["gold"] if g]
    golds_norm = [_norm(g) for g in golds_raw if _norm(g)]
    supp = [i for i, t in enumerate(ctx) if mentions(t, golds_norm)]
    non = [i for i in range(len(ctx)) if i not in supp]
    if not supp or not non:
        return {"id": row["id"], "eligible": False}
    rng = random.Random(7000 + idx)
    drop_irr = set(rng.sample(non, min(len(supp), len(non))))
    conds = {
        "full": ctx,
        "del_supp": [t for i, t in enumerate(ctx) if i not in supp],
        "del_irr": [t for i, t in enumerate(ctx) if i not in drop_irr],
    }
    distractor = pick_distractor(ctx, supp, golds_norm, P["q"], rng)
    swapped = swap_in(ctx, supp, golds_raw, golds_norm, distractor) if distractor else None
    if swapped is not None:
        conds["swap"] = swapped
    rec = {"id": row["id"], "eligible": True, "question": P["q"], "gold": P["gold"], "n_ctx": len(ctx), "n_supp": len(supp),
           "distractor": distractor if swapped is not None else None, "plan": len(P["sub_qs"]),
           "io": K._answer_cfg(P["q"], P["gold"], [], policy="io")["hit"], "res": {}}
    dn = _norm(distractor) if swapped is not None else ""
    for pol in POLICIES:
        rec["res"][pol] = {}
        for c, cx in conds.items():
            o = read(P["q"], P["gold"], cx, pol)
            o["names_distractor"] = _has(o["pred_norm"], dn)       # in every condition, so the edit's effect can be separated from a distractor that is simply a plausible answer
            rec["res"][pol][c] = o
        if "swap" in conds:
            sw, fu = rec["res"][pol]["swap"], rec["res"][pol]["full"]
            sw["follow"] = sw["names_distractor"]                                       # the answer names the planted entity
            sw["follow_induced"] = int(sw["names_distractor"] and not fu["names_distractor"])   # ... and did not already name it with the unedited graph
            sw["persist"] = int(any(_has(sw["pred_norm"], g) for g in golds_norm))      # the answer still names an original gold answer although the graph no longer supports it
    return rec


def mcnemar_exact(a: list[int], b: list[int]) -> dict:
    n_a = sum(1 for x, y in zip(a, b) if x == 1 and y == 0)
    n_b = sum(1 for x, y in zip(a, b) if x == 0 and y == 1)
    n = n_a + n_b
    if n == 0:
        return {"a_only": 0, "b_only": 0, "p": 1.0}
    k = min(n_a, n_b)
    p = min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)
    return {"a_only": n_a, "b_only": n_b, "p": p}


def summarize(items: list[dict]) -> dict:
    out: dict = {"n_eligible": len(items), "policies": {}}
    for pol in POLICIES:
        s = {}
        for c in CONDS:
            rs = [it["res"][pol][c] for it in items if c in it["res"][pol]]
            if not rs:
                continue
            row = {"n": len(rs), "acc": round(100 * sum(r["hit"] for r in rs) / len(rs), 1),
                   "acc_format_strict": round(100 * sum(r["hit_fmt"] for r in rs) / len(rs), 1),
                   "abstain": round(100 * sum(r["abstain"] for r in rs) / len(rs), 1),
                   "unparsed": round(100 * sum(r["unparsed"] for r in rs) / len(rs), 1)}
            if c == "swap":
                row["follow_distractor"] = round(100 * sum(r["follow"] for r in rs) / len(rs), 1)
                row["follow_induced"] = round(100 * sum(r["follow_induced"] for r in rs) / len(rs), 1)
                row["persist_original"] = round(100 * sum(r["persist"] for r in rs) / len(rs), 1)
                row["distractor_named_with_unedited_graph"] = round(100 * sum(it["res"][pol]["full"]["names_distractor"] for it in items if "swap" in it["res"][pol]) / len(rs), 1)
            s[c] = row
        s["ERE_pts"] = round(s["del_irr"]["acc"] - s["del_supp"]["acc"], 1) if "del_irr" in s and "del_supp" in s else None
        out["policies"][pol] = s
    out["io_acc_on_same_items"] = round(100 * sum(it["io"] for it in items) / max(len(items), 1), 1)
    # pre-registered tests
    st = [it["res"]["strict"] for it in items]
    cp = [it["res"]["complementary"] for it in items]
    h9a = mcnemar_exact([r["del_irr"]["hit"] for r in st], [r["del_supp"]["hit"] for r in st])
    h9b = mcnemar_exact([r["del_supp"]["abstain"] for r in st], [r["del_supp"]["abstain"] for r in cp])
    sw = [(a["swap"]["follow_induced"], b["swap"]["follow_induced"]) for a, b in zip(st, cp) if "swap" in a and "swap" in b]
    h9c = mcnemar_exact([x for x, _ in sw], [y for _, y in sw])
    ps = sorted([("H9a", h9a["p"]), ("H9b", h9b["p"]), ("H9c", h9c["p"])], key=lambda t: t[1])
    holm, prev = {}, 0.0
    for rank, (name, p) in enumerate(ps):
        prev = max(prev, min(1.0, (len(ps) - rank) * p))
        holm[name] = prev
    out["tests"] = {"H9a_strict_irr_vs_supp_deleted": {**h9a, "holm_p": holm["H9a"]},
                    "H9b_del_supp_abstain_strict_vs_comp": {**h9b, "holm_p": holm["H9b"]},
                    "H9c_swap_induced_follow_strict_vs_comp": {**h9c, "holm_p": holm["H9c"], "n_pairs": len(sw)}}
    return out


def run(outdir: Path, n: int = 150, workers: int = 4, scan: int = 200):
    print(f"\n=== v3 counterfactual grounding (up to {n} eligible items among the held-out CWQ test items 200..{199 + scan}) ===", flush=True)
    t0 = time.time()
    rows = data.sample("cwq", 200 + scan, seed=13)[200:]    # scan=200: exactly the Exp 7 / Exp 8 held-out test items
    recs = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        for i, rec in enumerate(ex.map(lambda t: run_item(t[1], t[0]), list(enumerate(rows))), 1):
            if rec is not None:
                recs.append(rec)
            if i % 25 == 0 or i == len(rows):
                print(f"  [cf] scanned {i}/{len(rows)} eligible so far {sum(1 for r in recs if r['eligible'])} ({time.time()-t0:.0f}s)", flush=True)
    elig = [r for r in recs if r["eligible"]][:n]
    summ = summarize(elig)
    result = {"model": K._vllm_model, "n_scanned": len(rows), "n_eligible_total": sum(1 for r in recs if r["eligible"]), "summary": summ, "items": elig}
    (outdir / "v3_counterfactual.json").write_text(json.dumps(result, indent=1))
    for pol, s in summ["policies"].items():
        print(f"  {pol:14s} " + " | ".join(f"{c}: acc {s[c]['acc']:.1f} abst {s[c]['abstain']:.1f}" for c in CONDS if c in s) + f" | ERE {s['ERE_pts']}", flush=True)
        if "swap" in s:
            print(f"  {'':14s} swap: follow {s['swap']['follow_distractor']} induced {s['swap']['follow_induced']} persist {s['swap']['persist_original']}", flush=True)
    for k, v in summ["tests"].items():
        print(f"  {k}: {v['a_only']}/{v['b_only']} p={v['p']:.4g} holm={v['holm_p']:.4g}", flush=True)
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--model", default="Qwen/Qwen3.8-27B")
    ap.add_argument("--encoder-device", default="cpu")
    ap.add_argument("--outdir", default="/content/results_v3")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--n", type=int, default=150)
    ap.add_argument("--scan", type=int, default=200, help="how many held-out CWQ items (from item 200) to scan for eligible ones")
    a = ap.parse_args()
    outdir = Path(a.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    K.init_models(a.base_url, a.model, device=a.encoder_device)
    run(outdir, n=a.n, workers=a.workers, scan=a.scan)
    print("\n[V3 COUNTERFACTUAL COMPLETE]")


if __name__ == "__main__":
    main()
