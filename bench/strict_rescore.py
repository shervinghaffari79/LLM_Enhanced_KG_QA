"""
Offline robustness analyses over the stored v2 results (zero GPU / zero API cost):

  A. STRICT CANONICAL RESCORING.  Every KGQA arm is re-scored from its stored prediction under four conventions
       containment_answer  gold inside (or containing) a parsed answer entity               (the convention of the headline tables)
       wb_payload          `ANSWER:` field is MANDATORY (missing field = 0) and gold must match a parsed entity on word boundaries,
                           i.e. "India" does not match "Indiana"; a gold or an entity that is a whole-word span of the other counts
       em_any_exact        some predicted entity equals some gold entity after SQuAD normalisation
       em_set_strict       the predicted set equals the gold set (KGQAGen's convention)
     and every headline paired contrast is re-tested under each convention (exact two-sided McNemar) so that a verdict that only
     holds under the lenient convention is visible.
  B. CLUSTER-AWARE LoCoMo.  Questions of one conversation share a memory store and are not independent (10 conversations), so the
     DCM-vs-flat contrast is also given as a conversation-level cluster bootstrap, a paired t / sign test on the 10 conversation
     means, and the Kish design effect of the item-level analysis.
  C. POWER.  Exact-McNemar power and minimum detectable effect (80% power, two-sided alpha .05) at the observed sample size and
     discordance rate of every headline contrast, so that a null is reported together with the effects it could not have detected.

    python3 -I bench/strict_rescore.py        # writes results/v2/strict_rescore.json and docs/revision/STRICT_RESCORE_AND_POWER.md
"""
from __future__ import annotations

import json
import math
import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "bench"))

from bench import metric_defs as M            # noqa: E402

R2 = ROOT / "results" / "v2"
CONVS = ("containment_answer", "wb_payload", "em_any_exact", "em_set_strict")


# ---------------------------------------------------------------------------------------------------------------
# scoring
# ---------------------------------------------------------------------------------------------------------------
def _wb(a: str, b: str) -> bool:
    """a occurs in b as a whole-word span (both already normalised)."""
    return bool(a) and bool(re.search(r"(?<![a-z0-9])" + re.escape(a) + r"(?![a-z0-9])", b))


def wb_payload(pred: list[str], gold: list[str], format_ok: bool) -> float:
    if not format_ok:                       # MISSING_ANSWER_FIELD
        return 0.0
    P, G = M._sets(pred, gold)
    return float(any(g == p or _wb(g, p) or _wb(p, g) for g in G for p in P))


def score(rec: dict, gold: list[str]) -> dict:
    pred = rec.get("pred") or []
    fok = bool(rec.get("format_ok", True))
    out = {
        "containment_answer": M.containment_answer(pred, gold),
        "wb_payload": wb_payload(pred, gold, fok),
        "em_any_exact": M.em_any_exact(pred, gold),
        "em_set_strict": M.em_set_strict(pred, gold),
    }
    out["_stored_hit"] = float(rec.get("hit", 0))
    out["_format_ok"] = float(fok)
    out["_answered"] = float(bool(pred))
    return out


# ---------------------------------------------------------------------------------------------------------------
# paired tests / power
# ---------------------------------------------------------------------------------------------------------------
def _binom_two_sided(k: int, n: int) -> float:
    if n == 0:
        return 1.0
    k = min(k, n - k)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def mcnemar_exact(a: list[float], b: list[float]) -> dict:
    n10 = sum(1 for x, y in zip(a, b) if x >= 0.5 > y)
    n01 = sum(1 for x, y in zip(a, b) if y >= 0.5 > x)
    return {"a_only": n10, "b_only": n01, "p": _binom_two_sided(n10, n10 + n01)}


def _log_binom_pmf(k: int, n: int, p: float) -> float:
    if p <= 0.0:
        return 0.0 if k == 0 else -math.inf
    if p >= 1.0:
        return 0.0 if k == n else -math.inf
    return math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1) + k * math.log(p) + (n - k) * math.log1p(-p)


_REJECT: dict[int, list[bool]] = {}


def _reject_table(D: int, alpha: float = 0.05) -> list[bool]:
    if D not in _REJECT:
        _REJECT[D] = [_binom_two_sided(k, D) <= alpha for k in range(D + 1)]
    return _REJECT[D]


def exact_power(n: int, psi: float, delta: float, alpha: float = 0.05) -> float:
    """Exact power of the two-sided exact McNemar test: n pairs, discordance rate psi = p10 + p01, difference delta = p10 - p01."""
    if psi <= 0 or delta <= 0 or delta > psi:
        return 0.0 if delta <= 0 else 1.0
    q = (psi + delta) / (2 * psi)           # P(a-only | discordant)
    tot = 0.0
    for D in range(1, n + 1):
        lp = _log_binom_pmf(D, n, psi)
        if lp < -40:
            continue
        rej = _reject_table(D, alpha)
        pr = sum(math.exp(_log_binom_pmf(k, D, q)) for k in range(D + 1) if rej[k])
        tot += math.exp(lp) * pr
    return min(1.0, tot)


def mde(n: int, psi: float, power: float = 0.8) -> float | None:
    """Smallest delta (in proportion points) detected with the given power; None when even delta = psi is not enough."""
    if psi <= 0:
        return None
    lo, hi = 0.0, psi
    if exact_power(n, psi, hi) < power:
        return None
    for _ in range(18):
        mid = (lo + hi) / 2
        if exact_power(n, psi, mid) >= power:
            hi = mid
        else:
            lo = mid
    return hi


# ---------------------------------------------------------------------------------------------------------------
# A. KGQA rescoring
# ---------------------------------------------------------------------------------------------------------------
def load_sets() -> dict[str, dict]:
    sets = {}
    d = json.load(open(R2 / "qwen_exp1_5_cross_backbone_cot.json"))
    for ds in ("webqsp", "cwq"):
        sets[f"exp1.5 {ds.upper()} (n={d[ds]['n']})"] = {"ref": "containment_answer", "pq": d[ds]["per_question"], "contrasts": [
            ("HDQA-strict", "IO (no-KG)"), ("HDQA-strict", "Dense RAG (matched budget)"), ("HDQA-strict", "No decomposition"),
            ("HDQA-complementary", "IO (no-KG)"), ("HDQA-complementary", "Dense RAG (matched budget)"), ("HDQA-complementary", "HDQA-strict"),
            ("CoT + Relation-Guided", "CoT + Dense RAG"), ("CoT + Relation-Guided", "IO (no-KG)")]}
    d = json.load(open(R2 / "qwen_exp7_decomp_matched.json"))
    sets[f"exp7 CWQ held-out (n={d['n']})"] = {"ref": "containment_answer", "pq": d["per_question"], "contrasts": [
        ("decomp @adaptive", "no-decomp @adaptive (matched)"), ("decomp @600", "no-decomp @600"), ("decomp @1000", "no-decomp @1000"),
        ("decomp @adaptive", "dense @adaptive (matched)"), ("decomp @600", "dense @600"), ("decomp @1000", "dense @1000"),
        ("decomp @adaptive", "IO (no-KG)")]}
    d = json.load(open(R2 / "qwen_exp4_kgqagen_stress_predicted_anchors.json"))
    c4 = []
    for reg in ("complete_random", "proof75_random", "proof50_random", "complete_hard"):
        c4 += [(f"{reg}__strict", f"{reg}__dense"), (f"{reg}__strict", "IO (no-KG)"), (f"{reg}__comp", "IO (no-KG)"),
               (f"{reg}__comp", f"{reg}__strict"), (f"{reg}__comp", f"{reg}__dense")]
    sets[f"exp4 KGQAGen predicted anchors (n={d['n']})"] = {"ref": "em_set_strict", "pq": d["per_question"], "contrasts": c4}   # KGQAGen's own convention
    return sets


def analyse_kgqa() -> dict:
    out = {}
    for name, S in load_sets().items():
        pq = S["pq"]
        arms = sorted({a for q in pq for a in q["results"]})
        sc = {a: [score(q["results"][a], q["gold"]) for q in pq if a in q["results"]] for a in arms}
        acc = {}
        for a in arms:
            n = len(sc[a])
            acc[a] = {"n": n, **{c: round(100 * sum(s[c] for s in sc[a]) / n, 1) for c in CONVS},
                      "stored_hit": round(100 * sum(s["_stored_hit"] for s in sc[a]) / n, 1),
                      "missing_answer_field_pct": round(100 * (1 - sum(s["_format_ok"] for s in sc[a]) / n), 1),
                      "abstain_pct": round(100 * (1 - sum(s["_answered"] for s in sc[a]) / n), 1)}
        con = []
        for A, B in S["contrasts"]:
            if A not in sc or B not in sc:
                continue
            ref = S["ref"]
            row = {"a": A, "b": B, "ref": ref}
            for c in CONVS:
                a_ = [s[c] for s in sc[A]]
                b_ = [s[c] for s in sc[B]]
                t = mcnemar_exact(a_, b_)
                row[c] = {"acc_a": round(100 * sum(a_) / len(a_), 1), "acc_b": round(100 * sum(b_) / len(b_), 1), **t}
            sig = {c: row[c]["p"] < 0.05 for c in CONVS}
            dirn = {c: (row[c]["a_only"] > row[c]["b_only"]) - (row[c]["a_only"] < row[c]["b_only"]) for c in CONVS}
            row["verdict_flip_vs_reference"] = [c for c in CONVS if c != ref and (sig[c] != sig[ref] or (sig[ref] and dirn[c] != dirn[ref]))]
            n_ = len(sc[A])
            psi = (row[ref]["a_only"] + row[ref]["b_only"]) / n_
            row["power"] = {"n": n_, "psi_observed": round(psi, 3),
                            "mde_pp_80": None if mde(n_, psi) is None else round(100 * mde(n_, psi), 1),
                            "observed_diff_pp": round(row[ref]["acc_a"] - row[ref]["acc_b"], 1)}
            con.append(row)
        out[name] = {"ref": S["ref"], "accuracy": acc, "contrasts": con}
    return out


# ---------------------------------------------------------------------------------------------------------------
# B. cluster-aware LoCoMo (+ LongMemEval for the same contrast, independent questions)
# ---------------------------------------------------------------------------------------------------------------
def _cluster_boot(by_conv: dict[str, list[float]], B: int = 20000, seed: int = 11) -> tuple[float, float, float]:
    keys = sorted(by_conv)
    rng = random.Random(seed)
    sums = {k: (sum(v), len(v)) for k, v in by_conv.items()}
    stats = []
    for _ in range(B):
        s = n = 0
        for _ in keys:
            a, b = sums[keys[rng.randrange(len(keys))]]
            s += a
            n += b
        stats.append(s / n)
    stats.sort()
    tot = sum(sum(v) for v in by_conv.values()) / sum(len(v) for v in by_conv.values())
    return tot, stats[int(0.025 * B)], stats[int(0.975 * B)]


def _t_sf_two_sided(t: float, df: int) -> float:
    """Two-sided p of Student's t by numerical integration of the density (no scipy)."""
    x = abs(t)
    n = 4000
    hi = max(x + 40, 60)
    h = (hi - x) / n
    c = math.exp(math.lgamma((df + 1) / 2) - math.lgamma(df / 2)) / math.sqrt(df * math.pi)
    f = lambda u: c * (1 + u * u / df) ** (-(df + 1) / 2)
    s = f(x) + f(hi) + sum((4 if i % 2 else 2) * f(x + i * h) for i in range(1, n))
    return min(1.0, 2 * s * h / 3)


def analyse_locomo() -> dict:
    d = json.load(open(R2 / "qwen_dcm_locomo.json"))
    rows = [q for q in d["per_question"] if not q.get("is_adversarial")]
    out = {"n_items": len(rows), "n_conversations": len({q["conv_id"] for q in rows}), "metrics": {}}
    for label, ka, kb in (("judge_self_qwen (0/1)", "judge_self_qwen", "flat_judge_self_qwen"), ("token_f1 (0-100)", "token_f1", "flat_token_f1"), ("em (0-100)", "em", "flat_em")):
        diffs_by_conv: dict[str, list[float]] = {}
        for q in rows:
            diffs_by_conv.setdefault(q["conv_id"], []).append(float(q[ka]) - float(q[kb]))
        allv = [v for vs in diffs_by_conv.values() for v in vs]
        n = len(allv)
        mean = sum(allv) / n
        # item-level paired bootstrap (ignores the clustering)
        rng = random.Random(5)
        bs = sorted(sum(allv[rng.randrange(n)] for _ in range(n)) / n for _ in range(5000))
        item_ci = (bs[int(0.025 * 5000)], bs[int(0.975 * 5000)])
        m, lo, hi = _cluster_boot(diffs_by_conv)
        # conversation-level means: paired t test and sign test across conversations
        cm = {k: sum(v) / len(v) for k, v in diffs_by_conv.items()}
        vals = list(cm.values())
        k = len(vals)
        mu = sum(vals) / k
        sd = math.sqrt(sum((x - mu) ** 2 for x in vals) / (k - 1)) if k > 1 else float("nan")
        t = mu / (sd / math.sqrt(k)) if sd and sd > 0 else float("nan")
        p_t = _t_sf_two_sided(t, k - 1) if t == t else float("nan")
        pos, neg = sum(1 for x in vals if x > 0), sum(1 for x in vals if x < 0)
        # Kish design effect from the one-way ANOVA intraclass correlation of the item-level differences
        sizes = [len(v) for v in diffs_by_conv.values()]
        mbar = n / len(sizes)
        grand = mean
        ssb = sum(len(v) * (sum(v) / len(v) - grand) ** 2 for v in diffs_by_conv.values())
        ssw = sum(sum((x - sum(v) / len(v)) ** 2 for x in v) for v in diffs_by_conv.values())
        msb, msw = ssb / (len(sizes) - 1), ssw / (n - len(sizes))
        n0 = (n - sum(s * s for s in sizes) / n) / (len(sizes) - 1)
        icc = max(0.0, (msb - msw) / (msb + (n0 - 1) * msw)) if msb + (n0 - 1) * msw > 0 else 0.0
        deff = 1 + (mbar - 1) * icc
        out["metrics"][label] = {"mean_diff_dcm_minus_flat": round(mean, 3), "item_bootstrap_ci95": [round(item_ci[0], 3), round(item_ci[1], 3)],
                                 "cluster_bootstrap_ci95": [round(lo, 3), round(hi, 3)],
                                 "conv_level": {"n_conv": k, "conv_wins": pos, "conv_losses": neg, "paired_t": None if t != t else round(t, 3), "paired_t_p": None if p_t != p_t else round(p_t, 4),
                                                "per_conv_mean_diff": {c: round(v, 3) for c, v in sorted(cm.items())}},
                                 "icc": round(icc, 3), "mean_cluster_size": round(mbar, 1), "kish_deff": round(deff, 2), "effective_n": round(n / deff, 1)}
    j = [(float(q["judge_self_qwen"]), float(q["flat_judge_self_qwen"])) for q in rows]
    out["item_level_mcnemar_judge"] = mcnemar_exact([a for a, _ in j], [b for _, b in j])
    # LongMemEval: independent questions, so item-level is the right unit
    lm = json.load(open(R2 / "qwen_dcm_longmemeval.json"))["per_question"]
    jj = [(float(q["judge_self_qwen"]), float(q["flat_judge_self_qwen"])) for q in lm]
    t = mcnemar_exact([a for a, _ in jj], [b for _, b in jj])
    n = len(jj)
    psi = (t["a_only"] + t["b_only"]) / n
    out["longmemeval_item_level_judge"] = {"n": n, "dcm_acc": round(100 * sum(a for a, _ in jj) / n, 1), "flat_acc": round(100 * sum(b for _, b in jj) / n, 1), **t,
                                          "psi": round(psi, 3), "mde_pp_80": None if mde(n, psi) is None else round(100 * mde(n, psi), 1)}
    n = len(j)
    t = out["item_level_mcnemar_judge"]
    psi = (t["a_only"] + t["b_only"]) / n
    out["locomo_power_item_level_if_independent"] = {"n": n, "psi": round(psi, 3), "mde_pp_80": None if mde(n, psi) is None else round(100 * mde(n, psi), 1)}
    return out


# ---------------------------------------------------------------------------------------------------------------
def md(res: dict) -> str:
    L = ["# Strict rescoring, cluster-aware statistics and power (offline, zero cost)", "",
         "Generated by `python3 -I bench/strict_rescore.py` from the stored v2 per-question records; nothing was re-run. Conventions:",
         "`containment_answer` = headline convention; `wb_payload` = the `ANSWER:` field is mandatory (missing = 0) and gold must match a parsed entity on",
         "word boundaries (no character-substring matches such as *India* in *Indiana*); `em_any_exact`; `em_set_strict` (KGQAGen's EM, harsh on multi-answer sets).",
         "Tests are exact two-sided McNemar on the same items, uncorrected (this is a robustness table, not a new confirmatory family).", ""]
    A = res["kgqa"]
    for name, S in A.items():
        L += [f"## {name}", "", "| arm | containment | word-boundary payload | exact-any | exact-set | no `ANSWER:` field % | abstain % |", "|---|---|---|---|---|---|---|"]
        for a, v in S["accuracy"].items():
            L.append(f"| {a} | {v['containment_answer']} | {v['wb_payload']} | {v['em_any_exact']} | {v['em_set_strict']} | {v['missing_answer_field_pct']} | {v['abstain_pct']} |")
        L += ["", f"Reference convention for this set: **{S['ref']}**.", "",
              "| contrast (A vs B) | containment_answer | word-boundary payload | exact-any | exact-set | verdict flips vs reference | MDE @80% (pp) | observed diff (pp) |", "|---|---|---|---|---|---|---|---|"]
        for r in S["contrasts"]:
            def cell(c):
                x = r[c]
                return f"{x['acc_a']} / {x['acc_b']}, {x['a_only']}:{x['b_only']}, p={x['p']:.3g}"
            L.append(f"| {r['a']} vs {r['b']} | {cell('containment_answer')} | {cell('wb_payload')} | {cell('em_any_exact')} | {cell('em_set_strict')} | {', '.join(r['verdict_flip_vs_reference']) or 'none'} | "
                     f"{r['power']['mde_pp_80'] if r['power']['mde_pp_80'] is not None else '>psi'} | {r['power']['observed_diff_pp']:+} |")
        L.append("")
    Lc = res["locomo"]
    L += ["## LoCoMo DCM vs flat memory: conversation-level (cluster) statistics", "",
          f"{Lc['n_items']} answerable questions in {Lc['n_conversations']} conversations (questions of one conversation share one memory store).", "",
          "| metric | mean diff DCM - flat | item bootstrap 95% CI (ignores clusters) | **cluster bootstrap 95% CI** | conv wins / losses | paired t over conversations (p) | ICC | Kish DEFF | effective n |", "|---|---|---|---|---|---|---|---|---|"]
    for k, v in Lc["metrics"].items():
        c = v["conv_level"]
        L.append(f"| {k} | {v['mean_diff_dcm_minus_flat']:+} | {v['item_bootstrap_ci95']} | **{v['cluster_bootstrap_ci95']}** | {c['conv_wins']} / {c['conv_losses']} | t={c['paired_t']} (p={c['paired_t_p']}) | {v['icc']} | {v['kish_deff']} | {v['effective_n']} |")
    m = Lc["item_level_mcnemar_judge"]
    L += ["", f"Item-level exact McNemar on the self-judge outcome (ignores clusters): DCM-only {m['a_only']} vs flat-only {m['b_only']}, p = {m['p']:.3g}.",
          f"Item-level power if the questions were independent: MDE at 80% power = {Lc['locomo_power_item_level_if_independent']['mde_pp_80']} pp (n = {Lc['locomo_power_item_level_if_independent']['n']}, discordance {Lc['locomo_power_item_level_if_independent']['psi']}).", ""]
    lm = Lc["longmemeval_item_level_judge"]
    L += ["## LongMemEval subset DCM vs flat memory (independent questions)", "",
          f"n = {lm['n']}: DCM {lm['dcm_acc']}% vs flat {lm['flat_acc']}% (self-judge), DCM-only {lm['a_only']} vs flat-only {lm['b_only']}, exact McNemar p = {lm['p']:.3g}; discordance {lm['psi']}, MDE at 80% power = {lm['mde_pp_80']} pp.", ""]
    return "\n".join(L)


def main():
    res = {"kgqa": analyse_kgqa(), "locomo": analyse_locomo()}
    (R2 / "strict_rescore.json").write_text(json.dumps(res, indent=1))
    (ROOT / "docs" / "revision" / "STRICT_RESCORE_AND_POWER.md").write_text(md(res))
    flips = [(n, r["a"], r["b"], r["verdict_flip_vs_reference"]) for n, S in res["kgqa"].items() for r in S["contrasts"] if r["verdict_flip_vs_reference"]]
    print(f"{sum(len(S['contrasts']) for S in res['kgqa'].values())} contrasts re-tested; {len(flips)} change verdict under another convention")
    for f in flips:
        print("  FLIP", f)


if __name__ == "__main__":
    main()
