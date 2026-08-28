"""
Reviewer-grade ablation analysis over benchmark result files.

Point estimates in an ablation table are not an ablation *study*. Referees on
KG-RAG papers routinely ask for the following upfront, and a submission that
lacks them invites a major-revision purely on methodology:

  A. Paired significance per ablation      -- McNemar, not overlapping CIs
  B. Effect size + CI on the difference    -- how big, with what uncertainty
  C. Multiple-comparison correction        -- Holm-Bonferroni over the family
  D. Stratified breakdown                  -- where each component helps/hurts
  E. Selective prediction (risk-coverage)  -- abstention is not the same as error
  F. Cost-accuracy Pareto frontier         -- efficiency claims need a frontier
  G. Seed variance                         -- single-run numbers are not evidence
  H. Provenance / faithfulness             -- the traceability claim, quantified

This module computes all of them from one or more benchmark_*.json files and
emits a Markdown report ready to paste into the manuscript's evaluation section.

Usage:
    python3.11 -m bench.analysis results/benchmark_*.json
    python3.11 -m bench.analysis --out results/ablation_report.md results/benchmark_*.json
"""

import argparse
import glob
import json
import math
import statistics
from collections import defaultdict

from bench.metrics import mcnemar, percentile, selective_metrics

# Ablations are interpreted against this reference system.
REFERENCE = "HDQA (full)"


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

def load_runs(paths: list[str]) -> dict[str, list[dict]]:
    """
    Load benchmark files into {dataset: [run, run, ...]}, where each run is
    {"path", "n", "per_question", "aggregates"}. Multiple runs per dataset are
    treated as repeated measurements (seeds) for variance reporting.
    """
    by_dataset: dict[str, list[dict]] = defaultdict(list)
    for path in paths:
        with open(path) as f:
            blob = json.load(f)
        for dataset, payload in blob.items():
            if not isinstance(payload, dict) or "per_question" not in payload:
                continue
            by_dataset[dataset].append({
                "path": path,
                "n": payload.get("n", len(payload["per_question"])),
                "per_question": payload["per_question"],
                "aggregates": payload.get("aggregates", {}),
            })
    return dict(by_dataset)


def derive_cascade(run: dict, base: str, fallback: str, name: str = None) -> str | None:
    """
    Synthesise an abstention-cascade configuration from two configurations that
    were already evaluated in this run. Costs zero additional API calls.

    Why this is a measurement and not a recomputation trick: the cascade's policy
    is "emit the base system's answer when it produced one, otherwise emit the
    fallback's". The fallback's prompt does not depend on the base system's
    output, so the fallback completion already recorded for this question is
    drawn from exactly the distribution a live cascade would sample. Routing
    consults only prediction emptiness — never a gold label — so no oracle
    information enters.

    Cost is modelled as a live cascade would incur it: the base call always, plus
    the fallback call only on the questions where it actually fires.

    Provenance is deliberately NOT inherited on cascaded questions: a fallback
    answer is ungrounded by construction and must never be counted as
    KG-supported.
    """
    name = name or f"{base} + cascade"
    n_fired = 0
    for q in run["per_question"]:
        r = q.get("results", {})
        if base not in r or fallback not in r:
            return None
        b, f = r[base], r[fallback]
        if b.get("pred"):
            merged = dict(b)
            merged["cascaded"] = False
        else:
            n_fired += 1
            merged = dict(f)
            merged["cascaded"] = True
            merged["faithfulness"] = None
            merged["groundedness"] = 0.0
            for k in ("input_tokens", "output_tokens", "llm_calls", "latency_s",
                      "model_latency_s"):
                merged[k] = (b.get(k) or 0) + (f.get(k) or 0)
            merged["context_tokens"] = b.get("context_tokens", 0)
        merged["derived"] = True
        r[name] = merged
    print(f"[Analysis] Derived '{name}' from '{base}' -> '{fallback}' "
          f"(fired on {n_fired}/{len(run['per_question'])} questions, 0 API calls)")
    return name


def derive_all(by_dataset: dict[str, list[dict]]) -> None:
    """Add every cascade that can be derived from the configs present."""
    for runs in by_dataset.values():
        for run in runs:
            present = set(config_names(run))
            for base in ("HDQA (full)", "Dense RAG (matched budget)",
                         "w/o pruning", "HDQA (v1 fixed-budget pruner)"):
                if base in present and "IO (no-KG)" in present:
                    derive_cascade(run, base, "IO (no-KG)")


def config_names(run: dict) -> list[str]:
    names: list[str] = []
    for q in run["per_question"]:
        for name in q.get("results", {}):
            if name not in names:
                names.append(name)
    return names


def hit_vector(run: dict, cfg: str) -> list[int]:
    """Hits for `cfg` over questions where `cfg` was evaluated, in file order."""
    return [q["results"][cfg]["hit"] for q in run["per_question"] if cfg in q.get("results", {})]


def paired_vectors(run: dict, a: str, b: str) -> tuple[list[int], list[int]]:
    """Hit vectors restricted to questions where BOTH configs ran."""
    va, vb = [], []
    for q in run["per_question"]:
        r = q.get("results", {})
        if a in r and b in r:
            va.append(r[a]["hit"])
            vb.append(r[b]["hit"])
    return va, vb


def records_for(run: dict, cfg: str) -> list[dict]:
    return [q["results"][cfg] for q in run["per_question"] if cfg in q.get("results", {})]


def integrity_report(by_dataset: dict[str, list[dict]]) -> str:
    """
    Count records damaged by failed API calls.

    A call that exhausts its retries returns an empty completion, which parses
    to an empty prediction and is then indistinguishable from a genuine
    abstention. Under a saturated rate limit this inflates the abstention rate
    and deflates coverage — precisely the quantities the selective-prediction
    claim rests on. Any run reporting a non-zero count here must be re-run or
    have the affected questions excluded; the numbers are not merely noisy,
    they are biased in a known direction.
    """
    L = ["## Data integrity\n"]
    total_bad = 0
    rows = []
    for ds, runs in sorted(by_dataset.items()):
        for run in runs:
            for cfg in config_names(run):
                recs = records_for(run, cfg)
                bad = [r for r in recs if (r.get("api_errors") or 0) > 0]
                unknown = sum(1 for r in recs if r.get("api_errors") is None)
                if bad:
                    total_bad += len(bad)
                    rows.append((ds, cfg, len(bad), len(recs),
                                 sum(1 for r in bad if not r.get("pred"))))
                elif unknown == len(recs) and recs:
                    rows.append((ds, cfg, None, len(recs), None))
    if total_bad == 0 and not any(r[2] is None for r in rows):
        L.append("All records complete: no API call failures recorded.\n")
        return "\n".join(L)
    L.append("| Dataset | Config | Damaged | Total | Of which empty-pred |")
    L.append("|---|---|---:|---:|---:|")
    for ds, cfg, bad, tot, empt in rows:
        if bad is None:
            L.append(f"| {ds} | {cfg} | not tracked | {tot} | — |")
        else:
            L.append(f"| {ds} | {cfg} | **{bad}** | {tot} | {empt} |")
    if total_bad:
        L.append(f"\n> **{total_bad} damaged records.** Empty predictions among "
                 "them were scored as abstentions and bias coverage downward. "
                 "Re-run the affected questions before reporting.\n")
    else:
        L.append("\n> Records predate api_errors tracking; failures cannot be "
                 "distinguished from genuine abstentions in this run.\n")
    return "\n".join(L)


# ---------------------------------------------------------------------------
# A/B/C — paired tests, effect sizes, multiplicity
# ---------------------------------------------------------------------------

def diff_ci(va: list[int], vb: list[int], z: float = 1.96) -> tuple[float, float, float]:
    """
    Point estimate and Wald CI for the paired accuracy difference (a - b),
    in percentage points. Uses the discordant-pair variance, which is the
    correct paired form — independent-sample CIs overstate uncertainty here.
    """
    n = len(va)
    if n == 0:
        return 0.0, 0.0, 0.0
    d = [a - b for a, b in zip(va, vb)]
    mean = sum(d) / n
    if n < 2:
        return 100 * mean, 100 * mean, 100 * mean
    sd = statistics.stdev(d)
    half = z * sd / math.sqrt(n)
    return 100 * mean, 100 * (mean - half), 100 * (mean + half)


def holm_bonferroni(pvals: dict[str, float], alpha: float = 0.05) -> dict[str, dict]:
    """
    Holm-Bonferroni step-down correction over a family of comparisons.
    Reviewers will count the comparisons; reporting only raw p-values for a
    family of 8+ tests is a standard reviewer objection.
    """
    ordered = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(ordered)
    out: dict[str, dict] = {}
    prev_reject = True
    for i, (key, p) in enumerate(ordered):
        threshold = alpha / (m - i)
        reject = bool(p < threshold) and prev_reject
        prev_reject = reject
        out[key] = {
            "p_raw": p,
            "threshold": threshold,
            "significant_corrected": reject,
        }
    return out


def ablation_table(run: dict, reference: str = REFERENCE) -> list[dict]:
    """Full paired comparison of every config against the reference system."""
    rows = []
    names = [c for c in config_names(run) if c != reference]
    for cfg in names:
        va, vb = paired_vectors(run, reference, cfg)
        if not va:
            continue
        mc = mcnemar(va, vb)
        delta, lo, hi = diff_ci(va, vb)
        rows.append({
            "comparison": f"{reference} vs {cfg}",
            "variant": cfg,
            "n_paired": len(va),
            "acc_ref": round(100 * sum(va) / len(va), 1),
            "acc_var": round(100 * sum(vb) / len(vb), 1),
            "delta_pp": round(delta, 1),
            "delta_ci": (round(lo, 1), round(hi, 1)),
            **mc,
        })
    corrected = holm_bonferroni({r["variant"]: r["p"] for r in rows})
    for r in rows:
        r.update(corrected[r["variant"]])
    return rows


# ---------------------------------------------------------------------------
# D — stratified breakdown
# ---------------------------------------------------------------------------

def strata(q: dict) -> dict[str, str]:
    """
    Assign a question to interpretable strata. Ablation effects that vanish in
    aggregate frequently survive within a stratum, and the reverse — reporting
    only the pooled number hides where a component actually acts.
    """
    gold = q.get("gold") or []
    n_sub = q["results"].get(REFERENCE, {}).get("plan_size")
    size = q.get("n_triples_subgraph", 0)
    text = (q.get("question") or "").lower()

    s = {
        "answer_cardinality": "single-answer" if len(gold) <= 1 else "multi-answer",
        "subgraph_size": (
            "small (<2k)" if size < 2000 else
            "medium (2-5k)" if size < 5000 else "large (>=5k)"
        ),
    }
    if n_sub is not None:
        s["plan_size"] = "single-hop (1)" if n_sub <= 1 else (
            "2 steps" if n_sub == 2 else "3+ steps")
    # Cheap surface proxy for compositionality when plan size is unavailable.
    s["surface_form"] = (
        "comparative/superlative" if any(w in text for w in
            ("most", "largest", "smallest", "first", "last", "biggest", "highest"))
        else "conjunctive" if (" and " in text or " both " in text)
        else "simple"
    )
    return s


def stratified(run: dict, configs: list[str]) -> dict[str, dict[str, dict]]:
    """{stratum_key: {bucket: {config: accuracy}}} plus per-bucket counts."""
    buckets: dict[str, dict[str, list[dict]]] = defaultdict(lambda: defaultdict(list))
    for q in run["per_question"]:
        for key, bucket in strata(q).items():
            buckets[key][bucket].append(q)

    out: dict[str, dict[str, dict]] = {}
    for key, by_bucket in buckets.items():
        out[key] = {}
        for bucket, qs in sorted(by_bucket.items()):
            entry = {"n": len(qs)}
            for cfg in configs:
                hits = [q["results"][cfg]["hit"] for q in qs if cfg in q.get("results", {})]
                entry[cfg] = round(100 * sum(hits) / len(hits), 1) if hits else None
            out[key][bucket] = entry
    return out


# ---------------------------------------------------------------------------
# E — risk-coverage
# ---------------------------------------------------------------------------

def risk_coverage(run: dict, configs: list[str]) -> dict[str, dict]:
    """
    Coverage / selective accuracy / risk per config.

    This is the analysis that reframes a high abstention rate as a design
    property rather than a recall failure — and the honest way to compare a
    system that abstains against one that always answers.
    """
    return {cfg: selective_metrics(records_for(run, cfg)) for cfg in configs}


# ---------------------------------------------------------------------------
# F — cost/accuracy Pareto
# ---------------------------------------------------------------------------

def pareto(run: dict, configs: list[str]) -> list[dict]:
    """Accuracy against average input tokens, flagging the Pareto frontier."""
    pts = []
    for cfg in configs:
        recs = records_for(run, cfg)
        if not recs:
            continue
        n = len(recs)
        lat = [r.get("latency_s", 0.0) for r in recs]
        pts.append({
            "config": cfg,
            "em": round(100 * sum(r["hit"] for r in recs) / n, 1),
            "avg_input_tokens": round(sum(r.get("input_tokens", 0) for r in recs) / n, 1),
            "avg_llm_calls": round(sum(r.get("llm_calls", 0) for r in recs) / n, 2),
            "p95_latency_s": round(percentile(lat, 95), 1),
        })
    for p in pts:
        p["pareto_optimal"] = not any(
            o["em"] >= p["em"] and o["avg_input_tokens"] <= p["avg_input_tokens"]
            and (o["em"] > p["em"] or o["avg_input_tokens"] < p["avg_input_tokens"])
            for o in pts
        )
    return sorted(pts, key=lambda p: -p["em"])


# ---------------------------------------------------------------------------
# G — seed variance
# ---------------------------------------------------------------------------

def seed_variance(runs: list[dict], configs: list[str]) -> dict[str, dict]:
    """Mean / SD / range of EM across repeated runs of the same dataset."""
    out: dict[str, dict] = {}
    for cfg in configs:
        ems = []
        for run in runs:
            recs = records_for(run, cfg)
            if recs:
                ems.append(100 * sum(r["hit"] for r in recs) / len(recs))
        if not ems:
            continue
        out[cfg] = {
            "n_runs": len(ems),
            "mean_em": round(statistics.mean(ems), 1),
            "sd_em": round(statistics.stdev(ems), 2) if len(ems) > 1 else None,
            "min_em": round(min(ems), 1),
            "max_em": round(max(ems), 1),
        }
    return out


# ---------------------------------------------------------------------------
# H — provenance
# ---------------------------------------------------------------------------

def provenance(run: dict, configs: list[str]) -> dict[str, dict]:
    """Faithfulness / groundedness / citation rate, where recorded."""
    out: dict[str, dict] = {}
    for cfg in configs:
        recs = records_for(run, cfg)
        faith = [r["faithfulness"] for r in recs if r.get("faithfulness") is not None]
        ground = [r["groundedness"] for r in recs if r.get("groundedness") is not None]
        cited = [r["n_cited"] for r in recs if r.get("n_cited") is not None]
        casc = [r for r in recs if r.get("cascaded")]
        if not (faith or ground or cited):
            continue
        out[cfg] = {
            "faithfulness": round(100 * sum(faith) / len(faith), 1) if faith else None,
            "groundedness": round(100 * sum(ground) / len(ground), 1) if ground else None,
            "citation_rate": round(100 * sum(1 for c in cited if c > 0) / len(cited), 1) if cited else None,
            "avg_cited": round(sum(cited) / len(cited), 1) if cited else None,
            "cascade_rate": round(100 * len(casc) / len(recs), 1) if recs else 0.0,
        }
    return out


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------

def _fmt_p(p: float) -> str:
    return f"{p:.2e}" if p < 0.001 else f"{p:.3f}"


DATASET_LABEL = {"webqsp": "WebQSP", "cwq": "CWQ"}


def _ds_order(by_dataset) -> list[str]:
    """WebQSP first — it is the easier dataset, so reading left to right goes
    from the setting where the architecture works to the one where it struggles."""
    return sorted(by_dataset, key=lambda d: (d != "webqsp", d))


def render_side_by_side(by_dataset: dict[str, list[dict]]) -> str:
    """
    Primary tables, with the datasets as adjacent column groups.

    The per-dataset sections that follow carry the same numbers broken out; these
    exist because the interesting comparisons in this evaluation are *between*
    datasets (a component that helps on WebQSP and does nothing on CWQ), and that
    is invisible when the two live in separate tables on separate pages.
    """
    order = _ds_order(by_dataset)
    labels = [DATASET_LABEL.get(d, d) for d in order]
    runs = {d: by_dataset[d][0] for d in order}
    L: list[str] = []

    # Union of configs across datasets, in a stable order.
    cfgs: list[str] = []
    for d in order:
        for c in config_names(runs[d]):
            if c not in cfgs:
                cfgs.append(c)

    # --- T1 main comparison --------------------------------------------------
    L.append("## Table 1 — Main comparison\n")
    L.append("| Configuration | " + " | ".join(f"{l} EM" for l in labels) +
             " | " + " | ".join(f"{l} F1" for l in labels) + " |")
    L.append("|---" * (1 + 2 * len(order)) + "|")
    for c in cfgs:
        em, f1 = [], []
        for d in order:
            recs = records_for(runs[d], c)
            em.append(f"{100*sum(r['hit'] for r in recs)/len(recs):.1f}" if recs else "—")
            f1.append(f"{100*sum(r['f1'] for r in recs)/len(recs):.1f}" if recs else "—")
        bold = "**" if c == REFERENCE else ""
        L.append(f"| {bold}{c}{bold} | " + " | ".join(em) + " | " + " | ".join(f1) + " |")
    L.append("")

    # --- T2 ablation ---------------------------------------------------------
    L.append("## Table 2 — Ablation, paired tests\n")
    L.append("| Variant | " + " | ".join(
        f"{l} Δ (pp) | {l} 95% CI | {l} p | {l} Holm" for l in labels) + " |")
    L.append("|---" * (1 + 4 * len(order)) + "|")
    tabs = {d: {r["variant"]: r for r in ablation_table(runs[d])} for d in order}
    variants = [c for c in cfgs if c != REFERENCE]
    for v in variants:
        cells = []
        for d in order:
            r = tabs[d].get(v)
            if not r:
                cells += ["—", "—", "—", "—"]
            else:
                cells += [f"{r['delta_pp']:+.1f}",
                          f"[{r['delta_ci'][0]:+.1f}, {r['delta_ci'][1]:+.1f}]",
                          _fmt_p(r["p"]),
                          "**yes**" if r["significant_corrected"] else "n.s."]
        L.append(f"| {v} | " + " | ".join(cells) + " |")
    L.append("\nΔ is reference minus variant: positive means the component helps. "
             "Holm column is significance after Holm–Bonferroni correction across "
             "the comparison family within each dataset.\n")

    # --- T3 selective prediction --------------------------------------------
    L.append("## Table 3 — Selective prediction\n")
    L.append("| Configuration | " + " | ".join(
        f"{l} coverage | {l} selective acc | {l} risk" for l in labels) + " |")
    L.append("|---" * (1 + 3 * len(order)) + "|")
    for c in cfgs:
        cells = []
        for d in order:
            m = selective_metrics(records_for(runs[d], c))
            cells += [f"{m['coverage']:.1f}%", f"{m['selective_acc']:.1f}%",
                      f"{m['risk']:.1f}%"]
        L.append(f"| {c} | " + " | ".join(cells) + " |")
    L.append("")

    # --- T4 provenance -------------------------------------------------------
    provs = {d: provenance(runs[d], cfgs) for d in order}
    if any(provs.values()):
        L.append("## Table 4 — Provenance\n")
        L.append("| Configuration | " + " | ".join(
            f"{l} faithful. | {l} grounded. | {l} cite rate" for l in labels) + " |")
        L.append("|---" * (1 + 3 * len(order)) + "|")
        for c in cfgs:
            cells = []
            for d in order:
                m = provs[d].get(c, {})
                cells += ["—" if m.get(k) is None else f"{m[k]:.1f}%"
                          for k in ("faithfulness", "groundedness", "citation_rate")]
            L.append(f"| {c} | " + " | ".join(cells) + " |")
        L.append("")
    else:
        L.append("## Table 4 — Provenance\n")
        L.append("> Not recorded in these runs; requires the citation-capturing "
                 "generator. Re-run to populate.\n")

    # --- T5 efficiency -------------------------------------------------------
    L.append("## Table 5 — Efficiency\n")
    L.append("| Configuration | " + " | ".join(
        f"{l} tokens | {l} calls | {l} p50 s | {l} p95 s" for l in labels) + " |")
    L.append("|---" * (1 + 4 * len(order)) + "|")
    for c in cfgs:
        cells = []
        for d in order:
            recs = records_for(runs[d], c)
            if not recs:
                cells += ["—"] * 4
                continue
            n = len(recs)
            lat = [r.get("latency_s", 0.0) for r in recs]
            cells += [f"{sum(r.get('input_tokens',0) for r in recs)/n:,.0f}",
                      f"{sum(r.get('llm_calls',0) for r in recs)/n:.2f}",
                      f"{percentile(lat,50):.1f}", f"{percentile(lat,95):.1f}"]
        L.append(f"| {c} | " + " | ".join(cells) + " |")
    L.append("")

    return "\n".join(L)


def render(by_dataset: dict[str, list[dict]]) -> str:
    L: list[str] = []
    L.append("# Evaluation — tables and statistical analysis\n")
    L.append("Generated by `bench/analysis.py`. All comparisons are **paired** "
             "(same questions, same seed) and tested with continuity-corrected "
             "McNemar; the accuracy difference uses the paired-difference "
             "variance. Families of comparisons are Holm-Bonferroni corrected.\n")
    L.append("Tables 1–5 place the datasets side by side and are the ones intended "
             "for the manuscript body. The per-dataset sections after them carry "
             "the same numbers broken out, plus the stratified and variance "
             "analyses.\n")
    L.append(integrity_report(by_dataset))
    L.append(render_side_by_side(by_dataset))
    L.append("\n---\n\n# Per-dataset detail\n")

    for dataset, runs in sorted(by_dataset.items()):
        primary = runs[0]
        cfgs = config_names(primary)
        L.append(f"\n## {dataset}\n")
        L.append(f"Runs analysed: {len(runs)} · n={primary['n']} questions "
                 f"· reference system: `{REFERENCE}`\n")

        # A/B/C
        rows = ablation_table(primary)
        if rows:
            L.append("### Paired ablation tests\n")
            L.append("| Variant | Ref EM | Variant EM | Δ (pp) | 95% CI | ref-only | var-only | χ² | p | Holm |")
            L.append("|---|---:|---:|---:|---|---:|---:|---:|---:|---|")
            for r in rows:
                verdict = "**significant**" if r["significant_corrected"] else "n.s."
                L.append(
                    f"| {r['variant']} | {r['acc_ref']} | {r['acc_var']} | "
                    f"{r['delta_pp']:+.1f} | [{r['delta_ci'][0]:+.1f}, {r['delta_ci'][1]:+.1f}] | "
                    f"{r['n_a_only']} | {r['n_b_only']} | {r['chi2']} | "
                    f"{_fmt_p(r['p'])} | {verdict} |"
                )
            L.append("\nΔ is reference minus variant: **positive means the "
                     "component helps**, negative means removing it improves "
                     "accuracy. A CI spanning zero means the component's "
                     "contribution is not established on this dataset.\n")

        # E
        rc = risk_coverage(primary, cfgs)
        if rc:
            L.append("### Selective prediction (risk-coverage)\n")
            L.append("| Config | Coverage % | Selective acc % | Risk % | Answered |")
            L.append("|---|---:|---:|---:|---:|")
            for cfg, m in rc.items():
                L.append(f"| {cfg} | {m['coverage']} | {m['selective_acc']} | "
                         f"{m['risk']} | {m['n_answered']} |")
            L.append("\nSelective accuracy is accuracy on answered questions only. "
                     "A system with low coverage and high selective accuracy is "
                     "abstaining, not failing; EM alone conflates the two.\n")

        # H
        prov = provenance(primary, cfgs)
        if prov:
            L.append("### Provenance\n")
            L.append("| Config | Faithfulness % | Groundedness % | Citation rate % | Avg cited | Cascaded % |")
            L.append("|---|---:|---:|---:|---:|---:|")
            for cfg, m in prov.items():
                def c(v):
                    return "—" if v is None else f"{v}"
                L.append(f"| {cfg} | {c(m['faithfulness'])} | {c(m['groundedness'])} | "
                         f"{c(m['citation_rate'])} | {c(m['avg_cited'])} | {m['cascade_rate']} |")
            L.append("\nFaithfulness = cited triples resolving into the retrieved "
                     "context. Groundedness = predicted entities whose surface form "
                     "appears in the retrieved context; it is 0 for parametric "
                     "answers by construction, which is the point of reporting it.\n")
        else:
            L.append("### Provenance\n")
            L.append("> **Not available in this run.** Faithfulness and groundedness "
                     "require the citation-capturing generator (`bench/llm.py` "
                     "`answer_with_citations`). Re-run the benchmark to populate.\n")

        # F
        pf = pareto(primary, cfgs)
        if pf:
            L.append("### Cost-accuracy frontier\n")
            L.append("| Config | EM | Avg input tokens | Avg LLM calls | p95 latency (s) | Pareto |")
            L.append("|---|---:|---:|---:|---:|:--:|")
            for p in pf:
                L.append(f"| {p['config']} | {p['em']} | {p['avg_input_tokens']:,.0f} | "
                         f"{p['avg_llm_calls']} | {p['p95_latency_s']} | "
                         f"{'✓' if p['pareto_optimal'] else ''} |")
            L.append("")

        # D
        st = stratified(primary, cfgs)
        for key, buckets in st.items():
            L.append(f"### Stratified by {key.replace('_', ' ')}\n")
            header = "| Bucket | n | " + " | ".join(cfgs) + " |"
            L.append(header)
            L.append("|---|---:|" + "---:|" * len(cfgs))
            for bucket, entry in buckets.items():
                cells = " | ".join(
                    "—" if entry.get(c) is None else f"{entry[c]}" for c in cfgs)
                L.append(f"| {bucket} | {entry['n']} | {cells} |")
            L.append("")

        # G
        if len(runs) > 1:
            sv = seed_variance(runs, cfgs)
            L.append("### Variance across runs\n")
            L.append("| Config | Runs | Mean EM | SD | Min | Max |")
            L.append("|---|---:|---:|---:|---:|---:|")
            for cfg, m in sv.items():
                sd = "—" if m["sd_em"] is None else f"{m['sd_em']}"
                L.append(f"| {cfg} | {m['n_runs']} | {m['mean_em']} | {sd} | "
                         f"{m['min_em']} | {m['max_em']} |")
            L.append("")
        else:
            L.append("### Variance across runs\n")
            L.append("> **Single run only.** Report at least 3 seeds before "
                     "submission: several ablation gaps here are small enough that "
                     "run-to-run variance plausibly exceeds them, and a referee "
                     "will say so.\n")

    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("paths", nargs="+", help="benchmark_*.json files (globs ok)")
    ap.add_argument("--out", default="results/ablation_report.md")
    ap.add_argument("--no-derive", action="store_true",
                    help="skip zero-cost derived cascade configurations")
    args = ap.parse_args()

    paths: list[str] = []
    for p in args.paths:
        paths.extend(sorted(glob.glob(p)) or [p])

    by_dataset = load_runs(paths)
    if not by_dataset:
        raise SystemExit("No usable benchmark files found.")

    if not args.no_derive:
        derive_all(by_dataset)

    report = render(by_dataset)
    with open(args.out, "w") as f:
        f.write(report)
    print(report)
    print(f"\n[Analysis] Wrote {args.out}")


if __name__ == "__main__":
    main()
