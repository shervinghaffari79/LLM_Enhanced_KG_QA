"""
Run HDQA + ablations on WebQSP & CWQ and rank within KELDaR's Table 2.

Usage:
    python3.11 -m bench.run_benchmark --n 1000 --datasets webqsp cwq
    python3.11 -m bench.run_benchmark --resume results/checkpoint_webqsp.jsonl
    python3.11 -m bench.run_benchmark --smoke          # 3 questions/dataset

Outputs:
    results/checkpoint_<dataset>.jsonl   per-question JSONL (written after each Q)
    results/benchmark_<timestamp>.json   full records + aggregates at end
    results/leaderboard_<timestamp>.md   KELDaR Table 2 with our rows inserted
"""

import argparse
import json
import os
import time
from datetime import datetime

from dotenv import load_dotenv
load_dotenv()

from bench import data, metrics
from bench.pipeline import (KGQAExample, CONFIGS, IO_CONFIG, V2_CONFIGS,
                            COMPLEMENTARY_CONFIG, COMPLEMENTARY_NOPRUNE_CONFIG)
from bench.leaderboard import KELDAR_TABLE2, TEST_SIZES

# Config sets, selectable with --configs.
#   v1  : the original four ablations + IO baseline (reproduces prior results)
#   v2  : adds the cascade, the dense-RAG baseline, and the v1-pruner ablation
#   core: the minimum needed for the headline claim (cheapest re-run)
CONFIG_SETS = {
    "v1":    CONFIGS + [IO_CONFIG],
    # The full set the paper needs. Cascades are NOT here — bench.analysis
    # derives them from these at zero API cost.
    "paper": CONFIGS + V2_CONFIGS + [IO_CONFIG],
    "v2":    CONFIGS + V2_CONFIGS + [IO_CONFIG],
    "core":  [CONFIGS[0], V2_CONFIGS[0], IO_CONFIG],
    # Pruning x prompt-policy interaction. The complementary arm is already
    # cached from the main run, so only the no-pruning arm costs anything.
    "interaction": [COMPLEMENTARY_CONFIG, COMPLEMENTARY_NOPRUNE_CONFIG],
    # Run-to-run variance: small, few configs, and MUST bypass the cache — a
    # cached completion would replay the identical answer and report zero
    # variance, which is the one thing this run exists to measure.
    "variance": [CONFIGS[0], COMPLEMENTARY_CONFIG, IO_CONFIG],
    # Cross-dataset comparison against KGQAGen-10k's published baselines.
    "compare": [CONFIGS[0], COMPLEMENTARY_CONFIG, CONFIGS[2], IO_CONFIG],
}
ALL_CFGS = CONFIG_SETS["v1"]  # rebound in main() from --configs


def load_checkpoint(jsonl_path: str) -> tuple[dict[str, dict], set[str]]:
    """Load already-completed question records from a JSONL checkpoint."""
    by_cfg: dict[str, list[dict]] = {c.name: [] for c in ALL_CFGS}
    per_question: list[dict] = []
    done_questions: set[str] = set()
    if not os.path.exists(jsonl_path):
        return {"by_cfg": by_cfg, "per_question": per_question}, done_questions
    with open(jsonl_path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            q_rec = json.loads(line)
            per_question.append(q_rec)
            done_questions.add(q_rec["question"])
            for cfg_name, res in q_rec.get("results", {}).items():
                if cfg_name in by_cfg:
                    by_cfg[cfg_name].append({
                        "hit": res["hit"],
                        "f1": res["f1"],
                        "pred": res.get("pred", []),
                        "context_tokens": res.get("context_tokens", 0),
                        "input_tokens": res.get("input_tokens", 0),
                        "output_tokens": res.get("output_tokens", 0),
                        "llm_calls": res.get("llm_calls", 0),
                        "latency_s": res.get("latency_s", 0.0),
                        "token_savings": res.get("token_savings", 0.0),
                        "plan_size": res.get("plan_size"),
                        "n_cited": res.get("n_cited"),
                        "faithfulness": res.get("faithfulness"),
                        "groundedness": res.get("groundedness"),
                        "cascaded": res.get("cascaded", False),
                        "source": res.get("source"),
                        "prompt_policy": res.get("prompt_policy"),
                        "api_errors": res.get("api_errors", 0),
                    })
    print(f"[Bench] Resumed from checkpoint: {len(done_questions)} questions already done")
    return {"by_cfg": by_cfg, "per_question": per_question}, done_questions


def run_dataset(dataset: str, n: int, seed: int, checkpoint_path: str) -> dict:
    rows = data.sample(dataset, n, seed=seed)
    print(f"\n[Bench] {dataset}: {len(rows)} questions sampled (seed={seed})")

    state, done_questions = load_checkpoint(checkpoint_path)
    by_cfg = state["by_cfg"]
    per_question = state["per_question"]

    # Open checkpoint file in append mode.
    ckpt_f = open(checkpoint_path, "a")

    total = len(rows)
    skipped = 0
    for i, row in enumerate(rows, 1):
        ex_q = row.get("question", "")
        if ex_q in done_questions:
            skipped += 1
            continue

        t0 = time.time()
        ex = KGQAExample(row)
        q_rec = {
            "id": row.get("id"), "question": ex.question, "gold": ex.gold,
            "n_triples_subgraph": len(row["graph"]), "anchors": ex.anchors,
            "results": {},
        }
        for cfg in ALL_CFGS:
            out = ex.run(cfg)
            h = metrics.hit(out["answer_text"], out["pred"], ex.gold)
            f = metrics.f1(out["pred"], ex.gold)
            by_cfg[cfg.name].append({
                "hit": h, "f1": f, "pred": out["pred"],
                "context_tokens": out.get("context_tokens", 0),
                "input_tokens": out.get("input_tokens", 0),
                "output_tokens": out.get("output_tokens", 0),
                "llm_calls": out.get("llm_calls", 0),
                "latency_s": out.get("latency_s", 0.0),
                "token_savings": out.get("token_savings", 0.0),
                "plan_size": out.get("plan_size"),
                "n_cited": out.get("n_cited"),
                "faithfulness": out.get("faithfulness"),
                "groundedness": out.get("groundedness"),
                "cascaded": out.get("cascaded", False),
                "source": out.get("source"),
                "prompt_policy": out.get("prompt_policy"),
                "api_errors": out.get("api_errors", 0),
                # Stored so answer-matching conventions that need the full
                # output (containment_output) stay recomputable offline. Its
                # absence is why the WebQSP/CWQ containment numbers cannot be
                # re-derived under a stricter convention without a re-run.
                "answer_text": out.get("answer_text", ""),
            })
            q_rec["results"][cfg.name] = {
                "hit": h, "f1": round(f, 3), "pred": out["pred"],
                "context_tokens": out.get("context_tokens", 0),
                "input_tokens": out.get("input_tokens", 0),
                "output_tokens": out.get("output_tokens", 0),
                "llm_calls": out.get("llm_calls", 0),
                "latency_s": out.get("latency_s", 0.0),
                "token_savings": out.get("token_savings", 0.0),
                # v2 provenance + plan fields (None on configs that lack them).
                "plan_size": out.get("plan_size"),
                "n_cited": out.get("n_cited"),
                "faithfulness": out.get("faithfulness"),
                "groundedness": out.get("groundedness"),
                "cascaded": out.get("cascaded", False),
                "source": out.get("source"),
                "prompt_policy": out.get("prompt_policy"),
                "api_errors": out.get("api_errors", 0),
                # Stored so answer-matching conventions that need the full
                # output (containment_output) stay recomputable offline. Its
                # absence is why the WebQSP/CWQ containment numbers cannot be
                # re-derived under a stricter convention without a re-run.
                "answer_text": out.get("answer_text", ""),
            }
        per_question.append(q_rec)

        # Write to checkpoint immediately after each question.
        ckpt_f.write(json.dumps(q_rec, default=str) + "\n")
        ckpt_f.flush()

        done_so_far = len(per_question)
        # First config in the active set — not a hardcoded name, which would
        # KeyError on any set that does not contain "HDQA (full)".
        full_hit = q_rec["results"][ALL_CFGS[0].name]["hit"]
        elapsed = time.time() - t0
        print(f"  [{done_so_far}/{total}] hit(full)={full_hit} "
              f"| {elapsed:.1f}s | {ex.question[:60]}")

    ckpt_f.close()
    if skipped:
        print(f"[Bench] Skipped {skipped} already-done questions from checkpoint")

    aggregates = {name: metrics.aggregate(recs) for name, recs in by_cfg.items()}
    return {"dataset": dataset, "n": len(per_question), "aggregates": aggregates,
            "per_question": per_question}


def render_leaderboard(results: dict[str, dict]) -> str:
    """Build a Markdown table: KELDaR Table 2 + DAMR Table 1 + our rows."""
    def cell(v):
        return "-" if v is None else f"{v:.1f}"

    w_agg = results.get("webqsp", {}).get("aggregates", {})
    c_agg = results.get("cwq", {}).get("aggregates", {})

    def ours_em(agg, name):
        return agg.get(name, {}).get("em") if agg else None

    lines = []
    lines.append("# HDQA on WebQSP / CWQ\n")

    # --- Our results, measured under identical conditions --------------------
    lines.append("## Measured results (this work)\n")
    lines.append("All rows below were produced by this codebase under identical "
                 "conditions: same backbone, same sampled subset, same seed, same "
                 "metric implementation. These are the only numbers that may be "
                 "compared against one another.\n")
    lines.append("| Method | Backbone | WebQSP EM | CWQ EM |")
    lines.append("|--------|----------|----------:|-------:|")
    measured = list(dict.fromkeys(
        list(w_agg.keys()) + list(c_agg.keys())
    ))
    for name in measured:
        bold = "**" if name == "HDQA (full)" else ""
        lines.append(f"| {bold}{name}{bold} | gpt-5.4-nano "
                     f"| {bold}{cell(ours_em(w_agg, name))}{bold} "
                     f"| {bold}{cell(ours_em(c_agg, name))}{bold} |")

    # --- Literature values, explicitly NOT comparable -------------------------
    lines.append("\n## Reference values from the literature (NOT directly comparable)\n")
    lines.append("> **Caution.** The values below are reproduced from the KELDaR "
                 "paper's Table 2. They differ from the rows above in backbone "
                 "(`gpt-3.5-turbo` and others vs. `gpt-5.4-nano`), in evaluation set "
                 "(full test split vs. our sampled subset), and in metric "
                 "implementation (each paper's own scoring code vs. ours). They are "
                 "included to situate the task difficulty, **not** to rank this work "
                 "against them. Any ranking claim requires re-running these baselines "
                 "under matched conditions.\n")
    lines.append("| Type | Method | Backbone | WebQSP EM | CWQ EM |")
    lines.append("|------|--------|----------|----------:|-------:|")
    for group, method, backbone, _gold, w, c in KELDAR_TABLE2:
        lines.append(f"| {group} | {method} | {backbone} | {cell(w)} | {cell(c)} |")

    # Ablation table.
    lines.append("\n## Ablation & accuracy (ours)\n")
    lines.append("| Dataset | Variant | Hits@1 | 95% CI | F1 | Coverage | Selective acc |")
    lines.append("|---------|---------|-------:|--------|---:|---------:|--------------:|")
    for ds in ["webqsp", "cwq"]:
        agg = results.get(ds, {}).get("aggregates", {})
        for c in ALL_CFGS:
            a = agg.get(c.name)
            if not a:
                continue
            ci = a["em_ci"]
            lines.append(f"| {ds} | {c.name} | {a['em']:.1f} | "
                         f"[{ci[0]:.1f}, {ci[1]:.1f}] | {a['f1']:.1f} | "
                         f"{a.get('coverage', 0):.1f}% | {a.get('selective_acc', 0):.1f}% |")
    lines.append("\nWilson intervals are per-system and **do not** establish "
                 "pairwise differences. See `results/ablation_report.md` "
                 "(`python3.11 -m bench.analysis`) for paired McNemar tests with "
                 "Holm-Bonferroni correction — that is the analysis a referee will "
                 "expect for ablation claims.\n")

    # Provenance table — the traceability claim, quantified.
    prov_rows = []
    for ds in ["webqsp", "cwq"]:
        agg = results.get(ds, {}).get("aggregates", {})
        for c in ALL_CFGS:
            a = agg.get(c.name)
            if a and ("faithfulness" in a or "groundedness" in a):
                prov_rows.append((ds, c.name, a))
    if prov_rows:
        lines.append("\n## Provenance (ours)\n")
        lines.append("| Dataset | Variant | Faithfulness | Groundedness | Citation rate |")
        lines.append("|---------|---------|-------------:|-------------:|--------------:|")
        for ds, name, a in prov_rows:
            def pc(v):
                return "—" if v is None else f"{v:.1f}%"
            lines.append(f"| {ds} | {name} | {pc(a.get('faithfulness'))} | "
                         f"{pc(a.get('groundedness'))} | {pc(a.get('citation_rate'))} |")
        lines.append("\nGroundedness is 0% for the parametric baseline by "
                     "construction — it retrieves nothing to be grounded in.\n")

    # Efficiency table — measured rows only.
    lines.append("\n## Efficiency (measured, this work)\n")
    lines.append("| Dataset | Method | Avg input tokens | Avg LLM calls | Mean lat. (s) | p95 (s) | p99 (s) | Token savings |")
    lines.append("|---------|--------|----------------:|--------------:|--------------:|--------:|--------:|--------------:|")
    for ds in ["webqsp", "cwq"]:
        agg = results.get(ds, {}).get("aggregates", {})
        for c in ALL_CFGS:
            a = agg.get(c.name)
            if not a:
                continue
            lines.append(f"| {ds} | {c.name} | "
                         f"{a['avg_input_tokens']:.0f} | "
                         f"{a['avg_llm_calls']:.1f} | "
                         f"{a['avg_latency_s']:.1f} | "
                         f"{a.get('p95_latency_s', 0):.1f} | "
                         f"{a.get('p99_latency_s', 0):.1f} | "
                         f"{a['avg_token_savings']:.1f}% |")
    lines.append("\nLatency is right-skewed; the mean alone understates the tail, "
                 "so p95/p99 are reported alongside it.\n")

    lines.append("\n### Published efficiency figures (NOT directly comparable)\n")
    lines.append("> Reproduced from the DAMR paper. Different backbones, prompts, "
                 "hardware and evaluation sets — indicative of magnitude only.\n")
    lines.append("| Dataset | Method | Avg input tokens | Avg LLM calls |")
    lines.append("|---------|--------|----------------:|--------------:|")
    for label, w_tok, w_calls, c_tok, c_calls in [
        ("DoG (published)",   22538, 30.9, 37741, 58.1),
        ("ToG (published)",   16372, 23.2, 26183, 41.9),
        ("RwT (published)",   10680, 15.1, 17885, 28.6),
        ("DAMR (published)",   3931,  7.1,  9266, 16.8),
    ]:
        lines.append(f"| webqsp | {label} | {w_tok:,} | {w_calls} |")
        lines.append(f"| cwq    | {label} | {c_tok:,} | {c_calls} |")

    n_note = ", ".join(
        f"{ds}: n={results[ds]['n']} (test size {TEST_SIZES[ds]})"
        for ds in results if ds in results
    )
    lines.append(f"\n_Sampled subset — {n_note}. Hits@1/EM uses KELDaR containment "
                 f"definition. Golden topics (q\\_entity) used as retrieval seeds._")
    return "\n".join(lines)


def estimate(datasets: list[str], n: int, cfgs: list, seeds: list[int]) -> None:
    """
    Project API cost before spending it. Counts the calls a run would issue,
    separating those a warm cache can already serve.
    """
    from bench import cache, llm

    uses_decomp = any(c.use_decomposition for c in cfgs)
    per_q = len(cfgs) + (1 if uses_decomp else 0)  # decomposition is shared
    total_q = n * len(datasets) * len(seeds)
    total_calls = per_q * total_q

    print("\n" + "=" * 68)
    print("COST ESTIMATE (no API calls issued)")
    print("=" * 68)
    print(f"  datasets        : {', '.join(datasets)}")
    print(f"  questions/set   : {n}")
    print(f"  seeds           : {len(seeds)} {seeds}")
    print(f"  configurations  : {len(cfgs)}")
    for c in cfgs:
        print(f"      - {c.name}")
    print(f"  decomposition   : {'1 shared call/question' if uses_decomp else 'not used'}")
    print("-" * 68)
    print(f"  questions total : {total_q:,}")
    print(f"  calls/question  : {per_q}")
    print(f"  CALLS TOTAL     : {total_calls:,}")
    print("-" * 68)
    print(f"  cache           : {'ENABLED' if cache.enabled() else 'DISABLED'} "
          f"({cache.size():,} responses stored at {os.getenv('LLM_CACHE_PATH', 'results/llm_cache.sqlite')})")
    print(f"  model           : {llm.MODEL}")
    print("\n  Cascade configurations are NOT included above: bench.analysis")
    print("  derives them from these results at zero additional cost.")
    print("=" * 68 + "\n")


def main():
    global ALL_CFGS
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1000, help="questions per dataset")
    ap.add_argument("--datasets", nargs="+", default=["webqsp", "cwq"])
    ap.add_argument("--seed", type=int, default=13,
                    help="single seed (kept for backwards compatibility)")
    ap.add_argument("--seeds", type=int, nargs="+", default=None,
                    help="multiple seeds; one benchmark file is written per seed "
                         "so bench.analysis can report run-to-run variance")
    ap.add_argument("--configs", choices=sorted(CONFIG_SETS), default="v1",
                    help="which config set to evaluate (v2 adds cascade, "
                         "dense-RAG baseline and the v1-pruner ablation)")
    ap.add_argument("--smoke", action="store_true", help="3 questions/dataset")
    ap.add_argument("--estimate", action="store_true",
                    help="print projected API cost and exit without calling anything")
    ap.add_argument("--no-cache", action="store_true",
                    help="bypass the response cache (use for stochasticity replicates, "
                         "where a fresh sample is the point of the measurement)")
    args = ap.parse_args()
    n = 3 if args.smoke else args.n
    seeds = args.seeds if args.seeds else [args.seed]

    ALL_CFGS = CONFIG_SETS[args.configs]

    if args.no_cache:
        os.environ["LLM_CACHE"] = "0"

    if args.estimate:
        estimate(args.datasets, n, ALL_CFGS, seeds)
        return

    print(f"[Bench] Config set '{args.configs}': "
          f"{', '.join(c.name for c in ALL_CFGS)}")
    print(f"[Bench] Seeds: {seeds}")
    from bench import cache as _cache
    print(f"[Bench] Response cache: {'on' if _cache.enabled() else 'OFF'} "
          f"({_cache.size():,} stored)")

    written: list[str] = []
    for seed in seeds:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        suffix = f"{stamp}_seed{seed}" if len(seeds) > 1 else stamp
        json_path = f"results/benchmark_{suffix}.json"
        md_path = f"results/leaderboard_{suffix}.md"

        results: dict[str, dict] = {}
        for ds in args.datasets:
            # Checkpoints are per (dataset, seed, config-set): mixing seeds or
            # config sets in one checkpoint would silently resume the wrong run.
            ckpt = f"results/checkpoint_{ds}_{args.configs}_seed{seed}.jsonl"
            results[ds] = run_dataset(ds, n, seed, ckpt)
            with open(json_path, "w") as f:
                json.dump(results, f, indent=2, default=str)
            print(f"[Bench] Checkpointed {ds} -> {json_path}")

        md = render_leaderboard(results)
        with open(md_path, "w") as f:
            f.write(md)
        written.append(json_path)
        print(f"\n[Bench] seed={seed}: wrote {json_path} and {md_path}")

    from bench import cache as _cache
    cs = _cache.stats()
    print("\n" + "=" * 70)
    print(f"[Bench] Cache: {cs['hits']:,} hits / {cs['misses']:,} misses "
          f"(hit rate {cs['hit_rate']:.1%}), {cs['writes']:,} written")
    print("[Bench] Done. Now run the ablation analysis:")
    print(f"    python3.11 -m bench.analysis {' '.join(written)}")
    print("=" * 70)


if __name__ == "__main__":
    main()
