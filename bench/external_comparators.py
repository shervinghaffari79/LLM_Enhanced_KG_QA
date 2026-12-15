"""
External comparators on identical questions (V3_PREREGISTRATION amendment 16; R5-11).

Scores the SubgraphRAG authors' released per-question predictions (RoG and SubgraphRAG, Hugging Face
`siqim311/SubgraphRAG`) on the 400 WebQSP + 400 CWQ questions of our harness (Exp 1 items 0-199 and the
Exp 9 held-out items 200-399), with the same scorer as HDQA, and pairs them with the stored HDQA outputs.

Usage (stdlib only; the released files are untrusted data, read as JSON):
    python3 -I bench/external_comparators.py <dir with the downloaded .jsonl files>
Writes results/v3/v3_external_comparators.json (derived per-item fields only, not the comparators' raw text).
"""
from __future__ import annotations

import json
import math
import random
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "bench"))
import metric_defs  # noqa: E402

SRC = "https://huggingface.co/siqim311/SubgraphRAG (results/KGQA/<ds>/...)"
FILES = {
    "RoG": "{ds}__RoG__test__results_gen_rule_path_RoG-{ds}_RoG_test_predictions_3_False_jsonl__predictions.jsonl",
    "SubgraphRAG + gpt-4o-mini": "{ds}__SubgraphRAG__gpt-4o-mini__scored_100-sys_icl_dc-0-thres_0.0-test-predictions.jsonl",
    "SubgraphRAG + Llama-3.1-8B": "{ds}__SubgraphRAG__Meta-Llama-3.1-8B-Instruct__scored_100-sys_icl_dc-0-thres_0.0-test-predictions.jsonl",
}
PUBLISHED_HIT = {  # full-split Hit / Hits@1 as published, for the parse sanity check
    ("RoG", "webqsp"): 85.7, ("RoG", "cwq"): 62.6,
}


def parse_answers(system: str, text: str) -> list[str]:
    text = text or ""
    if system.startswith("SubgraphRAG"):
        ans = [m.group(1).strip() for m in re.finditer(r"(?im)^\s*ans:\s*(.+)$", text)]
        return [a for a in ans if a]
    return [ln.strip() for ln in text.split("\n") if ln.strip()]


def evidence_text(system: str, row: dict) -> str:
    if system.startswith("SubgraphRAG"):
        return row.get("user_query") or ""
    inp = row.get("input") or ""
    m = re.search(r"Reasoning Paths:\n(.*?)\n\nQuestion:", inp, re.S)
    return m.group(1) if m else ""


def gold_in(gold: list[str], blob: str) -> bool:
    G = [metric_defs.norm_squad(g) for g in gold if metric_defs.norm_squad(g)]
    b = metric_defs.norm_squad(blob)
    return bool(G and b) and any(g in b for g in G)   # same definition as HDQA's gold_in_context


def mcnemar(a: list[int], b: list[int]) -> dict:
    x = sum(1 for u, v in zip(a, b) if u and not v)
    y = sum(1 for u, v in zip(a, b) if v and not u)
    n = x + y
    p = 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(min(x, y) + 1)) / 2 ** n)
    return {"a_only": x, "b_only": y, "p": p}


def boot_ci(a: list[int], b: list[int], B: int = 10000, seed: int = 16) -> list[float]:
    rng = random.Random(seed)
    n = len(a)
    d = [u - v for u, v in zip(a, b)]
    st = sorted(100 * sum(d[rng.randrange(n)] for _ in range(n)) / n for _ in range(B))
    return [round(st[int(0.025 * B)], 1), round(st[int(0.975 * B) - 1], 1)]


def load_hdqa() -> dict:
    """id -> {dataset, strict, comp, cascade, gic (gold in HDQA context), split}"""
    out = {}
    e1 = json.loads((REPO / "results/v2/qwen_exp1_5_cross_backbone_cot.json").read_text())
    for ds in ("webqsp", "cwq"):
        for q in e1[ds]["per_question"]:
            st, cp = q["results"]["HDQA-strict"], q["results"]["HDQA-complementary"]
            out[q["id"]] = {"dataset": ds, "split": "exp1_items_0_199", "gold": q["gold"],
                            "strict": st["hit"], "comp": cp["hit"], "cascade": st["hit"] if st["pred"] else cp["hit"],
                            "cascade_from_strict": int(bool(st["pred"])), "gic": int(bool(st.get("gold_in_context")))}
    e9 = json.loads((REPO / "results/v3/v3_exp9_policy.json").read_text())
    for it in e9["items_test"]:
        st, cp = it["strict"], it["comp"]
        out[it["id"]] = {"dataset": it["dataset"], "split": "exp9_heldout_200_399", "gold": None,
                         "strict": st["hit"], "comp": cp["hit"], "cascade": st["hit"] if st["pred"] else cp["hit"],
                         "cascade_from_strict": int(bool(st["pred"])), "gic": int(bool(it.get("gold_in_context")))}
    return out


def main(dl: Path) -> None:
    hd = load_hdqa()
    res = {"source": SRC, "n_items": len(hd), "sanity_full_split": {}, "datasets": {}, "items": {}}
    ext: dict = {}
    for ds in ("webqsp", "cwq"):
        for sysname, pat in FILES.items():
            rows = [json.loads(l) for l in open(dl / pat.format(ds=ds))]
            n = len(rows)
            hit_parsed = sum(metric_defs.containment_answer(parse_answers(sysname, r["prediction"]), r["ground_truth"]) for r in rows)
            hit_raw = sum(gold_in(r["ground_truth"], r["prediction"]) for r in rows)
            res["sanity_full_split"][f"{sysname} | {ds}"] = {"n": n, "hit_parsed_containment": round(100 * hit_parsed / n, 1),
                                                             "hit_raw_output": round(100 * hit_raw / n, 1),
                                                             "published": PUBLISHED_HIT.get((sysname, ds))}
            byid = {r["id"]: r for r in rows}
            for qid, h in hd.items():
                if h["dataset"] != ds:
                    continue
                r = byid.get(qid)
                if r is None:
                    continue
                gold = r["ground_truth"]
                if h["gold"] is not None and sorted(map(str, h["gold"])) != sorted(map(str, gold)):
                    res.setdefault("gold_mismatch", []).append(qid)
                pa = parse_answers(sysname, r["prediction"])
                ev = evidence_text(sysname, r)
                hit = int(metric_defs.containment_answer(pa, gold))
                ext.setdefault(qid, {})[sysname] = {"hit": hit, "hit_raw": int(gold_in(gold, r["prediction"])),
                                                    "n_answers": len(pa), "evidence_chars": len(ev),
                                                    "gold_in_evidence": int(gold_in(gold, ev))}
    fam = []
    for ds in ("webqsp", "cwq"):
        ids = [q for q, h in hd.items() if h["dataset"] == ds and all(s in ext.get(q, {}) for s in FILES)]
        n = len(ids)
        D = {"n": n, "systems": {}, "primary": {}, "secondary": {}}
        arms = {"HDQA-cascade": [hd[q]["cascade"] for q in ids], "HDQA-complementary": [hd[q]["comp"] for q in ids],
                "HDQA-strict": [hd[q]["strict"] for q in ids]}
        for s in FILES:
            arms[s] = [ext[q][s]["hit"] for q in ids]
        for a, v in arms.items():
            D["systems"][a] = {"acc": round(100 * sum(v) / n, 1)}
        # evidence-supported accuracy (correct AND gold in the evidence the reader was given)
        for a in ("HDQA-cascade", "HDQA-strict"):
            v = [int(hd[q][a.split("-")[1] if a != "HDQA-cascade" else "cascade"] and hd[q]["gic"]) for q in ids]
            D["systems"][a]["evidence_supported_acc"] = round(100 * sum(v) / n, 1)
            D["systems"][a]["gold_in_evidence"] = round(100 * sum(hd[q]["gic"] for q in ids) / n, 1)
        for s in FILES:
            v = [int(ext[q][s]["hit"] and ext[q][s]["gold_in_evidence"]) for q in ids]
            D["systems"][s]["evidence_supported_acc"] = round(100 * sum(v) / n, 1)
            D["systems"][s]["gold_in_evidence"] = round(100 * sum(ext[q][s]["gold_in_evidence"] for q in ids) / n, 1)
            D["systems"][s]["acc_raw_output"] = round(100 * sum(ext[q][s]["hit_raw"] for q in ids) / n, 1)
            D["systems"][s]["median_evidence_chars"] = sorted(ext[q][s]["evidence_chars"] for q in ids)[n // 2]
        for s in FILES:
            t = mcnemar(arms["HDQA-cascade"], arms[s])
            t["diff_pp"] = round(100 * (sum(arms["HDQA-cascade"]) - sum(arms[s])) / n, 1)
            t["ci95_pp"] = boot_ci(arms["HDQA-cascade"], arms[s])
            D["primary"][f"HDQA-cascade vs {s}"] = t
            fam.append((ds, f"HDQA-cascade vs {s}", t["p"]))
            for a in ("HDQA-complementary", "HDQA-strict"):
                u = mcnemar(arms[a], arms[s]); u["diff_pp"] = round(100 * (sum(arms[a]) - sum(arms[s])) / n, 1)
                D["secondary"][f"{a} vs {s}"] = u
            hs = [int(hd[q]["cascade"] and hd[q]["gic"]) for q in ids]
            es = [int(ext[q][s]["hit"] and ext[q][s]["gold_in_evidence"]) for q in ids]
            u = mcnemar(hs, es); u["diff_pp"] = round(100 * (sum(hs) - sum(es)) / n, 1)
            D["secondary"][f"evidence-supported: HDQA-cascade vs {s}"] = u
        res["datasets"][ds] = D
        for q in ids:
            res["items"][q] = {"dataset": ds, "split": hd[q]["split"], "hdqa": {k: hd[q][k] for k in ("strict", "comp", "cascade", "gic")},
                               "external": ext[q]}
    # Holm over the 6 primary tests
    order = sorted(fam, key=lambda t: t[2])
    prev = 0.0
    for rank, (ds, name, p) in enumerate(order):
        prev = max(prev, min(1.0, (len(order) - rank) * p))
        t = res["datasets"][ds]["primary"][name]
        t["holm_p"] = prev
        lo, hi = t["ci95_pp"]
        t["reading"] = ("better" if t["diff_pp"] > 0 else "worse") if prev < 0.05 else ("comparable" if -5 <= lo and hi <= 5 else "not distinguishable at n = 400")
    out = REPO / "results/v3/v3_external_comparators.json"
    out.write_text(json.dumps(res, indent=1))
    print_report(res)


def print_report(res: dict) -> None:
    print("\n## External comparators on identical questions (amendment 16; RoG and SubgraphRAG as released)\n")
    print("Parse sanity check on the full test splits (our containment on parsed answers / gold anywhere in the raw output / published):\n")
    print("| system | dataset | n | parsed containment | raw-output hit | published |\n|---|---|---:|---:|---:|---:|")
    for k, v in res["sanity_full_split"].items():
        s, ds = k.split(" | ")
        print(f"| {s} | {ds} | {v['n']} | {v['hit_parsed_containment']} | {v['hit_raw_output']} | {v['published'] or '–'} |")
    for ds, D in res["datasets"].items():
        print(f"\n**{ds.upper()}**, n = {D['n']} (Exp 1 items 0-199 + Exp 9 held-out items 200-399)\n")
        print("| system | acc % | evidence-supported acc % | gold in evidence % | raw-output hit % | median evidence chars |\n|---|---:|---:|---:|---:|---:|")
        for a, v in D["systems"].items():
            print(f"| {a} | {v['acc']} | {v.get('evidence_supported_acc', '')} | {v.get('gold_in_evidence', '')} | {v.get('acc_raw_output', '')} | {v.get('median_evidence_chars', '')} |")
        print("\n| primary (Holm over 6) | HDQA-only : other-only | diff pp [95 % CI] | p | Holm p | reading |\n|---|---|---|---:|---:|---|")
        for k, t in D["primary"].items():
            print(f"| {k} | {t['a_only']} : {t['b_only']} | {t['diff_pp']} [{t['ci95_pp'][0]}, {t['ci95_pp'][1]}] | {t['p']:.3g} | {t['holm_p']:.3g} | {t['reading']} |")
        print("\n| secondary | a-only : b-only | diff pp | p |\n|---|---|---:|---:|")
        for k, t in D["secondary"].items():
            print(f"| {k} | {t['a_only']} : {t['b_only']} | {t['diff_pp']} | {t['p']:.3g} |")
    if res.get("gold_mismatch"):
        print(f"\nGold mismatches between our stored gold and the released ground truth: {len(res['gold_mismatch'])}")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
