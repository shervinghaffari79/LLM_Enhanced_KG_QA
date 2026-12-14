"""
Exact-McNemar minimum detectable effects (80 % power) for the v3 pre-registered tests.  Stdlib only; reuses the validated
`exact_power` / `mde` of bench/strict_rescore.py (checked against an external report's power table and a Monte-Carlo run).

    python3 -I bench/v3/power_table.py            # prints a markdown table
Assumptions are explicit: n paired items, discordance rate psi (share of items on which the two systems differ), two-sided
exact McNemar.  alpha = 0.05 (single test) and 0.05 / m (first step of a Holm family of size m).
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "bench"))
from strict_rescore import exact_power, mde   # noqa: E402

TESTS = [
    # name, n pairs, Holm family size m
    ("H5 gold-in-context, CWQ (n = 200)", 200, 9),
    ("H5 gold-in-context, MetaQA 2-hop / 3-hop (n = 100 each)", 100, 9),
    ("H6 evidence-aware vs cascade, pooled TEST (n = 400)", 400, 2),
    ("H7 overall QA, one benchmark (n = 240)", 240, 1),
    ("H7 SH-update task (n = 80)", 80, 1),
    ("H7 other tasks (n = 40)", 40, 1),
    ("H8 stale-preference violation, S + T conversations (n = 90)", 90, 2),
    ("H9 counterfactual, eligible items (n = 150; actual n may be smaller)", 150, 3),
    ("H9 counterfactual, if only 100 items are eligible", 100, 3),
    ("H10 LoCoMo answerable (n = 307)", 307, 1),
    ("H10 LongMemEval subset (n = 144)", 144, 1),
]
PSIS = (0.10, 0.20, 0.30)


def fmt(x):
    return "n/a" if x is None else f"{100 * x:.1f}"


def main():
    print("| test | n | Holm m | alpha for MDE | MDE (pp) at psi = " + " / ".join(f"{int(p*100)}%" for p in PSIS) + " |")
    print("|---|---:|---:|---:|---|")
    for name, n, m in TESTS:
        a = 0.05 / m
        cells = []
        for psi in PSIS:
            # mde() uses alpha = 0.05 internally; recompute with the requested alpha by bisection on exact_power
            lo, hi = 0.0, psi
            if exact_power(n, psi, hi, alpha=a) < 0.8:
                cells.append(None)
                continue
            for _ in range(18):
                mid = (lo + hi) / 2
                if exact_power(n, psi, mid, alpha=a) >= 0.8:
                    hi = mid
                else:
                    lo = mid
            cells.append(hi)
        print(f"| {name} | {n} | {m} | {a:.4f} | " + " / ".join(fmt(c) for c in cells) + " |")


if __name__ == "__main__":
    main()
