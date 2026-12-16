"""
Third manuscript step, after consolidate.py: bold the best value in the results tables, following the convention Table 6
already states ("Bold = best value per column").

* The new tables are refreshed from tables_revision/, where tables.py marks the best values directly.
* Four submitted tables had no bold: Tables 9 (knowledge), 15 (fact consolidation), A.16 (metric sensitivity) and B.17
  (LASM). Their best values are wrapped in \\rvbest{...} and a one-line key is added; both take effect only with
  \\rvtabstrue, so \\rvtabsfalse still gives the submitted tables.
* Tables that already bold a row (6, 8, 10, 11, 13, 14, C.19), and tables without a ranking (costs in Table 12, effects
  in Table 7, the single-method cascade in Table E.20), are left as they are.

Ties are all bold; nothing is bolded when every value in a comparison is equal.

    python3 -I bench/figures_r1/bold_best.py <manuscript.tex>    # edits the file in place; refuses to run twice
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
TAB = HERE.parents[1] / "tables_revision"
NEW = {"tab:kgqagen-stress": "tab_kgqagen_stress", "tab:lost-stages": "tab_lost_stages", "tab:knowledge-stages": "tab_knowledge_stages",
       "tab:provenance-audit": "tab_provenance_audit", "tab:memory-real": "tab_memory_real", "tab:joint-task": "tab_joint_task",
       "tab:strata-levels": "tab_strata_levels"}
PREAMBLE = (r"\newcommand{\rvbest}[1]{\ifrvtabs{\bfseries\boldmath#1}\else#1\fi}" "\n"   # \boldmath: also signed values in $...$
            r"\newcommand{\rvboldkey}[1]{\ifrvtabs\par\raggedright\footnotesize #1\fi}" "\n")

# label -> (how rows are grouped, columns compared as (index, higher is better), key added under the table)
ORIGINAL = {
    "tab:knowledge": ("first_cell", [(3, False), (4, True), (5, True)], "Bold: the better policy within each dataset."),
    "tab:fact-consolidation": ("row", [(2, True), (3, True), (4, True)], "Bold: best SubEM in each row."),
    "tab:metric-sensitivity": ("block", [(2, True), (3, True), (4, True), (5, True)],
                               "Bold: best value in each column within a dataset."),
    "tab:lasm": ("block", [(2, True), (3, True)], "Bold: best EM and LASM within each regime."),
}


def env_span(text: str, label: str) -> tuple[int, int]:
    if text.count("\\label{" + label + "}") != 1:
        raise SystemExit(f"label {label} not found exactly once")
    i = text.index("\\label{" + label + "}")
    s = text.rfind("\\begin{table}", 0, i)
    return s, text.index("\\end{table}", i) + len("\\end{table}")


def value(cell: str) -> float:
    c = re.sub(r"\\rvhl\{[^}]*\}\{([^}]*)\}", r"\1", cell)
    c = c.replace("$", "").replace("{,}", "").replace(",", "").strip()
    return round(float(c), 1)


def best(vals: list[float], higher: bool) -> set[int]:
    if len(vals) < 2 or len(set(vals)) == 1:
        return set()
    b = max(vals) if higher else min(vals)
    return {i for i, v in enumerate(vals) if v == b}


def bold_table(block: str, grouping: str, cols, key: str) -> str:
    a = block.index("\\midrule") + len("\\midrule")
    z = block.index("\\bottomrule")
    lines = block[a:z].split("\n")
    rows = []          # (line index, cells, trailing row end)
    groups, gid, last_first = [], -1, None
    for i, ln in enumerate(lines):
        if "&" not in ln:
            if grouping == "block" and ln.strip().startswith("\\addlinespace"):
                last_first = None
            continue
        m = re.match(r"^(.*?)(\s*\\\\\s*)$", ln)
        cells = m.group(1).split("&")   # spacing kept, so untouched rows come back byte-identical
        first = cells[0].strip()
        if grouping == "row":
            gid += 1
        elif grouping == "first_cell":
            if first != last_first:
                gid += 1
            last_first = first
        else:   # a \multirow cell opens a block, blank first cells continue it
            if first.startswith("\\multirow") or last_first is None:
                gid += 1
            last_first = first or last_first
        rows.append((i, cells, m.group(2), gid))
    def mark(cells, c):
        lead, core, trail = re.match(r"^(\s*)(.*?)(\s*)$", cells[c]).groups()
        cells[c] = lead + "\\rvbest{" + core + "}" + trail

    if grouping == "row":   # methods are columns: compare across the row
        for _, cells, _, _ in rows:
            for k in best([value(cells[c]) for c, _ in cols], cols[0][1]):
                mark(cells, cols[k][0])
    else:                   # methods are rows: compare down each column within a group
        for g in sorted({r[3] for r in rows}):
            members = [r for r in rows if r[3] == g]
            for c, higher in cols:
                for k in best([value(r[1][c]) for r in members], higher):
                    mark(members[k][1], c)
    for i, cells, end, _ in rows:
        lines[i] = "&".join(cells) + end
    out = block[:a] + "\n".join(lines) + block[z:]
    e = out.rindex("\\end{table}")
    return out[:e] + "\\rvboldkey{" + key + "}%\n" + out[e:]   # the % keeps a space from re-centring the table


def main(path: str) -> None:
    text = open(path, encoding="utf-8").read()
    if "\\newcommand{\\rvbest}" in text:
        raise SystemExit("already applied")
    anchor = "\\newcommand{\\rvtabref}"
    k = text.index("\n", text.index(anchor)) + 1
    text = text[:k] + PREAMBLE + text[k:]
    for label, name in NEW.items():
        s, e = env_span(text, label)
        text = text[:s] + (TAB / f"{name}.tex").read_text().rstrip("\n") + text[e:]
    n = 0
    for label, (grouping, cols, key) in ORIGINAL.items():
        s, e = env_span(text, label)
        new = bold_table(text[s:e], grouping, cols, key)
        n += new.count("\\rvbest{")
        text = text[:s] + new + text[e:]
    open(path, "w", encoding="utf-8").write(text)
    print(f"{len(NEW)} new tables refreshed; {n} best values marked in {len(ORIGINAL)} submitted tables")


if __name__ == "__main__":
    main(sys.argv[1])
