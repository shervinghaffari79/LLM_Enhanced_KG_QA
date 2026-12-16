"""
Fourth manuscript step, after bold_best.py: one bold rule and percentages instead of raw counts.

* Tables 10 and 11 bolded the HDQA-complementary row. They now bold the best value per column, as every other results
  table does; each half of a "coverage / selective accuracy" cell is compared separately.
* Raw counts become percentages:
  * Table 9: every count as a percentage of the evaluated questions. Backbone-correct is then the no-retrieval accuracy,
    and net the accuracy change in points. Values come from tables_revision/tabular_knowledge_pct.tex, recomputed and
    checked in data.py.
  * Table 8: the answer-count column goes; Share already carries it.
  * Table 15: the store column gives the canonical store as a percentage of the raw store.
* The seven new tables are refreshed from tables_revision/; tables.py now writes them in percentages.

Every change is active only with \\rvtabstrue: each changed tabular is kept as \\ifrvtabs <revised> \\else <submitted> \\fi,
and caption changes use \\rvtswap{submitted}{revised}. With every switch off the PDF stays pixel-identical to the
submitted manuscript, apart from the date.

    python3 -I bench/figures_r1/tables.py
    python3 -I bench/figures_r1/table_formats.py <manuscript.tex>    # edits the file in place; refuses to run twice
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
PREAMBLE = r"\DeclareRobustCommand{\rvtswap}[2]{\ifrvtabs#2\else#1\fi}" "\n"


def env_span(text: str, label: str) -> tuple[int, int]:
    if text.count("\\label{" + label + "}") != 1:
        raise SystemExit(f"label {label} not found exactly once")
    i = text.index("\\label{" + label + "}")
    return text.rfind("\\begin{table}", 0, i), text.index("\\end{table}", i) + len("\\end{table}")


def once(block: str, old: str) -> int:
    if block.count(old) != 1:
        raise SystemExit(f"expected one occurrence of {old[:70]!r}")
    return block.index(old)


def unbold(x: str) -> str:
    return re.sub(r"\\textbf\{([^{}]*)\}", r"\1", x)


def rows_of(tab: str):
    """(index, cells, row end) for every data row of a tabular, plus its lines."""
    lines = tab.split("\n")
    a = next(i for i, ln in enumerate(lines) if ln.strip() == "\\midrule")
    out = []
    for i, ln in enumerate(lines[a + 1:], a + 1):
        if ln.strip().startswith("\\bottomrule"):
            break
        if "&" in ln:
            m = re.match(r"^(.*?)(\s*\\\\\s*)$", ln)
            out.append((i, m.group(1).split("&"), m.group(2)))
    return lines, out


def swap_tabular(text: str, label: str, make, caption: tuple[str, str] | None = None, key: str | None = None) -> str:
    s, e = env_span(text, label)
    block = text[s:e]
    ts = once(block, "\\begin{tabular}")
    te = block.index("\\end{tabular}", ts) + len("\\end{tabular}")
    old = block[ts:te]
    new = make(old).rstrip("\n")
    block = block[:ts] + "\\ifrvtabs%\n" + new + "%\n\\else%\n" + old + "%\n\\fi" + block[te:]
    if caption:
        k = once(block, caption[0])
        block = block[:k] + "\\rvtswap{" + caption[0] + "}{" + caption[1] + "}" + block[k + len(caption[0]):]
    if key:
        k = block.rindex("\\end{table}")
        block = block[:k] + "\\rvboldkey{" + key + "}%\n" + block[k:]
    return text[:s] + block + text[e:]


def best_per_column(old: str) -> str:
    """Tables 10 and 11: no row bold; each half of an 'x / y' cell bolded where it is the column's best."""
    lines, rows = rows_of(old)
    parsed = {}
    for i, cells, _ in rows:
        cells[0] = re.sub(r"(\s*)\\textbf\{([^{}]*)\}(\s*)", r"\1\2\3", cells[0])
        for c in range(1, len(cells)):
            v = unbold(cells[c]).strip()
            parsed[(i, c)] = None if v.startswith("---") else [float(x) for x in v.split("/")]
    ncol = len(rows[0][1])
    win = {}
    for c in range(1, ncol):
        for h in (0, 1):
            vals = [parsed[(i, c)][h] for i, _, _ in rows if parsed[(i, c)] is not None]
            top = max(vals)
            win[(c, h)] = top if len(set(vals)) > 1 else None
    for i, cells, end in rows:
        for c in range(1, ncol):
            v = parsed[(i, c)]
            if v is None:
                cells[c] = " " + unbold(cells[c]).strip() + " "
                continue
            parts = [f"{x:.1f}" for x in v]
            parts = [f"\\textbf{{{p}}}" if win[(c, h)] is not None and v[h] == win[(c, h)] else p for h, p in enumerate(parts)]
            cells[c] = f" {parts[0]} / {parts[1]} "
        lines[i] = "&".join(cells).rstrip() + end
    return "\n".join(lines)


def drop_count_column(old: str) -> str:
    """Table 8: remove the answer-count column (column 3); Share already gives it."""
    old = old.replace("\\begin{tabular}{@{}llrrr@{}}", "\\begin{tabular}{@{}llrr@{}}")
    old = old.replace("Dataset & Source & Answers & Share & Accuracy \\\\", "Dataset & Source & Share & Accuracy \\\\")
    lines, rows = rows_of(old)
    for i, cells, end in rows:
        del cells[2]
        lines[i] = "&".join(cells) + end
    return "\n".join(lines)


def store_percent(old: str) -> str:
    """Table 15: canonical store as a percentage of the raw store; the highlights on the 32K values are kept."""
    old = old.replace("Store (raw $\\rightarrow$ canonical)", "Store kept (\\% of raw)")
    lines, rows = rows_of(old)
    for i, cells, end in rows:
        m = re.match(r"\s*([\d,]+) \$\\rightarrow\$ (\\rvhl\{[^}]*\}\{)?([\d,]+)\}?\s*$", cells[5])
        raw, hl, canon = float(m.group(1).replace(",", "")), m.group(2), float(m.group(3).replace(",", ""))
        v = f"{100 * canon / raw:.1f}"
        cells[5] = " " + (hl + v + "}" if hl else v)
        lines[i] = "&".join(cells) + end
    return "\n".join(lines)


def main(path: str) -> None:
    text = open(path, encoding="utf-8").read()
    if "\\rvtswap" in text:
        raise SystemExit("already applied")
    k = text.index("\n", text.index("\\newcommand{\\rvboldkey}")) + 1
    text = text[:k] + PREAMBLE + text[k:]

    text = swap_tabular(text, "tab:coverage", best_per_column,
                        key="Bold: best coverage and best selective accuracy in each column.")
    text = swap_tabular(text, "tab:provenance-detail", best_per_column,
                        key="Bold: best groundedness and best citation rate in each column.")
    text = swap_tabular(text, "tab:knowledge", lambda _: (TAB / "tabular_knowledge_pct.tex").read_text(),
                        caption=("Net equals newly gained answers minus previously correct answers lost.",
                                 "All values are percentages of the evaluated questions (1{,}000 per Freebase dataset, 1{,}079 "
                                 "per KGQAGen regime): backbone-correct is the accuracy without retrieval, and net, gained minus "
                                 "lost, is the accuracy change from retrieval in points."))
    text = swap_tabular(text, "tab:source-declaration", drop_count_column,
                        caption=("Accuracy is conditional on the declared source.",
                                 "Share is the percentage of answers that declare each source (1{,}000 answers per Freebase "
                                 "dataset, 1{,}079 per KGQAGen regime); accuracy is conditional on the declared source."))
    text = swap_tabular(text, "tab:fact-consolidation", store_percent,
                        caption=("the store column reports raw to canonical size.",
                                 "the store column gives the canonical store as a percentage of the raw store (455 raw "
                                 "entries at 6K, 2{,}310 at 32K)."))
    for label, name in NEW.items():
        s, e = env_span(text, label)
        text = text[:s] + (TAB / f"{name}.tex").read_text().rstrip("\n") + text[e:]
    open(path, "w", encoding="utf-8").write(text)
    print("Tables 10 and 11 bold the best value per column; Tables 8, 9 and 15 in percentages; 7 new tables refreshed")


if __name__ == "__main__":
    main(sys.argv[1])
