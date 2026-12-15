# -*- coding: utf-8 -*-
"""Markdown copy of the annotation matrix with section numbers and pages resolved from the compiled .aux.

    python3 matrix_md.py <manuscript.aux> <revision_matrix.json> <out.md>
"""
import json
import re
import sys

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from comments import CLUSTERS, COMMENTS, STATUS  # noqa: E402
from spec import NOTES  # noqa: E402


def labels(aux: str) -> dict:
    out = {}
    for m in re.finditer(r"\\newlabel\{([^}]*)\}\{\{([^}]*)\}\{([^}]*)\}", open(aux).read()):
        out[m.group(1)] = (m.group(2), m.group(3))
    return out


def plain(s: str) -> str:
    rep = [("\\S", "§"), (r"\%", "%"), (r"$\rightarrow$", "→"), (r"$\kappa$", "κ"), (r"$\times$", "×"), (r"$\le$", "≤"),
           (r"$\ge$", "≥"), (r"$<$", "<"), (r"$>$", ">"), (r"$-$", "−"), (r"--", "–"), ("``", "\""), ("''", "\""), (r"\,", " "),
           (r"\P", "¶"), (r"\ ", " "), ("~", " ")]
    for a, b in rep:
        s = s.replace(a, b)
    s = re.sub(r"\\(textbf|emph|textit|texttt)\{([^}]*)\}", r"\2", s)
    s = re.sub(r" {2,}", " ", s)
    s = s.replace("\\_", "_").replace("\\textbackslash ", "\\")
    s = re.sub(r"\$([^$]*)\$", r"\1", s)
    return s


def main(aux, js, out):
    L = labels(aux)
    meta = json.load(open(js))

    def res(loc: str) -> str:
        loc = re.sub(r"\\ref\{([^}]*)\}", lambda m: L.get(m.group(1), ("?", "?"))[0], loc)
        return plain(loc)

    def nref(k):
        n, p = L["rv:" + k]
        return f"N{n} (p. {p})"

    by_id = {c[0]: [] for c in COMMENTS}
    for n in NOTES:
        for cid in n["ids"]:
            by_id[cid].append(n)
    kab = {"MOD": "modify", "INS": "insert", "CONS": "consistency", "FLAG": "flag", "GEN": "global"}
    W = ["# Manuscript annotation matrix (R1 revision planning layer)", "",
         "Generated from the annotated Overleaf manuscript (`Anonymized-Manuscript-2026-09-16.tex`, annotations on). "
         "Locations are section and paragraph (§x.y ¶k), table, algorithm or front-matter element; N = note number in the "
         "annotated PDF, p = PDF page of the note. Kinds: modify, insert (new results/text), consistency (consequential change), "
         "flag (ambiguous or unsupported), global. Status: supported / narrower claim / concede / text only.", "",
         f"Totals: {len(NOTES)} notes, {sum(len(n['hl']) for n in NOTES)} highlighted passages; "
         + ", ".join(f"{sum(1 for n in NOTES if n['kind']==k)} {v}" for k, v in kab.items()) + ".", "",
         "## A. Comment → manuscript location", "",
         "| ID | Comment (condensed) | Cluster | Locations → notes | Status / basis |", "|---|---|---|---|---|"]
    for cid, short, cl, st, basis in COMMENTS:
        locs = "; ".join(f"{res(meta[n['key']]['loc'])} {nref(n['key'])} {kab[n['kind']]}" for n in by_id[cid]) or "–"
        W.append(f"| {cid} | {plain(short)} | {cl} | {locs} | *{STATUS[st]}*: {plain(basis)} |")
    W += ["", "## B. Consolidated (overlapping) comments", "", "| Cluster | Issue | Comments | Notes |", "|---|---|---|---|"]
    for k, name in CLUSTERS.items():
        ids = [c[0] for c in COMMENTS if c[2] == k]
        seen = []
        for cid in ids:
            for n in by_id[cid]:
                if n["key"] not in seen:
                    seen.append(n["key"])
        W.append(f"| {k} | {plain(name)} | {', '.join(ids)} | {', '.join('N' + L['rv:' + x][0] for x in seen) or '–'} |")
    for kind, title in (("FLAG", "C. Flags: ambiguous or unsupported statements and author decisions"),
                        ("CONS", "D. Consequential changes for consistency"),
                        ("INS", "E. Insertion points")):
        W += ["", f"## {title}", "", "| Note | Location | Comments | Issue / action | Support |", "|---|---|---|---|---|"]
        for n in NOTES:
            if n["kind"] == kind:
                req = re.sub(r"N\\ref\{rv:([^}]*)\}", lambda m: "N" + L["rv:" + m.group(1)][0], n["req"])
                ev = re.sub(r"N\\ref\{rv:([^}]*)\}", lambda m: "N" + L["rv:" + m.group(1)][0], n["ev"])
                W.append(f"| {nref(n['key'])} | {res(meta[n['key']]['loc'])} | {', '.join(n['ids'])} | {plain(req)} | {plain(ev)} |")
    open(out, "w", encoding="utf-8").write("\n".join(W) + "\n")


if __name__ == "__main__":
    main(*sys.argv[1:4])
