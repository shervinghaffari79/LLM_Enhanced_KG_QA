# -*- coding: utf-8 -*-
"""Apply the annotation plan to the manuscript (highlights + note boxes + matrix). Text is never changed:
every highlight wraps the original characters verbatim, and \\rvannotfalse restores the original output.

    python3 apply.py <original.tex> <out.tex> <out_matrix.tex>
"""
import re
import sys
from collections import OrderedDict

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from spec import NOTES  # noqa: E402
from comments import CLUSTERS, COMMENTS, STATUS  # noqa: E402

KINDS = {"MOD": "MODIFY", "INS": "INSERT HERE", "CONS": "CONSISTENCY", "FLAG": "FLAG -- ambiguous or unsupported", "GEN": "GENERAL"}

PREAMBLE = r"""
%% =====================================================================================
%% R1 REVISION ANNOTATIONS (planning layer). Highlights wrap the original text verbatim;
%% boxes are notes only. Set \rvannotfalse to compile the unmarked original manuscript.
%% =====================================================================================
\newif\ifrvannot \rvannottrue
\definecolor{rvhlcol}{RGB}{255,236,140}
\definecolor{rvMOD}{RGB}{205,110,0}
\definecolor{rvINS}{RGB}{0,135,60}
\definecolor{rvCONS}{RGB}{0,85,185}
\definecolor{rvFLAG}{RGB}{195,0,0}
\definecolor{rvGEN}{RGB}{80,80,80}
\newcounter{rvn}
\soulregister{\cite}{7}\soulregister{\citep}{7}\soulregister{\citet}{7}
\soulregister{\ref}{7}\soulregister{\eqref}{7}\soulregister{\emph}{1}\soulregister{\textbf}{1}
\newcommand{\rvkindMOD}{MODIFY}
\newcommand{\rvkindINS}{INSERT HERE}
\newcommand{\rvkindCONS}{CONSISTENCY}
\newcommand{\rvkindFLAG}{FLAG -- ambiguous or unsupported}
\newcommand{\rvkindGEN}{GENERAL}
\ifrvannot
  \sethlcolor{rvhlcol}
  \newcommand{\rvhl}[2]{\hl{#2}\textsuperscript{\textcolor{rvFLAG}{\tiny\sffamily[N\ref{rv:#1}]}}}
  \newcommand{\rvbox}[5]{\par\smallskip\noindent\refstepcounter{rvn}\label{rv:#2}%
    \fcolorbox{rv#1}{rv#1!6}{\parbox{\dimexpr\linewidth-2\fboxsep-2\fboxrule\relax}{\raggedright\scriptsize\sffamily
      {\color{rv#1}\textbf{N\thervn\ \textbar\ \csname rvkind#1\endcsname\ \textbar\ #3}}\par
      \textbf{Required:} #4\par\textbf{Support:} #5}}\par\smallskip}
\else
  \newcommand{\rvhl}[2]{#2}
  \newcommand{\rvbox}[5]{}
\fi
%% ===================================================================== end annotations
"""


def flex(s: str) -> str:
    return r"\s+".join(re.escape(part) for part in s.split())


def find_unique(text: str, pat: str, what: str) -> re.Match:
    ms = list(re.finditer(flex(pat), text))
    if len(ms) != 1:
        raise SystemExit(f"[{what}] expected 1 match, got {len(ms)}: {pat[:80]!r}")
    return ms[0]


ENVS = ["table", "algorithm", "figure", "abstract", "highlights", "keyword"]


def enclosing_env(text: str, pos: int):
    for env in ENVS:
        b = text.rfind("\\begin{" + env, 0, pos)
        if b < 0:
            continue
        e = text.find("\\end{" + env + "}", b)
        if e > pos:
            return env, b, e
    return None


def para_end(text: str, pos: int) -> int:
    cands = []
    m = re.compile(r"\n[ \t]*\n").search(text, pos)
    if m:
        cands.append(m.start())
    for tok in ("\n\\begin{table", "\n\\begin{figure", "\n\\begin{algorithm", "\n\\section", "\n\\subsection"):
        i = text.find(tok, pos)
        if i >= 0:
            cands.append(i)
    return min(cands)


def location(text: str, pos: int) -> str:
    """Section / float / paragraph label of a position in the ORIGINAL text (LaTeX, resolved by \\ref)."""
    env = enclosing_env(text, pos)
    intro = text.find("\\section{Introduction}")
    if pos < intro:
        if env and env[0] in ("abstract", "highlights", "keyword"):
            return {"abstract": "Abstract", "highlights": "Highlights", "keyword": "Keywords"}[env[0]]
        return "Front matter"
    if env and env[0] in ("table", "algorithm", "figure"):
        lab = re.search(r"\\label\{([^}]*)\}", text[env[1]:env[2]])
        name = {"table": "Table", "algorithm": "Alg.", "figure": "Fig."}[env[0]]
        return f"{name}~\\ref{{{lab.group(1)}}}" if lab else name
    best = None
    for m in re.finditer(r"\\(sub)?section\*?\{[^}]*\}\\label\{([^}]*)\}", text[:pos]):
        best = m
    if not best:
        return "?"
    sec = best.group(2)
    seg = text[best.end():pos]
    blocks = re.split(r"\n[ \t]*\n", seg)
    k = 0
    for b in blocks:
        st = b.strip()
        if len(st) < 30 or st.startswith(("\\begin", "\\end", "%", "\\section", "\\subsection", "\\label", "\\caption")):
            continue
        k += 1
    k = max(k, 1)
    ref = f"\\ref{{{sec}}}" if sec.startswith("app:") else f"\\S\\ref{{{sec}}}"
    return f"{ref}\\,\\P{k}"


def main(src, out, out_matrix):
    text = open(src, encoding="utf-8").read()
    edits = []        # (start, end, replacement) on original text; boxes are zero-width inserts
    loc = {}
    keys = set()
    for i, n in enumerate(NOTES):
        assert n["key"] not in keys, n["key"]
        keys.add(n["key"])
        first, last = None, None
        for h in n["hl"]:
            if "::" in h:
                ctx, tgt = h.split("::", 1)
                m = find_unique(text, ctx, n["key"])
                j = text.find(tgt, m.start(), m.end())
                if j < 0:
                    raise SystemExit(f"[{n['key']}] target not in context: {tgt!r}")
                s, e = j, j + len(tgt)
            else:
                m = find_unique(text, h, n["key"])
                s, e = m.start(), m.end()
            seg = text[s:e]
            if re.search(r"\n[ \t]*\n", seg) or "&" in seg.replace("\\&", "") or "\\\\" in seg:
                raise SystemExit(f"[{n['key']}] highlight spans a paragraph or cell: {seg[:60]!r}")
            edits.append((s, e, f"\\rvhl{{{n['key']}}}{{{seg}}}", i))
            first = s if first is None else min(first, s)
            last = e if last is None else max(last, e)
        if n["at"]:
            m = find_unique(text, n["at"], n["key"] + "/at")
            ins = m.end()
            anchor_pos = m.start()
        else:
            if last is None:
                raise SystemExit(f"[{n['key']}] note without highlight needs 'at'")
            env = enclosing_env(text, last)
            if env and env[0] in ("table", "algorithm", "figure", "keyword"):
                ins = text.find("\n", env[2]) if text.find("\n", env[2]) > 0 else env[2]
            elif env and env[0] in ("abstract", "highlights"):
                ins = env[2]
            else:
                ins = para_end(text, last)
            anchor_pos = first
        loc[n["key"]] = location(text, first if first is not None else anchor_pos)
        box = "\n\n\\rvbox{%s}{%s}{%s}{%s}{%s}\n" % (n["kind"], n["key"], ", ".join(n["ids"]), n["req"], n["ev"])
        edits.append((ins, ins, box, i))
    # overlap check for highlight spans
    spans = sorted((s, e, r) for s, e, r, _ in edits if e > s)
    for a, b in zip(spans, spans[1:]):
        if b[0] < a[1]:
            raise SystemExit(f"overlapping highlights: {a[2][:50]} / {b[2][:50]}")
    # apply from the end; zero-width inserts at the same position keep spec order; a highlight that ends where a
    # box is inserted is applied first so the box follows it
    edits.sort(key=lambda t: (t[0], 1 if t[1] > t[0] else 0, t[3]), reverse=True)
    out_text = text
    for s, e, r, _ in edits:
        out_text = out_text[:s] + r + out_text[e:]
    # preamble and matrix hook
    hook = "\\usepackage[hidelinks]{hyperref}"
    k = out_text.index(hook)
    k = out_text.index("\n", k)
    out_text = out_text[:k + 1] + PREAMBLE + out_text[k + 1:]
    endd = out_text.rindex("\\end{document}")
    out_text = out_text[:endd] + "\\ifrvannot\\clearpage\\input{revision_matrix}\\fi\n\n" + out_text[endd:]
    open(out, "w", encoding="utf-8").write(out_text)
    open(out_matrix, "w", encoding="utf-8").write(matrix(loc))
    import json
    json.dump({n["key"]: {"kind": n["kind"], "ids": n["ids"], "loc": loc[n["key"]]} for n in NOTES},
              open(out_matrix.replace(".tex", ".json"), "w"), indent=1)
    print(f"{len(NOTES)} notes, {sum(len(n['hl']) for n in NOTES)} highlights")


def matrix(loc) -> str:
    by_id = OrderedDict((c[0], []) for c in COMMENTS)
    for n in NOTES:
        for cid in n["ids"]:
            if cid not in by_id:
                raise SystemExit(f"unknown comment id {cid} in {n['key']}")
            by_id[cid].append(n)
    ab = {"MOD": "M", "INS": "I", "CONS": "C", "FLAG": "F", "GEN": "G"}
    L = []
    L.append(r"""\section*{Revision annotation matrix (planning layer; remove before submission)}
\addcontentsline{toc}{section}{Revision annotation matrix}
\scriptsize\linespread{1}\selectfont
\noindent Each manuscript location is given as section and paragraph (\S x.y\,\P k), table, algorithm or front-matter element,
followed by the note number (N$k$, page). Note types: M = modify highlighted text, I = insertion point, C = consequential
consistency change, F = flag (ambiguous or unsupported), G = global. Status: supported = recorded numbers support the response;
narrower claim = they support a narrower wording; concede = the claim must be dropped; text only = manuscript change without new
evidence. Evidence codes: [A] audit, [P] playbook, [X] external comparators, [M] evaluation matrix, [V3] pre-registration
(\texttt{docs/revision/} of the code repository).

\subsection*{A. Comment $\rightarrow$ manuscript location}
\setlength{\LTleft}{0pt}\setlength{\LTright}{0pt}
\begin{longtable}{@{}P{0.07\textwidth}P{0.27\textwidth}P{0.05\textwidth}P{0.42\textwidth}P{0.15\textwidth}@{}}
\toprule
ID & Comment (condensed) & Cl. & Locations $\rightarrow$ notes & Status / basis \\
\midrule\endhead
""")
    for cid, short, cl, st, basis in COMMENTS:
        locs = "; ".join(f"{loc[n['key']]} N\\ref{{rv:{n['key']}}}\\,{ab[n['kind']]} (p.\\,\\pageref{{rv:{n['key']}}})" for n in by_id[cid]) or "--"
        L.append(f"{cid} & {short} & {cl} & {locs} & \\textit{{{STATUS[st]}}}: {basis} \\\\\n")
    L.append("\\bottomrule\n\\end{longtable}\n")
    # clusters
    L.append(r"""\subsection*{B. Consolidated (overlapping) comments}
\begin{longtable}{@{}P{0.05\textwidth}P{0.33\textwidth}P{0.25\textwidth}P{0.33\textwidth}@{}}
\toprule
Cl. & Consolidated issue & Comments & Notes \\
\midrule\endhead
""")
    for k, name in CLUSTERS.items():
        ids = [c[0] for c in COMMENTS if c[2] == k]
        notes = OrderedDict()
        for cid in ids:
            for n in by_id[cid]:
                notes[n["key"]] = n
        nl = ", ".join(f"N\\ref{{rv:{x}}}" for x in notes) or "--"
        L.append(f"{k} & {name} & {', '.join(ids)} & {nl} \\\\\n")
    L.append("\\bottomrule\n\\end{longtable}\n")
    for kind, title in (("FLAG", "C. Flags: ambiguous or unsupported statements and decisions the authors must take"),
                        ("CONS", "D. Consequential changes required for consistency"),
                        ("INS", "E. Insertion points for new results, explanations, tables or paragraphs")):
        L.append(f"\\subsection*{{{title}}}\n")
        L.append("\\begin{longtable}{@{}P{0.07\\textwidth}P{0.2\\textwidth}P{0.14\\textwidth}P{0.55\\textwidth}@{}}\n\\toprule\n"
                 "Note & Location & Comments & Issue / action \\\\\n\\midrule\\endhead\n")
        for n in NOTES:
            if n["kind"] == kind:
                L.append(f"N\\ref{{rv:{n['key']}}} (p.\\,\\pageref{{rv:{n['key']}}}) & {loc[n['key']]} & {', '.join(n['ids'])} & {n['req']} \\\\\n")
        L.append("\\bottomrule\n\\end{longtable}\n")
    L.append("\\normalsize\n")
    return "".join(L)


if __name__ == "__main__":
    main(*sys.argv[1:4])
