"""
Put a revised section into the manuscript, keeping the submitted text behind a switch.

    python3 -I bench/figures_r1/apply_section.py <manuscript.tex> docs/revision/sections/<file>.tex

* The revised file holds the clean section, from its \\section line to its end, without highlights or notes. The script
  finds the submitted section by the \\label{sec:...} on that line, and replaces everything up to the next \\section with
  \\ifrvtext <revised> \\else <submitted> \\fi.
* \\rvtexttrue (default) shows the revised text and also switches on the revised figures and tables it refers to.
  \\rvtextfalse restores the submitted section.
* The notes resolved by the revision disappear with the submitted text. \\rvdone keeps their N numbers and labels, so
  the comment-to-location matrix and notes elsewhere that point to them still resolve; it does nothing without
  \\rvannottrue.
* The script refuses to apply the same section twice.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

PREAMBLE = (r"\newif\ifrvtext \rvtexttrue" "\n"
            r"\ifrvtext\rvfigstrue\rvtabstrue\fi   % revised text cites the revised figures and tables" "\n"
            r"\newcommand{\rvdone}[1]{\ifrvannot\refstepcounter{rvn}\label{rv:#1}\fi}" "\n")


def main(path: str, revised_path: str) -> None:
    text = open(path, encoding="utf-8").read()
    revised = Path(revised_path).read_text().strip("\n")
    head = revised.split("\n", 1)[0]
    m = re.match(r"\\section\{[^}]*\}\\label\{((?:sec|app):[^}]*)\}", head)
    if not m:
        raise SystemExit("the revised file must start with \\section{...}\\label{sec:...} or \\label{app:...}")
    label = m.group(1)
    marker = f"% revised section: {label}"
    if marker in text:
        raise SystemExit(f"{label} already revised")
    if "\\newif\\ifrvtext" not in text:
        k = text.index("\n", text.index("\\DeclareRobustCommand{\\rvtswap}")) + 1
        text = text[:k] + PREAMBLE + text[k:]
    i = text.index("\\label{" + label + "}")
    s = text.rfind("\\section{", 0, i)
    ends = [k for k in (text.find("\n\\section{", i), text.find("\n\\section*{", i), text.find("\n% revised section:", i))
            if k != -1]
    e = min(ends) + 1   # stop before the next (starred) section, or the wrapper of a revised one
    original = text[s:e]
    done = re.findall(r"\\rvbox\{[A-Z]+\}\{([^}]+)\}", original)
    body = revised.split("\n", 1)
    stub = "".join(f"\\rvdone{{{d}}}%\n" for d in done)
    new = (f"{marker}\n\\ifrvtext\n{body[0]}\n{stub}{body[1] if len(body) > 1 else ''}\n"
           f"\\else\n{original.rstrip()}\n\\fi\n\n")
    text = text[:s] + new + text[e:]
    open(path, "w", encoding="utf-8").write(text)
    print(f"{label}: revised text in place ({len(done)} resolved notes kept as references)")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
