"""
Put the revised abstract, highlights and keywords into the manuscript, keeping the submitted front matter behind
\\ifrvtext (see apply_section.py).

    python3 -I bench/figures_r1/apply_front.py <manuscript.tex> docs/revision/sections/sec0_abstract.tex

The revised file runs from \\begin{abstract} to \\end{keyword}. The submitted block between the same two markers is
replaced by \\ifrvtext <revised> \\else <submitted> \\fi; notes resolved by the revision keep their labels through
\\rvdone, placed inside the revised abstract. The script refuses to run twice.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

MARKER = "% revised section: front matter"


def main(path: str, revised_path: str) -> None:
    text = open(path, encoding="utf-8").read()
    if MARKER in text:
        raise SystemExit("front matter already revised")
    revised = Path(revised_path).read_text().strip("\n")
    s = text.index("\\begin{abstract}")
    e = text.index("\\end{keyword}", s) + len("\\end{keyword}")
    original = text[s:e]
    done = list(dict.fromkeys(re.findall(r"\\rvbox\{[A-Z]+\}\{([^}]+)\}", original)))
    stub = "".join(f"\\rvdone{{{d}}}%\n" for d in done)
    revised = revised.replace("\\end{abstract}", stub + "\\end{abstract}", 1)
    new = f"{MARKER}\n\\ifrvtext\n{revised}\n\\else\n{original}\n\\fi"
    open(path, "w", encoding="utf-8").write(text[:s] + new + text[e:])
    print(f"front matter: revised text in place ({len(done)} resolved notes kept as references)")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
