#!/bin/bash
# Marked-up manuscript: latexdiff between the submitted text (all revision switches off)
# and the revised text (all on).
# Usage: make_marked.sh <overleaf dir> <work dir> <aux of an off-mode build> [submitted .bib]
# Tables, figures and algorithms are treated as whole blocks (shown in revised form);
# CFONT markup avoids ulem, which breaks on \ref inside marked text.
set -e
SRC=$(readlink -f "$1"); W=$2; OLDAUX=$(readlink -f "$3"); T=Anonymized-Manuscript-2026-09-16; H=$(dirname "$(readlink -f "$0")")
mkdir -p "$W"; cp -r "$SRC"/. "$W"/
python3 -I "$H/flatten_switches.py" "$SRC/$T.tex" "$W/old.tex" old
python3 -I "$H/flatten_switches.py" "$SRC/$T.tex" "$W/new.tex" new
latexdiff --type=CFONT --math-markup=whole --graphics-markup=new-only \
  --config="PICTUREENV=(?:picture|DIFnomarkup|tabular|tabularx|longtable|algorithmic)[\w\d*@]*" \
  "$W/old.tex" "$W/new.tex" > "$W/diff.tex" 2>/dev/null
# citations and labels that occur only in deleted text keep their submitted entries and numbers
cd "$W"
OLDBIB=${4:+$(readlink -f "$4")}
if [ -n "$OLDBIB" ]; then
python3 -I - "$OLDBIB" <<'PY'
import re,sys
def ents(p): return {m.group(1):m.group(0) for m in re.finditer(r'@\w+\s*\{\s*([^,\s]+),.*?\n\}',open(p).read(),re.S)}
cur=ents('sn-bibliography.bib'); old=ents(sys.argv[1])
open('diffbib.bib','w').write(open('sn-bibliography.bib').read()+'\n'+'\n\n'.join(v for k,v in old.items() if k not in cur)+'\n')
PY
sed -i 's/\\bibliography{sn-bibliography}/\\bibliography{diffbib}/' diff.tex
fi
# additions blue, deletions small red type (strike-through breaks on \ref inside deleted text)
sed -i 's|^\\providecommand{\\DIFaddtex}\[1\]{.*|\\providecommand{\\DIFaddtex}[1]{{\\protect\\color{blue}#1}} %DIF PREAMBLE|; s|^\\providecommand{\\DIFdeltex}\[1\]{.*|\\providecommand{\\DIFdeltex}[1]{{\\protect\\color{red}\\small #1}} %DIF PREAMBLE|' diff.tex
latexmk -pdf -interaction=nonstopmode diff.tex >/dev/null 2>&1 || true
python3 -I - "$OLDAUX" <<'PY'
import re,sys
old=open(sys.argv[1]).read(); new=open('diff.aux').read()
nl=set(re.findall(r'\\newlabel\{([^}]*)\}',new))
keep=[l for l in old.splitlines() if l.startswith('\\newlabel{') and not l.startswith('\\newlabel{rv:') and re.match(r'\\newlabel\{([^}]*)\}',l).group(1) not in nl]
open('oldlabels.tex','w').write('\\makeatletter\n'+'\n'.join(keep)+'\n\\makeatother\n')
t=open('diff.tex').read(); open('diff.tex','w').write(t.replace('\\begin{document}','\\input{oldlabels}\n\\begin{document}',1))
PY
rm -f diff.aux diff.fdb_latexmk diff.log; latexmk -pdf -interaction=nonstopmode diff.tex >/dev/null 2>&1
grep -c '^!' diff.log || true
