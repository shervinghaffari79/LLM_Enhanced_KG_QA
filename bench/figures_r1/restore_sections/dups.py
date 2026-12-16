import re,sys,difflib,itertools
src=sys.argv[1]
H='/home/user/LLM_Enhanced_KG_QA/bench/figures_r1/flatten_switches.py'
import subprocess
subprocess.run(['python3','-I',H,src,'flat.tex','new'],check=True,stderr=subprocess.DEVNULL)
t=open('flat.tex').read(); b=t[t.index('\\begin{document}'):]
b=b[:b.index('\\section*{Declarations}')] if '\\section*{Declarations}' in b else b
# split into sections
parts=re.split(r'(?m)^(\\section\*?\{[^}]*\})',b); secs={parts[i]:parts[i+1] for i in range(1,len(parts),2)}
caps=[]
def strip_floats(s):
    for m in re.finditer(r'\\caption\{(.*?)\}\s*\\label',s,re.S): caps.append(m.group(1))
    return re.sub(r'\\begin\{(table|figure|algorithm)\*?\}.*?\\end\{\1\*?\}','',s,flags=re.S)
def sents(s):
    s=re.sub(r'(?m)^%.*$','',s); s=strip_floats(s)
    s=re.sub(r'\\label\{[^}]*\}|\\rvdone\{[^}]*\}%?','',s); s=re.sub(r'\s+',' ',s)
    return [x.strip() for x in re.split(r'(?<=[.?!])\s+(?=[A-Z\\])',s) if len(x.split())>=9]
def key(x):
    x=re.sub(r'\\(cite[pt]?|ref|eqref)\{[^}]*\}','',x); x=re.sub(r'\\[a-zA-Z]+\*?','',x); return re.sub(r'[^a-z0-9 ]',' ',x.lower())
S=[(sec,i,x) for sec,body in secs.items() for i,x in enumerate(sents(body))]
cap_s=[('CAPTION',0,x) for c in caps for x in re.split(r'(?<=[.?!])\s+(?=[A-Z\\])',re.sub(r'\s+',' ',c)) if len(x.split())>=9]
allS=S+cap_s
ks=[key(x[2]) for x in allS]
# index by 5-word shingles for speed
from collections import defaultdict
idx=defaultdict(list)
for n,k in enumerate(ks):
    w=k.split()
    for j in range(0,max(1,len(w)-4)): idx[' '.join(w[j:j+5])].append(n)
pairs={}
for n,k in enumerate(ks):
    w=k.split(); cand=defaultdict(int)
    for j in range(0,max(1,len(w)-4)):
        for m in idx[' '.join(w[j:j+5])]:
            if m>n: cand[m]+=1
    for m,c in cand.items():
        if c>=3 and allS[n][0]!=allS[m][0] or (c>=3 and allS[n][0]==allS[m][0] and allS[n][1]!=allS[m][1]):
            r=difflib.SequenceMatcher(None,k,ks[m]).ratio()
            if r>=0.72: pairs[(n,m)]=r
print(len(pairs),'near-duplicate sentence pairs (similarity >= 0.72)')
out=[]
for (n,m),r in sorted(pairs.items(),key=lambda x:-x[1]):
    a,b=allS[n],allS[m]
    out.append(f"[{r:.2f}] {a[0][9:45]}#{a[1]}  <->  {b[0][9:45]}#{b[1]}\n     A: {a[2][:230]}\n     B: {b[2][:230]}")
open('dups.txt','w').write('\n'.join(out)); print('\n'.join(out[:60]))
