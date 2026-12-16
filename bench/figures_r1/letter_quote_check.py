import re,subprocess,sys
H='/home/user/LLM_Enhanced_KG_QA/bench/figures_r1/flatten_switches.py'
def flat(src,out):
    subprocess.run(['python3','-I',H,src,out,'new'],check=True,stderr=subprocess.DEVNULL)
    t=open(out).read(); return t[t.index('\\begin{document}'):]
def labels(aux):
    d={}
    for l in open(aux):
        m=re.match(r'\\newlabel\{([^}]*)\}\{\{(.*?)\}\{(\d+)\}',l)
        if m: d[m.group(1)]=m.group(2).replace('Appendix~','').replace('Appendix ~','').strip()
    return d
def norm_ms(s,lab):
    s=re.sub(r'(?m)^%.*$','',s)
    s=re.sub(r'\\ref\{([^}]*)\}',lambda m:lab.get(m.group(1),'?'),s)
    return base(s)
def base(s):
    s=re.sub(r'\\(cite[pt]?|citealp|citet)\{[^}]*\}','',s)
    s=re.sub(r'\([^()]*\b(?:19|20)\d\d[a-z]?\b[^()]*\)','',s)        # author-year in the letter
    s=re.sub(r'\\(label|rvdone|phantomsection)\{[^}]*\}','',s)
    s=s.replace('\\%','%').replace('~',' ').replace('{,}',',').replace('--','-')
    s=re.sub(r'\\[a-zA-Z]+\*?','',s); s=re.sub(r'[^A-Za-z0-9 %,.]',' ',s); s=re.sub(r'\s+',' ',s).lower()
    return s
def blue(letter):
    return [m.group(1) for m in re.finditer(r'\\begingroup\\color\{blue\}\n(.*?)\\endgroup',open(letter).read(),re.S)]
def prose_chunks(b):
    # drop float wrappers; keep prose only
    if 'minipage' in b: return None
    w=base(b).split(); return [' '.join(w[t:t+8]) for t in range(0,max(1,len(w)-7),8)]
if __name__=='__main__':
    letter=sys.argv[1]
    pre=norm_ms(flat("cmp2/pre_condense_src.tex","prevletter/pre_flat.tex"),labels("r_pre/Anonymized-Manuscript-2026-09-16.aux"))
    fin=norm_ms(flat('r_b8/Anonymized-Manuscript-2026-09-16.tex','prevletter/fin_flat.tex'),labels('r_b8/Anonymized-Manuscript-2026-09-16.aux'))
    B=blue(letter); stats=dict(prose=0,float=0,ok_pre=0,ok_fin=0); aff=[]
    for n,b in enumerate(B,1):
        ch=prose_chunks(b)
        if ch is None: stats['float']+=1; continue
        stats['prose']+=1
        mp=[c for c in ch if c not in pre]; mf=[c for c in ch if c not in fin]
        stats['ok_pre']+= not mp; stats['ok_fin']+= not mf
        if mf: aff.append((n,len(mp),len(mf),len(ch),re.sub(r'\s+',' ',b)[:100]))
    print(stats)
    for a in aff: print('  [%d] missing vs earlier text %d | vs restored text %d of %d | %s'%a)
