import re,sys,json
def labels(p):
    d={}
    for l in open(p):
        m=re.match(r'\\newlabel\{([^}]*)\}\{\{(.*?)\}\{(\d+)\}',l)
        if m and not m.group(1).startswith('rv:'):
            lab,num,pg=m.groups(); num=num.replace('Appendix~','').replace('Appendix ~','').strip(); d[lab]=(num,int(pg))
    return d
def index(d):
    idx={}
    for lab,(num,pg) in d.items():
        kind=lab.split(':')[0]
        k={'tab':'Table','fig':'Fig','sec':'Section','subsec':'Section','app':'Appendix','alg':'Algorithm','eq':'Eq'}.get(kind)
        if k: idx[(k,num)]=lab
    return idx
ITEM=re.compile(r'(Section|Sections|Table|Tables|Fig\.|Figs\.|Appendix|Algorithm)~([A-Z]?\.?[0-9]+(?:\.[0-9]+)?[a-z]?)')
PAGE=re.compile(r'pp?\.~(\d+)(?:--(\d+))?')
def process(text,before,after,apply,mp=None):
    ib=index(before); stats={'match':0,'mismatch':[],'changed':0,'untied':0}
    out=[];pos=0
    for m in PAGE.finditer(text):
        a,b=int(m.group(1)),m.group(2)
        # find nearest preceding item within 60 chars, with no sentence break in between
        win=text[max(0,m.start()-70):m.start()]
        its=list(ITEM.finditer(win))
        if not its: stats['untied']+=1; continue
        it=its[-1]; k=it.group(1).rstrip('s') if it.group(1) in('Sections','Tables','Figs.') else it.group(1)
        k={'Fig.':'Fig','Figs':'Fig'}.get(k,k)
        lab=ib.get((k,it.group(2)))
        if lab is None: stats['untied']+=1; continue
        bp=before[lab][1]; ap=after[lab][1]
        if a==bp or (a==bp+1 and False):
            stats['match']+=1
            if ap!=bp:
                shift=ap-bp
                new=f"{ap}" if not b else f"{ap}--{int(b)+shift}"
                rep='p.~' if not b else 'pp.~'
                out.append((m.start(),m.end(),rep+new)); stats['changed']+=1
        else:
            stats['mismatch'].append((it.group(0),a,b,lab,bp))
            if mp is not None:
                shift=ap-bp
                na=mp.get(a,a+shift); nb=mp.get(int(b),int(b)+shift) if b else None
                if (na,nb)!=(a,int(b) if b else None):
                    rep='p.~' if not b else 'pp.~'
                    out.append((m.start(),m.end(),rep+(str(na) if not b else f"{na}--{nb}"))); stats['changed']+=1
    if apply:
        for s,e,r in sorted(out,reverse=True): text=text[:s]+r+text[e:]
    return text,stats
if __name__=='__main__':
    tex,b,a,mode=sys.argv[1:5]
    sys.path.insert(0,__import__("os").path.dirname(__import__("os").path.abspath(__file__))); import pagemap
    raw=pagemap.build(b.replace('.aux','.pdf'),a.replace('.aux','.pdf'))
    OFF=int(sys.argv[5]) if len(sys.argv)>5 else 2   # PDF index minus printed page number
    mp={k-OFF:v-OFF for k,v in raw.items() if k-OFF>0}
    t=open(tex).read(); nt,st=process(t,labels(b),labels(a),mode=='apply',mp)
    print('matched before-build:',st['match'],'| would change:',st['changed'],'| untied:',st['untied'],'| not matching before-build:',len(st['mismatch']))
    for x in st['mismatch']: print('  MISMATCH',x)
    if mode=='apply': open(tex,'w').write(nt)
