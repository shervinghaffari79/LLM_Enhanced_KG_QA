import re,sys,subprocess
sys.path.insert(0,'/tmp/claude-0/s/137078306542/scratchpad/letter')
def labels(aux):
    d={}
    for l in open(aux):
        m=re.match(r'\\newlabel\{([^}]*)\}\{\{(.*?)\}\{(\d+)\}',l)
        if m and not m.group(1).startswith('rv:'):
            lab,num,pg=m.groups(); num=num.replace('Appendix~','').replace('Appendix ~','').strip(); d[lab]=(num,int(pg))
    return d
KIND={'tab':'Table','fig':'Fig.','sec':'Sec.','subsec':'Sec.','app':'Appendix','alg':'Algorithm','eq':'Eq.'}
def index(d):
    idx={}
    for lab,(num,pg) in d.items():
        k=KIND.get(lab.split(':')[0])
        if k: idx[(k,num)]=lab
    return idx
def refpage(pdf,off=2):
    pages=subprocess.run(['pdftotext','-layout',pdf,'-'],capture_output=True,text=True).stdout.split('\f')
    for i,p in enumerate(pages,1):
        if re.search(r'(?m)^\s*References\s*$',p): return i-off
PAT=re.compile(r'(Table|Fig\.|Sec\.|Algorithm|Appendix)~([A-Z]?\.?\d+(?:\.\d+)?) \(p\.~(\d+)\)|Eq\.~\((\d+)\) \(p\.~(\d+)\)|References \(p\.~(\d+)\)')
def run(letter,b_aux,a_aux,b_pdf,a_pdf,apply):
    b=labels(b_aux); a=labels(a_aux); ib=index(b); t=open(letter).read()
    stats={'ok':0,'changed':0,'unknown':[],'wrong_before':[]}
    rb,ra=refpage(b_pdf),refpage(a_pdf)
    def sub(m):
        if m.group(6):
            old=int(m.group(6)); 
            if old!=rb: stats['wrong_before'].append(('References',old,rb))
            stats['changed']+= (ra!=rb); return f'References (p.~{old+(ra-rb)})'
        if m.group(4): kind,num,old='Eq.',m.group(4),int(m.group(5))
        else: kind,num,old=m.group(1),m.group(2),int(m.group(3))
        lab=ib.get((kind,num))
        if lab is None or lab not in a: stats['unknown'].append((kind,num,old)); return m.group(0)
        bp,ap=b[lab][1],a[lab][1]
        if old!=bp: stats['wrong_before'].append((kind,num,old,bp))
        else: stats['ok']+=1
        if ap!=bp: stats['changed']+=1
        new=f'{kind}~({num})' if kind=='Eq.' else f'{kind}~{num}'
        return f'{new} (p.~{old+(ap-bp)})'   # shift by the change measured between the two builds
    nt=PAT.sub(sub,t)
    if apply: open(letter,'w').write(nt)
    return stats
if __name__=='__main__':
    letter,b_aux,a_aux,mode=sys.argv[1:5]
    st=run(letter,b_aux,a_aux,b_aux.replace('.aux','.pdf'),a_aux.replace('.aux','.pdf'),mode=='apply')
    print('before-build matches:',st['ok'],'| would change:',st['changed'],'| unknown items:',st['unknown'],'| letter page != before-build page:',st['wrong_before'])
