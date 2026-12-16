"""Stage 1: put the pre-condensation (cc943ff) section bodies back into the current file's revised branches,
keeping the current floats (tables, figures, algorithms) so their captions and notes stay as they are."""
import re,sys
cur_p,pre_p,out_p=sys.argv[1:4]
KEEP_CURRENT_FLOATS=len(sys.argv)>4 and sys.argv[4]=='keep-current-floats'
cur=open(cur_p).read(); pre=open(pre_p).read()
TOK=re.compile(r'\\(if[a-zA-Z@]+|else|fi)(?![a-zA-Z@])')
def blocks(t):
    res={}
    for m in re.finditer(r'% revised section: ([^\n]*)\n\\ifrvtext\n',t):
        st=m.end(); depth=0
        for mm in TOK.finditer(t,st):
            w=mm.group(1)
            if w.startswith('if'): depth+=1
            elif w=='fi': depth-=1
            elif w=='else' and depth==0:
                res[m.group(1).strip()]=(st,mm.start()); break
    return res
FL=re.compile(r'\\begin\{(table|figure|algorithm)(\*?)\}.*?\\end\{\1\2\}',re.S)
def floats(txt): 
    d={}
    for m in FL.finditer(txt):
        lab=re.search(r'\\label\{([^}]*)\}',m.group(0))
        if lab: d[lab.group(1)]=m.group(0)
    return d
cb=blocks(cur); pb=blocks(pre)
curfl={}
for k,(a,b) in cb.items(): curfl.update(floats(cur[a:b]))   # revised branches only
log=[]
out=cur; 
for key in sorted(cb,key=lambda k:-cb[k][0]):   # replace from the end so offsets stay valid
    if key=='front matter' or key not in pb: continue
    ps,pe=pb[key]; body=pre[ps:pe]
    def swap(m):
        lab=re.search(r'\\label\{([^}]*)\}',m.group(0))
        if lab and lab.group(1) in curfl:
            if curfl[lab.group(1)]!=m.group(0): log.append(lab.group(1))
            return curfl[lab.group(1)]
        return m.group(0)
    if KEEP_CURRENT_FLOATS: body=FL.sub(swap,body)
    cs,ce=cb[key]; out=out[:cs]+body+out[ce:]
open(out_p,'w').write(out)
print('sections restored:',[k for k in cb if k!='front matter' and k in pb])
print('floats replaced by their current versions:',len(log))
