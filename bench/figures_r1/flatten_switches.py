r"""Resolve the revision switches (\ifrvtext, \ifrvfigs, \ifrvtabs, \ifrvannot) and the swap macros into a plain source.
usage: flatten_switches.py in.tex out.tex old|new"""
import re,sys
src,dst,mode=sys.argv[1:4]
t=open(src).read()
on={'rvtext':mode=='new','rvfigs':mode=='new','rvtabs':mode=='new','rvannot':False}
TOK=re.compile(r'\\(if[a-zA-Z@]+|else|fi)(?![a-zA-Z@])')
def resolve(s):
    out=[];i=0
    while True:
        m=None
        for mm in TOK.finditer(s,i):
            if mm.group(1)[2:] in on and mm.group(1).startswith('if'): m=mm;break
        if not m: out.append(s[i:]); break
        out.append(s[i:m.start()])
        name=m.group(1)[2:]; depth=0; j=m.end(); els=None
        for mm in TOK.finditer(s,j):
            w=mm.group(1)
            if w.startswith('if'): depth+=1
            elif w=='fi':
                if depth==0: end=mm; break
                depth-=1
            elif w=='else' and depth==0 and els is None: els=mm
        a=s[m.end():els.start()] if els else s[m.end():end.start()]
        b=s[els.end():end.start()] if els else ''
        out.append(resolve(a if on[name] else b)); i=end.end()
    return ''.join(out)
def args(s,i,n):
    res=[]
    for _ in range(n):
        while s[i] in ' \n': i+=1
        assert s[i]=='{',(s[i-40:i+40])
        d=0
        for j in range(i,len(s)):
            d+= s[j]=='{'; d-= s[j]=='}'
            if d==0: res.append(s[i+1:j]); i=j+1; break
    return res,i
def expand(s,name,n,f):
    out=[];i=0;pat=re.compile(r'\\%s(?![a-zA-Z@])'%name)
    while True:
        m=pat.search(s,i)
        if not m: out.append(s[i:]); break
        out.append(s[i:m.start()]); a,i=args(s,m.end(),n)
        out.append(f(*a))
        if s[i:i+1]=='%': i+=1
    return ''.join(out)
pre,body=t.split('\\begin{document}',1)
body=resolve(body)
new=mode=='new'
for name,n,f in [('rvdone',1,lambda a:''),('rvbox',5,lambda *a:''),('rvfignote',1,lambda a:''),
                 ('rvhl',2,lambda a,b:b),('rvswap',2,lambda a,b:b if new else a),('rvtswap',2,lambda a,b:b if new else a),
                 ('rvbest',1,lambda a:('{\\bfseries\\boldmath %s}'%a) if new else a),('rvboldkey',1,lambda a:('\\par\\raggedright\\footnotesize %s'%a) if new else ''),
                 ('rvtabref',1,lambda a:'Table~\\ref{%s}'%a if new else 'a new table (hidden)')]:
    body=expand(body,name,n,f)
body=re.sub(r'(?m)^% revised section:.*\n','',body)
assert not re.search(r'\\(ifrv|rvhl|rvbox|rvswap|rvtswap|rvbest|rvdone)',body), re.search(r'.{80}\\(ifrv|rvhl|rvbox|rvswap|rvtswap|rvbest|rvdone).{80}',body,re.S).group(0)
open(dst,'w').write(pre+'\\begin{document}'+body)
