import re,sys
exec(open('edit2.py').read().split('# ---------- (1)')[0].replace("src,dst=sys.argv[1:3]\nt=open(src).read()","t=open(sys.argv[1]).read(); dst=sys.argv[2]"))
a=open('abstract.txt').read().replace(", as we state.",".")
a=a.replace(" Benchmarks, detectors and judges limit these conclusions.","")   # closing sentence removed at the author's request
hl=open('hl.txt').read().split('\n')
s,e=block(t,'front matter'); body=t[s:e]
i=body.index('\\begin{abstract}')+len('\\begin{abstract}'); j=body.index('\\end{abstract}')
tail=re.search(r'((?:\s*\\rvdone\{[^}]*\}%?)*\s*)$',body[i:j]).group(1)
body=body[:i]+'\n'+a+'\n'+tail.lstrip('\n')+body[j:]
hi=body.index('\\begin{highlights}')+len('\\begin{highlights}'); hj=body.index('\\end{highlights}')
body=body[:hi]+'\n'+'\n'.join('\\item '+h for h in hl)+'\n'+body[hj:]
t=t[:s]+body+t[e:]; open(dst,'w').write(t); print('abstract words:',len(a.replace('\\%','%').split()))
