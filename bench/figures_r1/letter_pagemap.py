import re,subprocess,collections,sys
def pages(pdf):
    out=subprocess.run(['pdftotext','-layout',pdf,'-'],capture_output=True,text=True).stdout
    pg=out.split('\f')
    return [re.sub(r'-\n','',re.sub(r'\s+',' ',p)).strip() for p in pg if p.strip()!='' or True]
def norm(s): return re.sub(r'\s+',' ',s)
def build(before_pdf,after_pdf):
    B=pages(before_pdf); A=pages(after_pdf); mp={}
    Aj=[norm(x) for x in A]
    for i,p in enumerate(B,1):
        w=p.split(); 
        if len(w)<60: continue
        votes=collections.Counter()
        for frac in (0.12,0.3,0.5,0.7,0.88):
            s=int(len(w)*frac); ph=' '.join(w[s:s+9])
            for j,a in enumerate(Aj,1):
                if ph in a: votes[j]+=1
        if votes: mp[i]=votes.most_common(1)[0][0]
    return mp
if __name__=='__main__':
    mp=build(sys.argv[1],sys.argv[2]); print(len(mp),'pages mapped'); print({k:v for k,v in mp.items() if k!=v and k in range(36,100)})
