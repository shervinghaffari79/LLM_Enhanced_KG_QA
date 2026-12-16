import re,sys
src,dst=sys.argv[1:3]
t=open(src).read()
TOK=re.compile(r'\\(if[a-zA-Z@]+|else|fi)(?![a-zA-Z@])')
def block(t,label):
    m=re.search(r'% revised section: '+re.escape(label)+r'\n\\ifrvtext\n',t); st=m.end(); depth=0
    for mm in TOK.finditer(t,st):
        w=mm.group(1)
        if w.startswith('if'): depth+=1
        elif w=='fi': depth-=1
        elif w=='else' and depth==0: return st,mm.start()
def rep(label,old,new,regex=False):
    global t
    a,b=block(t,label); body=t[a:b]
    pat=old if regex else r'\s+'.join(re.escape(x) for x in old.split())
    ms=list(re.finditer(pat,body,re.S))
    assert len(ms)==1,(label,len(ms),old[:60])
    body=body[:ms[0].start()]+new+body[ms[0].end():]
    t=t[:a]+body+t[b:]

# ---------- (1) numbers for the answer-presence control live in Results; the Discussion keeps the interpretation
rep('sec:results',r'''which is where its advantage comes from.''',
r'''which is where its advantage comes from. For full HDQA the answer is present more
often at all three budgets (33 : 15 discordant questions, $p = 0.013$ at the adaptive
budget; $p = 0.010$ at 600 tokens; 36 : 14, $p = 0.003$ at 1{,}000 tokens); without
decomposition the corresponding $p$ values are 0.134, 0.040 and 0.058.''')
rep('sec:discussion',r'''On held-out CWQ questions, full HDQA (decomposition plus
relation-guided retrieval) places the answer in the context more often than dense
retrieval (65.5 against 56.5\%, 33 : 15, $p = 0.013$ at the adaptive budget; 60.5
against 51.5\%, $p = 0.010$ at 600 tokens; 66.5 against 55.5\%, 36 : 14,
$p = 0.003$ at 1{,}000 tokens), and relation-guided retrieval without decomposition
shows the same direction (62.5, 59.5 and 63.0\%, $p = 0.134, 0.040, 0.058$), yet the
accuracy gain is not significant''',
r'''On held-out CWQ questions, relation-guided retrieval places the answer in the
context more often than dense retrieval at all three budgets, with and without
decomposition (Section~\ref{subsec:ablation}), yet the accuracy gain is not significant''')
# ---------- (2) subgraph-size stratification: the numbers live in Appendix D
rep('sec:discussion',r'''Stratifying by supplied subgraph size refines the picture
(\ref{app:stratified}). On WebQSP the gap to
dense retrieval is largest on small subgraphs and closes as they grow, from 27.1
to 16.2 and 2.8 points, the last within noise. The change comes from dense
retrieval: the share of questions it answers rises from 67.8\% to 80.7\% with
subgraph size, while HDQA-strict answers about 80\% throughout
(\ref{app:stratified}). On CWQ the gap widens slightly instead, from 3.3
to 7.1 points. The advantage of relation-guided retrieval is therefore not
concentrated in the larger subgraphs, and we do not have a tested explanation for
why dense retrieval abstains more often on the small WebQSP subgraphs.''',
r'''Stratifying by supplied subgraph size (\ref{app:stratified}) shows that the
advantage is not concentrated in the larger subgraphs. On WebQSP the gap to dense
retrieval is largest on small subgraphs and closes as they grow, because dense
retrieval answers more questions in larger graphs while HDQA-strict answers about
the same share throughout; on CWQ the gap widens slightly instead. We do not have a
tested explanation for why dense retrieval abstains more often on the small WebQSP
subgraphs.''')
# ---------- (3) pruning saving: quantified in Section 6.6
rep('sec:discussion',r'''At the context sizes
in Table~\ref{tab:efficiency}, pruning saves 584 input tokens per question on
WebQSP (30.4\%) and 1{,}224 on CWQ (42.7\%), which is not large enough in these
settings to justify losing 3.2 to 4.6 points, so we recommend a larger
budget than our default.''',
r'''At the context sizes
of Table~\ref{tab:efficiency}, the saving of 30\% of the input tokens on WebQSP and
43\% on CWQ is not large enough in these settings to justify losing 3.2 to 4.6
points, so we recommend a larger budget than our default.''')
# ---------- (4) repeat runs and failed calls: reported in Sections 5.4 and 5.5
rep('sec:discussion',r'''Each configuration was run once per dataset. Three repeat runs on 150 CWQ
questions put the run-to-run standard deviation at 0.4 to 0.8 points for the HDQA
arms and 1.9 points for the no-retrieval baseline, with 8.7 to 14.7\% of
individual answers changing between runs, so differences of one or two points
should not be interpreted; the differences we draw conclusions from are several
times larger and are tested on paired questions. The WebQSP and CWQ runs pre-date
the counter for failed API calls, and a failed call parses as an abstention. The
logs bound this effect: no empty prediction in any run came from a call that
returned no output, so the abstentions in Table~\ref{tab:coverage} are genuine.''',
r'''Each configuration was run once per dataset. With the repeat-run variation of
Section~\ref{subsec:statistics} (0.4 to 0.8 points for the HDQA arms), differences of
one or two points should not be interpreted; the differences we draw conclusions from
are several times larger and are tested on paired questions. The bound on failed API
calls in Section~\ref{subsec:implementation} applies to the WebQSP and CWQ
abstentions in Table~\ref{tab:coverage}.''')
# ---------- (5) memory limitations: detailed in Section 7
rep('sec:discussion',r'''The memory results carry further limitations. On both conversational
benchmarks the main answers are judged by the model that produced them, and the
main LongMemEval-S score covers the 470 answerable instances rather than all 500;
raw per-run logs from the main gpt-5.4-nano memory evaluations are unavailable, so
the two conflicting 32K FactConsolidation store sizes (59.3\% and 64.8\%) cannot be
reconciled retrospectively.''',
r'''The memory results carry further limitations, set out in
Sections~\ref{subsec:memory-forgetting} and \ref{subsec:memory-limitations}: the main
answers on both conversational benchmarks are judged by the model that produced them,
the main LongMemEval-S score covers 470 of the 500 instances, and raw per-run logs
from the main gpt-5.4-nano memory evaluations are unavailable, so two conflicting 32K
FactConsolidation store sizes cannot be reconciled retrospectively.''')
# ---------- (6) introduction: define the complementary policy once, in Section 4.7
rep('sec:intro',r'''Under a complementary policy the graph decides whenever it supports an answer, and the model may answer from its own knowledge only where the graph is silent and must declare when it does.''',
r'''A complementary policy lets the model fall back on its own knowledge only where the graph is silent, and requires it to declare when it does (Section~\ref{subsec:source-policy}).''')
open(dst,'w').write(t); print('dedup edits applied')
