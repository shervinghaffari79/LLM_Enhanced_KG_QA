import re,sys
exec(open('edit2.py').read().split('# ---------- (1)')[0].replace("src,dst=sys.argv[1:3]\nt=open(src).read()","t=open(sys.argv[1]).read(); dst=sys.argv[2]"))
old=open('../my_manuscript_old_structure.tex').read()
i=old.index('We asked one question in two settings'); j=old.index('%\\clearpage\n\\appendix\n\\else',i)
concl=old[i:j]
# --- Conclusion
a,b=block(t,'sec:conclusion'); body=t[a:b]
k=body.index('%\\clearpage'); head=re.match(r'(\\section\{Conclusion\}\\label\{sec:conclusion\}\n(?:\\rvdone\{[^}]*\}%\n)*\n?)',body).group(1)
t=t[:a]+head+concl+body[k:]+t[b:]
# --- 6.1 published systems
rep('sec:results',r'''The published rows of Table~\ref{tab:main} come from other splits and partly
other metrics, so we also compare HDQA with external systems on identical
questions''',
r'''Placed against the published rows, HDQA-complementary's 85.5 on WebQSP is level with
the fine-tuned RoG and GNN-RAG (85.7) and above Think-on-Graph with GPT-4 (82.6),
FiDeLiS (84.4) and UniKGQA (77.2), with a small backbone and no training. On CWQ its
58.9 is level with Interactive-KBQA (59.2) and trails the stronger trained or
larger-backbone systems (62.6 to 76.2), consistent with those relying on a trained
retriever or a larger model. This placement is indicative only: the published rows
come from other splits and partly other metrics, so we also compare HDQA with
external systems on identical questions''')
# --- 7.2 orientation paragraph
rep('sec:memory',r'''judges and splits differ from ours, so we draw no ranking from them.''',
r'''judges and splits differ from ours, so we draw no ranking from them. They do show
where the mechanism helps. On the knowledge-update type, which write-time supersession
targets, DCM's $J$ of 86.1 is second only to EverMemOS (89.7) among the systems that
report it, whereas on multi-session and temporal questions it is below most of them.
On the 446 adversarial LoCoMo questions, which have no correct answer, the system
abstains on 67.9\% (Table~\ref{tab:locomo-memory}), the memory counterpart of the
selective answering examined in Section~\ref{subsec:selective}: a memory that answers
an unanswerable question fails in the same way as a grounded generator that asserts an
unsupported claim \citep{kamath2020selective}.''')
# --- 7.4 synthesis before the memory limitations
syn=r'''Taken together, the memory results locate the benefit of write-time canonicalization.
It appears where facts are repeated and corrected. On the consolidation streams the
active store falls to 59 to 65\% of the raw entries and accuracy rises
(Table~\ref{tab:fact-consolidation}), the ablation attributes the accuracy gain to
supersession rather than to the other elements (Fig.~\ref{fig:memory-write-path}B),
and because retired entries stay linked to their replacements, a history-preserving
read path can still answer questions about the past, on the blind benchmark and in
the joint task (Fig.~\ref{fig:memory-write-path}D, Table~\ref{tab:joint-task}). It does
not appear where facts rarely change: on LoCoMo and LongMemEval-S, DCM matches a
reranked flat store and shrinks the store by 2.7 to 8.7\%
(Table~\ref{tab:memory-real}). The mechanism is therefore better understood as a way to
bound and correct a store whose contents change than as a general accuracy gain for
dialogue, and its value will depend on the conflict detector, the least robust part of
the write path (Section~\ref{subsec:memory-forgetting}).

'''
a,b=block(t,'sec:memory'); body=t[a:b]; k=body.index('\\subsection{Memory Limitations}')
t=t[:a]+body[:k]+syn+body[k:]+t[b:]
open(dst,'w').write(t); print('constructive edits applied')
