import re,sys
exec(open('edit2.py').read().split('# ---------- (1)')[0].replace("src,dst=sys.argv[1:3]\nt=open(src).read()","t=open(sys.argv[1]).read(); dst=sys.argv[2]"))
# (a) strict answers vs hybrid answers (R5-1)
rep('sec:intro',r'''A complementary policy lets the model fall back on its own knowledge only where the graph is silent, and requires it to declare when it does (Section~\ref{subsec:source-policy}).''',
r'''We distinguish answers that must be supported by graph triples from hybrid answers that may also draw on model knowledge. A complementary policy produces the latter: it lets the model fall back on its own knowledge only where the graph is silent, and requires it to declare when it does (Section~\ref{subsec:source-policy}).''')
# (b) units of the store-size figure (R2-9)
rep('sec:memory',r'''but the margin narrows to 1.7 times at 32K (25 against 15).''',
r'''but the margin narrows to 1.7 times at 32K (25 against 15). We report the fraction of raw entries that remain active. Superseded entries and their links still occupy storage, so this fraction does not measure bytes saved, and a smaller active store need not be a more accurate one.''')
# (c) declared sources cannot be ranked by reliability
rep('sec:results',r'''The declarations are self-reports.''',
r'''The declarations are self-reports, the model chooses its own label, and the questions differ across labels, so these conditional accuracies cannot rank the sources by reliability.''')
# (d) strict abstention and entailment checks
rep('sec:discussion',r'''with Qwen3.8-27B on CWQ it reaches 51.0 against 48.5 for the complementary
policy (Section~\ref{subsec:knowledge-interaction}).''',
r'''with Qwen3.8-27B on CWQ it reaches 51.0 against 48.5 for the complementary
policy (Section~\ref{subsec:knowledge-interaction}). A strict abstention may also be
preferable to a correct guess, and where every answer requires documentary support,
strict prompting still needs a check that the cited triples entail the claim.''')
# (e) schema fit
rep('sec:discussion',r'''so it falls 39 and 75 points behind HDQA.''',
r'''so it falls 39 and 75 points behind HDQA. The external comparisons suggest that the fit between a planner and the target schema matters.''')
open(dst,'w').write(t); print('carry-over clarifications applied')
