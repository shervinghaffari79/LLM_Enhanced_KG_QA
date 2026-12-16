"""
Tables for the revised manuscript, written from the verified data layer (bench/figures_r1/data.py): every number is read
from stored results and checked there. They replace the charts that were not kept (Figs. 6 and 15 and the knowledge-flow,
provenance-audit and forest-plot candidates) and add the revision's new computations.

Each table is a complete float in the manuscript's style (caption above, booktabs, scriptsize) and is written to
tables_revision/<label>.tex.

    python3 -I bench/figures_r1/tables.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import data as D  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "tables_revision"
SETN = {"webqsp": "WebQSP", "cwq": "CWQ", "metaqa3": "MetaQA 3-hop"}


def f1(x) -> str:
    return f"{float(x):.1f}"


def sgn(x) -> str:
    x = float(x)
    return f"$+{x:.1f}$" if x > 0 else (f"${x:.1f}$" if x < 0 else "$0.0$")


def pval(p: float) -> str:
    return "$<0.001$" if p < 0.001 else f"{p:.3f}" if p < 0.9995 else "1.000"


def best(vals, higher: bool = True) -> set[int]:
    """Positions of the best value (every tie); none when fewer than two values are compared or all are equal.
    Values are compared as displayed (one decimal), so a bold cell is never visibly equal to a plain one."""
    xs = [round(float(v), 1) if v is not None else None for v in vals]
    real = [x for x in xs if x is not None]
    if len(real) < 2 or len(set(real)) == 1:
        return set()
    b = max(real) if higher else min(real)
    return {i for i, x in enumerate(xs) if x == b}


def bf(text: str, on: bool) -> str:
    return f"\\textbf{{{text}}}" if on else text


def table(label: str, caption: str, spec: str, body: list[str], note: str = "") -> str:
    tail = f"\\par\\raggedright\\footnotesize {note}\n" if note else ""
    return ("\\begin{table}[!htbp]\n" f"\\caption{{{caption}}}\n" f"\\label{{{label}}}\n" "\\centering\n\\scriptsize\n"
            f"\\begin{{tabular}}{{{spec}}}\n\\toprule\n" + "\n".join(body) + "\n\\bottomrule\n\\end{tabular}\n" + tail + "\\end{table}\n")


# ----------------------------------------------------------------------------------- KGQAGen stress test (replaces Fig. 6)
def t_stress(d) -> str:
    acc = {(r["regime"], r["arm"]): r for r in d["stress"]}
    pr = {r["regime"]: r for r in d["stress_paired"]}
    io = acc[("all", "IO")]
    regs = [("complete_hard", "100\\%", "hard"), ("complete_random", "100\\%", "random"), ("proof75_random", "75\\%", "random"),
            ("proof50_random", "50\\%", "random")]

    def cell(reg, arm, on):
        r = acc[(reg, arm)]
        return f"{bf(f1(r['acc']), on)} [{f1(r['ci_lo'])}, {f1(r['ci_hi'])}]"
    body = ["\\makecell{Proof\\\\edges} & Distractors & HDQA-strict & \\makecell{Dense\\\\retrieval} & \\makecell{HDQA-\\\\complementary} & "
            "\\makecell{Strict $-$\\\\dense} & Pairs & $p$ & \\makecell{No \\texttt{ANSWER:}\\\\(\\%)} \\\\", "\\midrule"]
    for reg, kept, dis in regs:
        p = pr[reg]
        b = best([acc[(reg, a)]["acc"] for a in ("strict", "dense", "comp")])
        body.append(f"{kept} & {dis} & {cell(reg, 'strict', 0 in b)} & {cell(reg, 'dense', 1 in b)} & {cell(reg, 'comp', 2 in b)} & {sgn(p['diff_pp'])} & "
                    f"{p['strict_only']} : {p['dense_only']} & {pval(p['p_exact_mcnemar'])} & {f1(acc[(reg, 'comp')]['noncompliance'])} \\\\")
    cap = ("KGQAGen accuracy with complete proofs (hard or random distractors) and with 75\\% or 50\\% of proof edges kept, using "
           "anchors derived from the question (Qwen3.8-27B, $n = 200$ per regime). Accuracy in \\%, 95\\% Wilson intervals in "
           "brackets. Strict $-$ dense is the paired difference in points; pairs are questions answered only by HDQA-strict : only "
           "by dense retrieval ($p$, exact McNemar test). The last column is the share of HDQA-complementary replies without an "
           f"\\texttt{{ANSWER:}} field. The no-retrieval baseline scores {f1(io['acc'])} [{f1(io['ci_lo'])}, {f1(io['ci_hi'])}].")
    return table("tab:kgqagen-stress", cap, "@{}llccccccc@{}", body,
                 "Bold: best accuracy in each row. Hard distractors are triples from other questions, not contradicting facts "
                 "about the same entity.")


# ----------------------------------------------------------------------------------- lost known answers, gpt-5.4-nano (Table 9 sample)
def t_lost(d) -> str:
    body = ["& & & \\multicolumn{4}{c}{Abstained; answer first missing} & & \\multicolumn{2}{c}{Recovered} \\\\",
            "\\cmidrule(lr){4-7}\\cmidrule(lr){9-10}",
            "Dataset & Known & Lost & \\makecell{Not in\\\\subgraph} & \\makecell{Missed by\\\\traversal} & \\makecell{Pruned\\\\out} & "
            "\\makecell{In\\\\context} & \\makecell{Answered\\\\wrongly} & \\makecell{No\\\\pruning} & \\makecell{Compl.\\\\policy} \\\\", "\\midrule"]
    for r in d["lost_stages"]:
        b = best([r["recovered_without_pruning"], r["recovered_by_complementary"]])
        body.append(f"{SETN[r['set']]} & {r['known']} & {r['lost']} & {r['not_in_subgraph']} & {r['missed_by_traversal']} & "
                    f"{r['dropped_by_pruning']} & {r['in_context_abstained']} & {r['answered_wrongly']} & "
                    f"{bf(str(r['recovered_without_pruning']), 0 in b)} & {bf(str(r['recovered_by_complementary']), 1 in b)} \\\\")
    cap = ("Where the questions the backbone answers without retrieval (known) are lost under the strict policy (gpt-5.4-nano, "
           "the sample of Table~\\ref{tab:knowledge}). Lost abstentions are assigned to the first stage at which the gold answer is "
           "missing; lost questions answered with a wrong entity are counted separately. The last two columns count lost "
           "questions that are answered correctly without pruning or under the complementary policy.")
    return table("tab:lost-stages", cap, "@{}lrrrrrrrrr@{}", body, "Bold: the remedy that recovers more lost questions.")


# ----------------------------------------------------------------------------------- knowledge flows by stage, Qwen (Sankey data)
def t_flows(d) -> str:
    agg = {}
    for r in d["flows"]:
        k = (r["set"], r["policy"])
        a = agg.setdefault(k, {"preserved": 0, "gained": 0, "still_wrong": 0, "not_retrieved": 0, "pruned_out": 0,
                               "in_context_abstained": 0, "in_context_wrong": 0})
        n = int(r["n"])
        if r["verdict"] == "lost":
            a[r["stage"]] += n
        elif r["verdict"] in a:
            a[r["verdict"]] += n
    body = ["& & & \\multicolumn{4}{c}{Known, lost; answer first missing} & \\multicolumn{2}{c}{Unknown} \\\\",
            "\\cmidrule(lr){4-7}\\cmidrule(lr){8-9}",
            "Dataset & Policy & \\makecell{Known,\\\\preserved} & \\makecell{Not\\\\retrieved} & \\makecell{Pruned\\\\out} & "
            "\\makecell{In context,\\\\abstained} & \\makecell{In context,\\\\wrong} & Gained & \\makecell{Still\\\\wrong} \\\\", "\\midrule"]
    cols = [("preserved", True), ("not_retrieved", False), ("pruned_out", False), ("in_context_abstained", False),
            ("in_context_wrong", False), ("gained", True), ("still_wrong", False)]
    for ds in ("webqsp", "cwq"):
        pols = ("strict", "complementary")
        win = {k: best([agg[(ds, p_)][k] for p_ in pols], hi) for k, hi in cols}
        for i, pol in enumerate(pols):
            a = agg[(ds, pol)]
            cells = " & ".join(bf(str(a[k]), i in win[k]) for k, _ in cols)
            body.append(f"{SETN[ds] if i == 0 else ''} & {pol.capitalize()} & {cells} \\\\")
        if ds == "webqsp":
            body.append("\\midrule")
    cap = ("What retrieval does to the questions the backbone answers correctly without retrieval (known) and to the rest "
           "(unknown), by the first pipeline stage at which the gold answer is missing (Qwen3.8-27B, $n = 200$ per dataset). \\emph{Not retrieved}: no retrieved triple contains a gold answer "
           "string; \\emph{pruned out}: a retrieved answer is not kept in the context; \\emph{in context}: the answer string is in "
           "the context. Both policies share the retrieval and the pruned context.")
    return table("tab:knowledge-stages", cap, "@{}llrrrrrrr@{}", body,
                 "Bold: the better policy within each dataset (more preserved or gained, fewer lost or still wrong).")


# ----------------------------------------------------------------------------------- provenance audit and reply format
def t_provenance(d) -> str:
    body = ["\\multicolumn{6}{@{}l}{\\textit{(a) Audit of the declared source}} \\\\",
            "Declared source & $n$ & Fully entailed & Partly entailed & Not entailed & Label correct \\\\", "\\midrule"]
    for r in d["provenance"]["audit"]:
        n = int(r["n"])
        body.append(f"{r['declared_source'].capitalize()} & {n} & {r['full']} ({100 * int(r['full']) / n:.1f}) & {r['partial']} & "
                    f"{r['none']} & {r['label_valid']} ({100 * int(r['label_valid']) / n:.1f}) \\\\")
    body += ["\\midrule", "\\multicolumn{6}{@{}l}{\\textit{(b) Reply format}} \\\\",
             "Backbone & Dataset & $n$ & \\multicolumn{2}{c}{\\texttt{SOURCE} label given (\\%)} & \\texttt{ANSWER:} field given (\\%) \\\\",
             "\\midrule"]
    comp = d["provenance"]["compliance"]
    logged = lambda v: None if str(v) == "" else float(v)  # noqa: E731
    win = {}
    for ds in {r["set"] for r in comp}:
        rows = [r for r in comp if r["set"] == ds]
        bs, ba = best([r["source_label_given"] for r in rows]), best([logged(r["answer_field_given"]) for r in rows])
        for i, r in enumerate(rows):
            win[(r["backbone"], ds)] = (i in bs, i in ba)
    for r in comp:
        on_s, on_a = win[(r["backbone"], r["set"])]
        ans = bf(f1(r["answer_field_given"]), on_a) if str(r["answer_field_given"]) != "" else "not logged"
        n = f"{int(r['n']):,}".replace(",", "{,}")
        body.append(f"{r['backbone']} & {SETN[r['set']]} & {n} & \\multicolumn{{2}}{{c}}{{{bf(f1(r['source_label_given']), on_s)}}} & {ans} \\\\")
    cap = ("Provenance and reply format under the complementary policy. (a) 88 gpt-5.4-nano answers (30 WebQSP, 30 CWQ, 28 "
           "KGQAGen-ret.) sampled across declared sources; an independent model (gpt-6-luna) judged whether the replayed context "
           "entails the answer and whether the declared \\texttt{SOURCE} label is correct. Percentages of $n$ in parentheses. "
           "(b) Share of complementary replies that state a \\texttt{SOURCE} label and an \\texttt{ANSWER:} field.")
    return table("tab:provenance-audit", cap, "@{}llcccc@{}", body, "Bold in (b): highest share within each dataset.")


# ----------------------------------------------------------------------------------- memory on real conversations (replaces Fig. 15 A-B)
CAT = {"overall": "Overall", "single_hop": "Single-hop", "multi_hop": "Multi-hop", "temporal": "Temporal", "open_domain": "Open-domain",
       "knowledge-update": "Knowledge update", "multi-session": "Multi-session", "single-session-assistant": "Single-session, assistant",
       "single-session-preference": "Single-session, preference", "single-session-user": "Single-session, user",
       "temporal-reasoning": "Temporal reasoning"}


def t_memory_real(d) -> str:
    acc = {(r["benchmark"].split(" ")[0], r["arm"]): r["judged_acc"] for r in d["memory_real"]["real"]}
    arms = [("Flat memory", "Flat memory"), ("DCM (stored read path)", "DCM"),
            ("Flat + rerank (RAW-RAG-lite)", "Flat memory, reranked"), ("DCM overlay + rerank", "DCM, reranked, history kept")]
    body = ["\\multicolumn{5}{@{}l}{\\textit{(a) Judged accuracy (\\%)}} \\\\",
            "\\multicolumn{3}{@{}l}{Read path} & LoCoMo & LongMemEval-S \\\\", "\\midrule"]
    win = {b_: best([acc[(b_, k)] for k, _ in arms]) for b_ in ("LoCoMo", "LongMemEval-S")}
    for i, (k, lab) in enumerate(arms):
        body.append(f"\\multicolumn{{3}}{{@{{}}l}}{{{lab}}} & {bf(f1(acc[('LoCoMo', k)]), i in win['LoCoMo'])} & "
                    f"{bf(f1(acc[('LongMemEval-S', k)]), i in win['LongMemEval-S'])} \\\\")
    body += ["\\midrule", "\\multicolumn{5}{@{}l}{\\textit{(b) Judge agreement, Cohen's $\\kappa$}} \\\\",
             "Benchmark & Category & $n$ & DCM & Flat memory \\\\", "\\midrule"]
    order = {"LoCoMo": ["overall", "single_hop", "multi_hop", "temporal", "open_domain"],
             "LongMemEval-S": ["overall", "knowledge-update", "multi-session", "single-session-assistant", "single-session-preference",
                               "single-session-user", "temporal-reasoning"]}
    kap = {(r["benchmark"], r["category"]): r for r in d["kappa"]}
    for b, cats in order.items():
        for i, c in enumerate(cats):
            r = kap[(b, c)]
            body.append(f"{b if i == 0 else ''} & {CAT[c]} & {r['n']} & {float(r['kappa_dcm']):.2f} & {float(r['kappa_flat']):.2f} \\\\")
        if b == "LoCoMo":
            body.append("\\cmidrule(lr){1-5}")
    mp = d["memory_paired"]
    cap = ("Memory on real conversations with the Qwen3.8-27B reader and judge. (a) Judged accuracy on LoCoMo (307 answerable "
           "questions) and a 144-question LongMemEval-S subset; the reranked DCM read path keeps superseded entries retrievable. "
           "Reranked DCM minus reranked flat memory: LoCoMo "
           f"{sgn(mp['locomo']['diff_pp'])} points (95\\% conversation-bootstrap CI [{sgn(mp['locomo']['ci_lo'])}, "
           f"{sgn(mp['locomo']['ci_hi'])}]); LongMemEval-S {mp['longmemeval']['dcm_only']} : {mp['longmemeval']['flat_only']} "
           f"questions, $p = {pval(mp['longmemeval']['p_exact_mcnemar'])}$ (exact McNemar). (b) Agreement between the reader-model "
           "judge and an independent judge (gpt-6-luna), overall and by question category.")
    return table("tab:memory-real", cap, "@{}llccc@{}", body, "Bold in (a): best read path on each benchmark.")


# ----------------------------------------------------------------------------------- joint HDQA + memory task (replaces Fig. 15 C)
def t_joint(d) -> str:
    names = {"HDQA only": "HDQA, no memory", "HDQA + flat memory": "HDQA + flat memory",
             "HDQA + DCM without supersession": "HDQA + DCM without supersession", "HDQA + full DCM": "HDQA + DCM",
             "HDQA + full transcript (reference)": "HDQA + full transcript (reference)",
             "HDQA(PPAP) + full DCM": "HDQA with structure-preserving pruning + DCM"}
    body = ["System & \\makecell{Relevant\\\\recommendations (\\%)} & \\makecell{Stale-preference\\\\violations (\\%)} & "
            "\\makecell{History\\\\recovered (\\%)} & \\makecell{Input\\\\tokens} \\\\", "\\midrule"]
    rows = d["memory_real"]["joint"]
    ref = [("reference" in r["system"]) for r in rows]
    win = {k: best([None if rf else r[k] for r, rf in zip(rows, ref)], hi)
           for k, hi in (("rec_relevance", True), ("stale_violation_conv_pct", False), ("history_recovery", True))}
    for i, r in enumerate(rows):
        tok = f"{float(r['avg_tokens_in']):,.0f}".replace(",", "{,}")
        body.append(f"{names[r['system']]} & {bf(f1(r['rec_relevance']), i in win['rec_relevance'])} & "
                    f"{bf(f1(r['stale_violation_conv_pct']), i in win['stale_violation_conv_pct'])} & "
                    f"{bf(f1(r['history_recovery']), i in win['history_recovery'])} & {tok} \\\\")
    j = d["memory_paired"]["joint_history"]
    cap = ("Joint task: 120 conversations over an OpenAlex graph of 1{,}172 papers in 12 research areas, in which the user's "
           "interests change. Relevant recommendations: share of the five recommendations in the user's current area and "
           "preferred years. Stale-preference violations: share of conversations with a recommendation from an abandoned "
           "interest. History recovered: share of conversations in which the previous interest is recalled, with no history "
           f"flag; DCM versus flat memory {j['dcm_only']} : {j['flat_only']}, $p = {j['p_exact_mcnemar']}$ (exact McNemar). "
           "Input tokens: mean per conversation.")
    return table("tab:joint-task", cap, "@{}>{\\raggedright\\arraybackslash}p{0.34\\textwidth}cccc@{}", body,
                 "Bold: best value in each quality column; the full-transcript row is a reference and is not ranked.")


# ----------------------------------------------------------------------------------- subgraph-size strata, levels (App. D)
def t_strata(d) -> str:
    g = {(r["set"], r["stratum"], r["arm"]): r for r in d["strata"]}
    lab = {"small": "Small ($<$2k triples)", "medium": "Medium (2k--5k)", "large": "Large ($\\geq$5k)"}
    body = ["& & & \\multicolumn{3}{c}{Accuracy (\\%)} & \\multicolumn{2}{c}{Answered (\\%)} \\\\",
            "\\cmidrule(lr){4-6}\\cmidrule(lr){7-8}",
            "Dataset & Subgraph & $n$ & HDQA-strict & Dense retrieval & HDQA-compl. & HDQA-strict & Dense retrieval \\\\", "\\midrule"]
    for ds in ("webqsp", "cwq"):
        for i, st in enumerate(("small", "medium", "large")):
            dn, cp = g[(ds, st, "dense")], g[(ds, st, "complementary")]
            b = best([dn["acc_strict"], dn["acc_arm"], cp["acc_arm"]])
            body.append(f"{SETN[ds] if i == 0 else ''} & {lab[st]} & {dn['n']} & {bf(f1(dn['acc_strict']), 0 in b)} & "
                        f"{bf(f1(dn['acc_arm']), 1 in b)} & {bf(f1(cp['acc_arm']), 2 in b)} & {f1(dn['coverage_strict'])} & "
                        f"{f1(dn['coverage_dense'])} \\\\")
        if ds == "webqsp":
            body.append("\\midrule")
    cap = ("Accuracy and share of questions answered (not abstained) by supplied subgraph size, the strata of "
           "Fig.~\\ref{fig:strata-subgraph} (gpt-5.4-nano, $n = 1{,}000$ per dataset).")
    return table("tab:strata-levels", cap, "@{}llrccccc@{}", body, "Bold: best accuracy in each row.")


TABLES = [("tab_kgqagen_stress", t_stress), ("tab_lost_stages", t_lost), ("tab_knowledge_stages", t_flows),
          ("tab_provenance_audit", t_provenance), ("tab_memory_real", t_memory_real), ("tab_joint_task", t_joint),
          ("tab_strata_levels", t_strata)]


def main():
    d = D.load_all()
    OUT.mkdir(exist_ok=True)
    for name, fn in TABLES:
        (OUT / f"{name}.tex").write_text(fn(d))
    print(f"{len(TABLES)} tables written to {OUT.relative_to(REPO)}")


if __name__ == "__main__":
    main()
