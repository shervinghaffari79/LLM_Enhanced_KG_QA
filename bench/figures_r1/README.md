# Revision figures and tables

Reproducible charts and tables for the revised manuscript. Nothing here calls a model: every value is read from stored
results.

## Scripts

* `data.py` reads the result folders and checks every value.
  * Inputs: `results/`, `results/v2/` and `results/v3/`.
  * It compares each plotted or tabulated value with the number documented in the manuscript, a revision note or
    `docs/revision/` (268 checks), and stops on any mismatch.
  * One documented number is known to differ from the stored data: the superseded preference-split κ. It is logged as
    `DIFFERS` with the reason, and the stored value is used. The two KGQAGen output-containment cells of Table A.16,
    which read 95.3 and 95.2 as submitted, are corrected in the manuscript to the stored 95.0 (behind `\rvtswap`).
  * Outputs: the data to `results/figures_r1/*.csv` and the check log to `results/figures_r1/verification.csv`.
* `plot.py` draws the 11 charts in the manuscript into `figures_revision/` as PNG (300 dpi), PDF and SVG.
  * All charts share one width (7.0 in), font scale, label style (sentence case, one minus sign) and canvas, so their
    margins match.
  * PDF and SVG carry no timestamps, so rerunning leaves unchanged charts byte-identical.
* `tables.py` writes 7 tables to `tables_revision/` as complete LaTeX floats in the manuscript's style.
  * Each table bolds the best value for the comparison it makes, following the convention Table 6 states ("best value
    per column").
  * Ties are all bold; nothing is bolded when every value is equal.
  * A one-line key under each table says what is compared.
* `insert_figures.py`, `consolidate.py`, `bold_best.py` and `table_formats.py` edit the manuscript, in that order. Each
  refuses to run twice.
  * `insert_figures.py` inserts the revision charts with captions and temporary
    `[REVISION NOTE — REMOVE BEFORE SUBMISSION]` boxes.
  * `consolidate.py` applies the chosen figure set. It hides the figures that tables replace and points their text
    references to those tables, replaces Fig. D.18, adds the metric chart and the tables with notes, and turns the
    hard-coded table numbers in the notes into references.
  * `bold_best.py` refreshes the new tables and bolds the best values in Tables 9, 15, A.16 and B.17, the submitted
    results tables that had no bold. It uses `\rvbest`, so the bold appears only with `\rvtabstrue`.
  * `table_formats.py` makes Tables 10 and 11 bold the best value per column instead of the HDQA-complementary row. It
    turns raw counts into percentages:
    * Table 9: percentages of the evaluated questions;
    * Table 8: the answer-count column is dropped;
    * Table 15: the store column becomes "% of raw".

    It refreshes the new tables, and keeps every submitted tabular in an `\ifrvtabs` branch.
* `apply_section.py` and `apply_front.py` put a revised section (`docs/revision/sections/*.tex`) or the revised
  abstract, highlights and keywords into the manuscript, keeping the submitted text behind `\ifrvtext`.
* `fig1_edit.py` corrects the worked pipeline figure in place (panel title, entity-type legend, score column, inactive
  minimum-keep note, vendor logos) and writes `figures/hdqa_pipeline_overview_r1.jpg`; the revised text uses it and the
  submitted text keeps the original image.

```
python3 -I bench/figures_r1/data.py
python3 -I bench/figures_r1/plot.py
python3 -I bench/figures_r1/tables.py
python3 -I bench/figures_r1/insert_figures.py <manuscript.tex>   # submitted manuscript + annotation layer
python3 -I bench/figures_r1/consolidate.py <manuscript.tex>
python3 -I bench/figures_r1/bold_best.py <manuscript.tex>
python3 -I bench/figures_r1/table_formats.py <manuscript.tex>
```

## Switches in the manuscript preamble

* `\rvfigstrue`: the revised figure set. `\rvfigsfalse` restores the submitted figures and Table C.19.
* `\rvtabstrue`: the new tables; best values in bold in every results table; Tables 8, 9 and 15 in percentages.
* `\rvannottrue`: highlights and notes. A note is shown only when the change it describes is switched on.

With all three false, the PDF is pixel-identical to the submitted manuscript on every page except the date line. All eight combinations
compile without undefined references.

The gpt-5.4-nano runs are `benchmark_modal_{webqsp,cwq,kgqagen,kgqagen_pool}_*.json`. They are rescored by
`bench.analysis.load_runs` exactly as for the manuscript tables.

## Charts in the manuscript

| Chart | Figure (revised numbering) | Main source |
|---|---|---|
| fig_external_comparators | §6.1 (Fig. 3 of the submitted numbering) | v3_external_comparators.json, v3_comparators_summary.json |
| fig_decomposition_controls | §6.2 | qwen_exp7_decomp_matched.json, qwen_exp6b_metaqa_predhops.json, qwen_exp1_5_cross_backbone_cot.json |
| fig_failure_stages | §6.3 | qwen_exp1_5_cross_backbone_cot.json (per question) |
| fig_policy_backbones | §6.3, dot plot; cascade = strict, else complementary, for every backbone | gpt-5.4-nano runs, gpt6_luna_replication.json, qwen_exp1_5…, v3_exp9_policy.json |
| fig_counterfactual_grounding | §6.5 | v3_counterfactual.json |
| fig_efficiency | §6.6 | v3_efficiency_profile.json |
| fig_memory_write_path | §7.4; panel D as DCM minus reranked flat | qwen_dcm_blind_*.json, qwen_dcm_luna_conflict.json, learned_conflict_router.json, v3_dcm_ablation.json, qwen_dcm_factconsolidation_v3.json |
| fig_metric_conventions | §8.4 | gpt-5.4-nano runs, lasm_verdicts.json |
| fig_retrieval_bounds | App. C (replaces Table C.19) | sweep_retrieval_*.json (n = 1,000), modal_sweep_*.json (n = 150), qwen_exp2_retrieval_bounds.json |
| fig_subgraph_strata | App. D (replaces Fig. D.18) | gpt-5.4-nano runs |
| fig_entity_linking | App. D | qwen_exp3_entity_linking.json |

The charts that were not chosen are in commit dca17bc: forest plot, Sankey flows, provenance audit, KGQAGen stress test
and memory on real conversations. Their data are in the tables below.

## Tables

| Table | Placed after | Replaces | Main source |
|---|---|---|---|
| tab:kgqagen-stress | Table 7 (§6.2) | the KGQAGen stress-test chart | qwen_exp4_kgqagen_stress_predicted_anchors.json |
| tab:lost-stages | Table 9 (§6.3) | | revision_diagnostics.json (gpt-5.4-nano lost cases) |
| tab:knowledge-stages | the failure-stage chart (§6.3) | the Sankey candidate | qwen_exp1_5_cross_backbone_cot.json |
| tab:provenance-audit | Table 11 (§6.5) | the provenance-audit candidate; with Table 11, Fig. 11 | provenance_audit_90.json, format logs of all backbones |
| tab:memory-real | §7 | Fig. 15 A–B | qwen_dcm_locomo/longmemeval.json, v3_rawrag_lite.json, v3_dcm_overlay_real.json, dcm_independent_judge_v2.json |
| tab:joint-task | §7 | Fig. 15 C | v3_joint_eval.json |
| tab:strata-levels | the strata chart (App. D) | | gpt-5.4-nano runs |

Figures hidden in the revised set, and the tables that hold their numbers:
* Fig. 2 → Table 6.
* Fig. 4 → Table 7, whose 32 values all reproduce.
* Fig. 10 → Table 10.
* Fig. 11 → Table 11 and the audit table.
* Fig. 13 → Table 12.
* Fig. E.20 → Table E.20.

## Response letter

`docs/revision/response_letter/response_letter.tex` (also in Overleaf) inputs
`response_refs.tex`, which `letter_refs.py` writes from the `.aux` of the clean
manuscript build so every section, table, figure and page pointer matches the
revised PDF:

    python3 -I bench/figures_r1/letter_refs.py <build>/Anonymized-Manuscript-2026-09-16.aux docs/revision/response_letter/response_refs.tex

Re-run it after any manuscript change. `\draftnotestrue` marks the condensed
reviewer comments and pending replies; set it to false before submission.
