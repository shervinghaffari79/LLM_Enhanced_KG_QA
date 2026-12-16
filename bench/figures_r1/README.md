# Revision figures

Reproducible charts for the revised manuscript. Nothing here calls a model: every value is read from stored results.

* `data.py` reads `results/`, `results/v2/` and `results/v3/`. It checks every plotted value against the number documented
  in the manuscript or in `docs/revision/` (194 checks) and stops on any mismatch. Three documented numbers are known to
  differ from the stored data. They are logged as `DIFFERS` with the reason, and the stored value is plotted:
  * the two KGQAGen output-containment cells in Table A.16;
  * the superseded preference-split κ.

  It writes the plotted data to `results/figures_r1/*.csv` and the check log to `results/figures_r1/verification.csv`.
* `plot.py` draws the 16 charts into `figures_revision/` as PNG (300 dpi), PDF and SVG.
  * All charts use the text width (7.0 in), one font scale and a fixed canvas, so margins match.
  * PDF and SVG carry no timestamps, so rerunning leaves unchanged charts byte-identical.
* `insert_figures.py` inserts the charts into the manuscript with captions and temporary
  `[REVISION NOTE — REMOVE BEFORE SUBMISSION]` boxes. `\rvfigsfalse` hides the figures and `\rvannotfalse` the notes.

```
python3 -I bench/figures_r1/data.py
python3 -I bench/figures_r1/plot.py
```

Status values in the table:
* **in manuscript**: inserted in the Overleaf manuscript.
* **reworked**: the manuscript holds the earlier version of this chart, which is in commit 8a24fa5.
* **candidate**: not inserted yet.

The gpt-5.4-nano runs are `benchmark_modal_{webqsp,cwq,kgqagen,kgqagen_pool}_*.json`, rescored by `bench.analysis.load_runs`
exactly as for the manuscript tables.

| Chart | Section | Status | Main source |
|---|---|---|---|
| fig_external_comparators | §6.1 | in manuscript | v3_external_comparators.json, v3_comparators_summary.json |
| fig_ablation_forest | §6.2 | candidate (would replace Fig. 4) | gpt-5.4-nano runs (reproduces Table 7) |
| fig_decomposition_controls | §6.2 | in manuscript | qwen_exp7_decomp_matched.json, qwen_exp6b_metaqa_predhops.json, qwen_exp1_5_cross_backbone_cot.json |
| fig_kgqagen_stress | §6.2 | reworked (broken axis) | qwen_exp4_kgqagen_stress_predicted_anchors.json |
| fig_failure_stages | §6.3 | in manuscript | qwen_exp1_5_cross_backbone_cot.json (per question) |
| fig_suppression_flows | §6.3 | candidate (would replace Figs. 7 and 8) | qwen_exp1_5_cross_backbone_cot.json (per question) |
| fig_policy_backbones | §6.3 | reworked (slopegraph; one cascade definition) | gpt-5.4-nano runs, gpt6_luna_replication.json, qwen_exp1_5…, v3_exp9_policy.json |
| fig_provenance_audit | §6.5 | candidate (would replace Fig. 11) | provenance_audit_90.json, gpt6_luna_replication.json, qwen_exp1_5…, qwen_exp6b…, gpt-5.4-nano runs |
| fig_counterfactual_grounding | §6.5 | in manuscript | v3_counterfactual.json |
| fig_efficiency | §6.6 | in manuscript | v3_efficiency_profile.json |
| fig_memory_real_joint | §7.2 | reworked (panel B by category) | qwen_dcm_locomo/longmemeval.json, v3_rawrag_lite.json, v3_dcm_overlay_real.json, dcm_independent_judge_v2.json, v3_joint_eval.json |
| fig_memory_write_path | §7.4 | reworked (panels A and D) | qwen_dcm_blind_*.json, qwen_dcm_luna_conflict.json, learned_conflict_router.json, v3_dcm_ablation.json, qwen_dcm_factconsolidation_v3.json |
| fig_metric_conventions | §8.4 | candidate | gpt-5.4-nano runs, lasm_verdicts.json |
| fig_retrieval_bounds | App. C | reworked (panels C and D; replaces Table C.19) | sweep_retrieval_*.json (n = 1,000), modal_sweep_*.json (n = 150), qwen_exp2_retrieval_bounds.json |
| fig_subgraph_strata | App. D | candidate (would replace Fig. D.18) | gpt-5.4-nano runs |
| fig_entity_linking | App. D | in manuscript | qwen_exp3_entity_linking.json |
