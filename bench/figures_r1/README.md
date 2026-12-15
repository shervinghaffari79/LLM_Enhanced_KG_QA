# Revision figures

Reproducible figures for the revised manuscript. Nothing here calls a model: every value is read from stored results.

* `data.py` — reads `results/`, `results/v2/`, `results/v3/`; checks every plotted value against the number documented in
  `docs/revision/` (78 checks; the script stops on any mismatch); writes the plotted data to `results/figures_r1/*.csv`
  and the check log to `results/figures_r1/verification.csv`.
* `plot.py` — draws the 11 figures into `figures_revision/` as PNG (300 dpi), PDF and SVG. All figures use the text
  width (7.0 in), one font scale and a fixed canvas, so margins match.
* `insert_figures.py` — inserts the figures into the manuscript with captions and temporary
  `[REVISION NOTE — REMOVE BEFORE SUBMISSION]` boxes; `\rvfigsfalse` hides the figures and `\rvannotfalse` the notes.

```
python3 -I bench/figures_r1/data.py
python3 -I bench/figures_r1/plot.py
```

| Figure | Section | Type | Main source |
|---|---|---|---|
| fig_external_comparators | §6.1 | new | v3_external_comparators.json, v3_comparators_summary.json |
| fig_decomposition_controls | §6.2 | new | qwen_exp7_decomp_matched.json, qwen_exp6b_metaqa_predhops.json, qwen_exp1_5_cross_backbone_cot.json |
| fig_kgqagen_stress | §6.2 | new | qwen_exp4_kgqagen_stress_predicted_anchors.json |
| fig_failure_stages | §6.3 | new | qwen_exp1_5_cross_backbone_cot.json (per question) |
| fig_policy_backbones | §6.3 | new | manuscript Tables 6 and E, gpt6_luna_replication.json, qwen_exp1_5…, v3_exp9_policy.json |
| fig_counterfactual_grounding | §6.5 | new | v3_counterfactual.json |
| fig_efficiency | §6.6 | new | v3_efficiency_profile.json |
| fig_memory_real_joint | §7.2 | new | qwen_dcm_locomo/longmemeval.json, v3_rawrag_lite.json, v3_dcm_overlay_real.json, dcm_independent_judge_v2.json, v3_joint_eval.json |
| fig_memory_write_path | §7.4 | new | qwen_dcm_blind_*.json, qwen_dcm_luna_conflict.json, learned_conflict_router.json, v3_dcm_ablation.json, qwen_dcm_factconsolidation_v3.json |
| fig_retrieval_bounds | App. C | replaces Table C.19 | sweep_retrieval_*.json (n = 1,000), modal_sweep_*.json (n = 150), qwen_exp2_retrieval_bounds.json |
| fig_entity_linking | App. D | new | qwen_exp3_entity_linking.json |
