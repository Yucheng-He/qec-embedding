# Data

* `happy/ablation_study_results.csv`: cross-stage ablation on the R2 HaPPY code (Fig. 8).
  Columns: case, label, scale, F, UB, ParLB, W, J.
* `happy/continuous_embedding_variant_results.csv`: within-stage substitution (Fig. 9), same columns.
* `qldpc_ablation/abl_<key>_oct.json`: cross-stage ablation on the nine qLDPC codes (Table I),
  one record per pipeline and scale prefactor `fac` (s = fac * sqrt(|V_T|)).
* `hal_comparison/hal_runs.csv`: one row per HAL run, with HAL's benchmark output
  (`num_tiers`, `avg_coupler_length`, `max_avg_face_switches`, `avg_tsvs_per_edge`,
  their normalized values, and `hardware_complexity`), plus `key`, `method`, and `seed`.
  Rows with `ok != True` are failed runs and are ignored by `summarize.py`.
