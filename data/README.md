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
* `hal_comparison/rank_test_per_run.csv`: for each distinct first-tier placement of the HAL runs,
  the geometric cost `J` and its terms (`F`, `UB`, `ParLB`, `W`, `mean_len` = W per edge), with the
  run's `key`, `code`, `method`, `seed`, `C_hw`, `num_tiers`, and `avg_coupler_length`.
* `hal_comparison/rank_test_summary.csv`: within-code Spearman correlation of `J` with `C_hw`
  (`rho_J`, 95% bootstrap interval `ci_lo`-`ci_hi`), and the rank in `C_hw` of the placement with the
  lowest `J`.
* `hal_comparison/termwise_by_code.csv`: within-code correlations of `F`, `UB`, and `ParLB` with
  `C_hw` (with bootstrap intervals) and between the terms.
* `hal_comparison/weight_sweep.csv`: pooled, smallest, and largest within-code correlation of
  `F + a*UB + b*ParLB` with `C_hw`.
* `hal_comparison/hal_budget_tiers.csv`: per code, the range of `C_hw` of our placements, the smallest
  `C_hw` of HAL's placements, and the smallest number of routing tiers of each.
* `neutral_atom/neutral_atom_costs.csv`: one row per placement for the neutral-atom model (Sec. IV.E),
  with `key`, `code`, `method`, `seed`, the geometric cost `J` and its terms `F`, `UB`, `ParLB`, `W`,
  and the shuttling costs `A` (T_ind), `B` (N_AOD), and `D` (total travel distance), averaged over five
  edge colorings (`A_sd`, `B_sd` are the standard deviations over colorings).
* `neutral_atom/neutral_atom_rank.csv`: within-code Spearman correlations between the terms of `J`
  and `A`, `B`, with 95% bootstrap intervals for `J~A` and `UB~A`.
* `neutral_atom/neutral_atom_compare.csv`: per-code comparison of our placements with HAL's default,
  HAL's best, random, and toric placements.
