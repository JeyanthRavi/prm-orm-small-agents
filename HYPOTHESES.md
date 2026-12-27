# Pre-registered hypotheses (COMMIT THIS FILE BEFORE RUNNING `v2` AND `v3`)

Fill in the "My prediction" column in your own words, commit, and only then run the v2 stages.
The git timestamp is evidence that these were predictions, not post-hoc stories.
Any outcome is fine; clean null results are reportable.

| # | Question | Measured by | My prediction (fill in) |
|---|----------|-------------|-------------------------|
| H1 | How much of the process-RM gain is just training on prefixes (data), not step-level labels? | `paired_contrasts.csv`: DATA effect (process_outlabel_last vs outcome) | |
| H2 | Do MC step labels add anything beyond that, with identical inputs? | LABEL effect (process_mc_last vs process_outlabel_last) | |
| H3 | At a matched number of training sequences, do MC labels beat the outcome RM? | process_mc_matched_last vs outcome | |
| H4 | Why do min/prod aggregation underperform last-step? Is it false alarms on clean trajectories? | `spurious_dip` on clean trajectories; AGGREGATION contrasts | |
| H5 | Which error types can RMs see? Tool-output errors (tamper) vs reasoning errors (swap) | `traj_detect` and `step_detect` by kind | |
| H6 | Can process RMs localize the first error; can the outcome RM? | `localize` vs chance; outcome RM has no step scores | |
| H7 | Does the diagnostic predict best-of-n quality across RMs? | `diag_vs_bon.csv` Spearman (descriptive, ~15 points) | |
| H8 | Does the outcome RM truly overoptimize (gold DROPS from n=16 to 64)? | `overopt_delta.csv` CI on d_gold | |
| H9 | What do the RMs reward besides correctness? Which surface features (length, #tool calls, copying the last tool result, format marker) have significant within-problem coefficients? | `exploit_coefs.csv`, `fig_exploits.png` | |
| H10 | When the policy is optimized (DPO) against a proxy RM, does gold accuracy rise and then plateau/fall while the proxy keeps rising (overoptimization)? Which RM peaks at the lowest KL? | `policy_summary.csv` (final vs peak, paired CI), `fig_policy_gold_vs_kl.png` | |
| H11 | At matched KL, is best-of-n more or less efficient than DPO at converting proxy reward into gold accuracy? | dashed best-of-n overlay in `fig_policy_gold_vs_kl.png` | |
| H12 | What does the optimized policy actually change (fewer tool calls, shorter answers, copying the last result)? Do these drifts match the exploits found in H9? | `fig_policy_drift.png` vs `exploit_coefs.csv` | |
| H13 | Is a policy optimized against the process RM more robust (later/smaller gold decline) than against the outcome RM? | `policy_summary.csv`: `d_final_vs_peak`, `peak_kl` per RM | |
