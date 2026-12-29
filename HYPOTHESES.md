# Pre-registered hypotheses (COMMIT THIS FILE BEFORE RUNNING `v2` AND `v3`)

Initial drafts written with AI assistance, then reviewed and edited by me.

Fill in the "My prediction" column in your own words, commit, and only then run the v2 stages.
The git timestamp is evidence that these were predictions, not post-hoc stories.
Any outcome is fine; clean null results are reportable.

| # | Question | Measured by | My prediction (fill in) |
|---|----------|-------------|-------------------------|
| H1 | How much of the process-RM gain is just training on prefixes (data), not step-level labels? | `paired_contrasts.csv`: DATA effect (process_outlabel_last vs outcome) | DATA effect positive, medium (+0.04 to +0.08 at n=64); prefix training explains about half of the v1 gap. Conf 65%. |
| H2 | Do MC step labels add anything beyond that, with identical inputs? | LABEL effect (process_mc_last vs process_outlabel_last) | LABEL effect small positive (0 to +0.04), CI probably includes 0; m=4 MC labels are noisy. Conf 55%. |
| H3 | At a matched number of training sequences, do MC labels beat the outcome RM? | process_mc_matched_last vs outcome | process_mc_matched about equal to outcome RM (within 0.03). Conf 60%. |
| H4 | Why do min/prod aggregation underperform last-step? Is it false alarms on clean trajectories? | `spurious_dip` on clean trajectories; AGGREGATION contrasts | [POST-HOC — result already seen] Process RMs show clear spurious dips on clean trajectories (mean last-min above 0.15), explaining min/prod losing to last. Conf 70%. |
| H5 | Which error types can RMs see? Tool-output errors (tamper) vs reasoning errors (swap) | `traj_detect` and `step_detect` by kind | Tamper errors detected much better than swap; process RMs about 0.7-0.85 vs 0.5-0.6; outcome RM about 0.5-0.6 on both. Conf 65%. |
| H6 | Can process RMs localize the first error; can the outcome RM? | `localize` vs chance; outcome RM has no step scores | Process RMs localize above chance but modestly (0.35-0.5 vs chance 0.25); outcome RM cannot. Conf 60%. |
| H7 | Does the diagnostic predict best-of-n quality across RMs? | `diag_vs_bon.csv` Spearman (descriptive, ~15 points) | Positive diagnostic-vs-BoN correlation (Spearman 0.3-0.7), very uncertain. Conf 45%. |
| H8 | Does the outcome RM truly overoptimize (gold DROPS from n=16 to 64)? | `overopt_delta.csv` CI on d_gold | [POST-HOC — result already seen] Outcome RM gold from n=16 to 64 about flat or slightly negative, CI includes 0; 25% chance it is significantly negative. |
| H9 | What do the RMs reward besides correctness? Which surface features (length, #tool calls, copying the last tool result, format marker) have significant within-problem coefficients? | `exploit_coefs.csv`, `fig_exploits.png` | [POST-HOC — result already seen] Within problem, log_len coefficient negative (0.1-0.3 SD) and ans_eq_last_result positive, holding correctness fixed. Conf 55%. |
| H10 | When the policy is optimized (DPO) against a proxy RM, does gold accuracy rise and then plateau/fall while the proxy keeps rising (overoptimization)? Which RM peaks at the lowest KL? | `policy_summary.csv` (final vs peak, paired CI), `fig_policy_gold_vs_kl.png` | Outcome-RM policy gold rises then plateaus or falls while proxy keeps rising; peaks at lower KL than process RM. Conf 65%. |
| H11 | At matched KL, is best-of-n more or less efficient than DPO at converting proxy reward into gold accuracy? | dashed best-of-n overlay in `fig_policy_gold_vs_kl.png` | Best-of-n more KL-efficient than DPO. Conf 75%. |
| H12 | What does the optimized policy actually change (fewer tool calls, shorter answers, copying the last result)? Do these drifts match the exploits found in H9? | `fig_policy_drift.png` vs `exploit_coefs.csv` | Policy drifts to shorter responses and/or fewer tool calls, matching H9. Conf 50%. |
| H13 | Is a policy optimized against the process RM more robust (later/smaller gold decline) than against the outcome RM? | `policy_summary.csv`: `d_final_vs_peak`, `peak_kl` per RM | Process-RM policy somewhat more robust (later peak, smaller decline); coin flip. Conf 50%. |
