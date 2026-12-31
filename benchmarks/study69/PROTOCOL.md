# Comparing FLAML votes and stacking with matched resources

## Scope and design

Start at commit `a85d73d`. Freeze this design before starting the main experiment. All 69 datasets have already been studied. This is a paired development ablation. The 60 original and nine larger tasks use their frozen manifests and original outer folds 0 and 5. Each fold uses seeds 42, 137 and 2026. All 414 cases pair the same training and test rows. A seed is a repeat within a dataset. It is not a new independent dataset. Classes are encoded from outer training labels. Do not select settings, trial counts or methods using test predictions, scores or validation scores from a completed benchmark run.

Use the same settings as the previous pilot. One local sequential FLAML 3.1.0 fit uses one numerical thread. Run four workers on four CPU cores. All methods use a 20% internal holdout, full training partitions, round-robin CFO, the same three prepared Random Forest, Extra Trees and LightGBM starts and 4–128 trees. Count the starts against the budget. The maximum length of the greedy voting sequence is the smaller of 15 and the number of trials. Retain up to 50 candidates. A single trial is one evaluated configuration. One call to fit includes preprocessing, search, any profiling, selection, the full training of the single incumbent, additional member refits or the entire native stack training as applicable. Time it directly. Exclude input loading, test prediction, diagnostic checks and writing the evidence. Run no artificial delays and make no synthetic time charges.

## Interventions

| ID | Change |
| --- | --- |
| stack | Native FLAML stacking with one worker and default handling of original features. |
| scaled | Classification only. Change the final estimator to a pipeline of StandardScaler and logistic regression with a 2,000-iteration limit. Keep all other stack settings. Record convergence warnings and actual passthrough. |
| reference | Original Caruana vote, with the original selector and individual CFO objective. |
| fast | Accelerated Caruana. Also verify on classification that early labels agree exactly with full probabilities. |
| ensemble | Accelerated vote, last 40% of search slots requested for guided CFO, refreshed every six trials. Respect the implementation's minimum warm-up. |
| diversity | Same guidance with the bounded error-correlation bonus. |
| corrective | Accelerated vote with weight correction during forward selection. Log loss and RMSE only. |
| bootstrap | Accelerated vote with 20 paired within-fold bootstrap selections. |
| cost | Accelerated vote and cost policy with an absolute tolerance of 0.001 AUC, 0.01 log loss or 1% of the training target standard deviation for RMSE. |
| conditional | Accelerated vote with continuously varying weights subject to the internal cross-fitting check. |
| combined | Guidance, correction if supported, 20 bootstrap draws and the static cost policy, using the pilot settings. |

Use the same options as the earlier pilot, with the scaled stack added as a planned control. Regression keeps its native stack. Logistic regression is a classifier. Never duplicate a regression control under a second name. The scaled control changes two settings at once. Its effect cannot be assigned uniquely to scaling. The reference/fast comparison isolates acceleration at fixed trials. Compare the other single interventions with fast, and diversity with ensemble. Treat combined as an interaction check.

## Two resource comparisons

1. **Fixed trials.** Use exactly 15 completed trials per eligible method and case. A different sequence of trial proposals is expected with guided CFO. Check starts and the native stack dispatches, including equality of the two fixed-trial stack searches. Check reference and accelerated vote predictions for equality.
2. **Matched total training time.** Use the six measured 15-trial native stack durations per dataset as a common allowance. Use fresh completed runs with different trial counts and reuse eligible 15-trial measurements. For each dataset and method, choose one measured fit per fold and seed. The scheduling code can see only the number of completed trials and elapsed durations. Use at least 3 and at most 96 trials. Probe near the implied number of affordable configurations, adjust for residual overspend or underspend, and minimize deviation of the six-run total while favoring comparable case costs. Preserve the alternatives and allocation for audit. Extra fits to calibrate the budget are experimental overhead. Exclude these from the cost of the selected procedure. This measures a retrospectively matched budget across six fits. It cannot guarantee that a single live request will stop at that time.

Target deviations below 1% when feasible. Publish unfiltered comparisons and separately restrict matched pairs to datasets where the larger six-run cost divided by the smaller minus one is at most 5%. A matched aggregate also requires the same pooled-time discrepancy to be at most 2%. Disclose misses, case-level variation, completed trial counts and any short runs where guidance could not start. Do not extrapolate scores, discard inconvenient outcomes or charge idle time. If duration probes need extending, use only time and trial information to decide which measurements to add. Document the final algorithm and any changes.

## Analysis

For each method average test scores over the six cases on each dataset before comparing. Give each dataset equal weight. Higher ROC AUC is better, with practical changes greater than 0.001. Lower log loss and RMSE are better, with practical changes greater than 1% relative to the comparator. Report wins, ties and losses including regressions, classification, individual metrics, and per-seed sensitivity. Never pool raw scores across metrics. Log missing fits explicitly and resolve infrastructure failures before aggregation. Keep all datasets with valid pairs. Retain each run's raw score, cost, timing diagnostics, warnings, hashes and seed.

The most promising predictive intervention from the pilot was bootstrap voting. Compare it with both stacking controls, original voting and accelerated voting. Report all eligible interventions across their common support. Use dataset bootstrap intervals stratified by metric for the net win fraction. Use two-sided paired Wilcoxon tests on differences in practical-margin units, adjusting with Holm across the family of matched-time votes versus the two stacking controls on each contrast's full common task scope. Report coverage and matching before interpreting any adjusted test. All inference is exploratory. The earlier pilot informed these choices and reused six of these datasets. This study cannot establish independent superiority or justify changing defaults without further testing.
