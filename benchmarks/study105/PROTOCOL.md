# Weight stability study on 105 previously studied tasks

## Purpose and controls

Measure the incremental value of allowing a return to one model, learning continuous weights, using a ranking objective for binary classification, shrinking weights toward a known vote, repeating validation and requiring consistent improvements. The study also tests a simple equal average of the two ensemble predictions. This is a development study on previously examined data. The earlier analysis of missed combinations motivated the hypotheses. There is no independent confirmation claim.

Use all 69 tasks from the previous ablation and the later 36 classification tasks. Keep the two original manifests for the first group and the frozen classification manifest for the second. Require distinct task keys, unchanged input and partition identifiers and all six cases per task. Each case uses outer fold 0 or 5 and seed 42, 137 or 2026. Preserve the existing tasks, metrics and preprocessing. Use the pinned FLAML 3.1.0 installation. Use four workers with one numerical thread each.

The training setup is the earlier three cost-aware starts, one per Random Forest, Extra Trees and LightGBM, followed by round-robin CFO with 4 to 128 trees and an internal 20% holdout. Each starting configuration counts as a trial. Search receives only its ordinary validation feedback. A trial is one proposed configuration, regardless of how many additional times a method fits that configuration. Report the extra work separately. With the same cap, match the stack's search trace to the voting library. Selection has access only to training predictions on rows withheld from the corresponding fits. Keep test outcomes out of training, time matching and model choice.

## Thirteen procedures and intended comparisons

| Code | Procedure | Direct comparison |
| --- | --- | --- |
| single | Refit the best individual validation trial | Baseline |
| stack | Standard FLAML stacking with one worker, normal passthrough and retries | Baseline |
| original | The unaccelerated Caruana selector with replacement, up to 15 picks and 50 candidates | Baseline |
| fast | Accelerated implementation of the same selection rule | Compare with original and require fixed-trial parity |
| guard | Use the best single if it strictly improves on fast in validation | Compare with fast |
| continuous | Allow joint nonnegative weights summing to one, retaining fast if the actual validation metric fails to improve | Compare with fast |
| metric | Use a pairwise ranking objective for binary AUC in place of squared probability error | Compare with continuous. Other metrics keep the same objective |
| regularized | Penalize movement away from fast | Compare with metric |
| repeated | Greedy selection over three internal validation partitions | Compare with fast |
| repeat_reg | Apply regularized selection to the same three partitions | Compare with repeated and regularized |
| stable | Accept the continuous change only if it improves on at least two splits and beats the repeated vote by more than one standard error of paired split gains | Compare with repeat_reg |
| full | Apply the single-model check after stable, using mean loss across the three splits | Compare with stable and all baselines |
| blend | Average the usual stack and fast vote equally from one search | Compare with fast and stack |

Optimize the joint weights by SLSQP on up to the 15 best trials plus the greedy members. Use negative log likelihood for multiclass probability estimation and scaled squared error for regression. Binary ranking uses logistic differences scaled by ten on up to 2,048 positive-negative pairs per validation block. The L2 penalty is 0.02 times squared distance to the greedy weights. Remove negligible coefficients below 1e-9 and normalize. Fall back to the greedy result on failure. Freeze exact numerical details in the selection source before selection. Repeated validation refits the same effective trial settings on two additional deterministic 80/20 splits inside the outer training portion. Splits can overlap and the original search has seen the first holdout. The stability threshold is a heuristic, not a significance test.

## Resource comparison

1. Fixed trials use exactly 15 completed trials per case. Count configurations once for the shared blend. Measure the extra work of every additional split, additional full fit and weight optimization.
2. Matched time uses the sum of the six measured native 15-trial stack fit times per dataset. Use measured stage replay on common trial histories. Record prefix search times including preprocessing, real additional validation fits, elapsed selection time and measured costs of refitting each distinct selected configuration once. Count native stacking work including its own out-of-fold predictions. For the blend charge one search, the stack construction, the vote selection and its distinct final refits, with no assumed member reuse. Exclude downloading, writing evidence, test prediction and test scoring. This is an offline comparison of training costs, distinct from enforcing a deadline on one fit.
3. Collect a long enough search prefix per case to bracket the target. Require at least 15 trials and normally stop after 1.40 times that case's native duration, with a ceiling of 144. Permit at least three configurations in a timed prefix. Measure the additional splits to at least 15 trials and until their cost alone reaches the stack allowance or the library ends. Use complete measured prefixes, no sleeping or estimated fractional costs. Match the budget by elapsed time alone before inspecting outer scores. Aim for a gap below 0.8% to the reference total, favoring balanced individual cases within tolerance. Record actual gaps. Where necessary gather additional timing measurements, without using predictive outcomes. If any method cannot bracket the target at the minimum or maximum prefix, retain and disclose the measurement.
4. Require the larger divided by the smaller summed time minus one to be at most 5% per dataset and at most 2% pooled for each reported matched comparison. Publish the entire grid and report pairwise eligibility separately. Timing probes and fitting unused library members are experimental overhead. Do not charge a procedure for another procedure's training. Never use partial test scores for time allocation.

## Analysis

Average six outer test scores per task and method. A win requires an AUC improvement above 0.001 on binary tasks, or a reduction over 1% in multiclass log loss or regression RMSE relative to the comparator. A practical loss uses the opposite threshold. Keep the remaining changes as ties. Never pool raw scores across metrics or across different regression targets. Compare all variants with each baseline and their immediate controls, report per-metric and per-panel outcomes, cost, number of members, seed sensitivity and uncertainty.

The six primary hypotheses compare full with single, original and stack under each of the two budgets. Use two-sided paired Wilcoxon tests on differences expressed in practical thresholds, Holm adjustment over six tests, and 95% stratified bootstrap intervals on net wins over all datasets including ties. Resample whole datasets within metric, 10,000 draws with seed 2026. Require complete time-qualified coverage, a positive net win interval and adjusted p below 0.05 for a directional claim of improvement. Other comparisons are descriptive. A negative outcome will be reported. Preserve the frozen input references, code, timing decisions and scores in separate artifacts.
