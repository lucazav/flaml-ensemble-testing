# Independent validation on a new OpenML panel

Freeze the panel, budgets and comparisons before collecting any outer scores. This is the follow-up to the [20-task matched-time study](../results/multiseed/REPORT.md). The question is whether the advantage of Caruana voting transfers to unseen tasks and survives a change in training time. All artifacts for this experiment live under `results/validation`.

## Panel and resources

Select three tasks for each of binary classification, multiclass classification and single-output regression, spanning three sizes. The [panel](validation_panel.json) contains the OpenML suite ID, task ID, dataset version, target, ignored columns, checksums and timings. No task ID, dataset ID, dataset name or data file digest may overlap the original 20. The datasets represent distinct underlying problems. Use all ten official folds of repeat 0 and sample 0, with full training partitions and no smaller row samples.

| Problem | Smaller | Intermediate | Larger |
|---|---|---|---|
| Binary, maximize ROC AUC | phoneme | PhishingWebsites | bank-marketing |
| Multiclass, minimize log loss | eucalyptus | GesturePhaseSegmentationProcessed | jungle_chess_2pcs_raw_endgame_complete |
| Regression, minimize RMSE | Moneyball | elevators | diamonds |

The original studies used at most 7,063 rows per dataset. Here the three larger tasks have over 40,000 rows each. Size strata are descriptive. This small panel is a deliberate sample of the two AMLB suites, not a random sample of all OpenML problems.

Use the same HPO seeds 42, 137 and 2026 on every fold and for all three time budgets. This yields 270 paired cases per budget, 810 in total. Each case requires three new fits, one for FLAML without an ensemble, one for native FLAML stacking and one for Caruana weighted voting. Do not warm-start longer runs from shorter ones. As a secondary check, also score the validation choice and the single winner from the voting search.

## Budget ladder

On the training partition of fold 0, an independent timing pilot used 18 trials and HPO seed 701 without scoring the external test data. Let the base time in seconds be 70% of the slowest pilot fit, rounded up to 0.1 s, with a floor of 0.4 s. Use 1, 2 and 4 times this allowance. The primary comparison uses the middle level. The short and long levels test sensitivity to resources. All three are reported even if rankings reverse.

Reuse the [matched-time controller](TIME_PROTOCOL.md), charging the full elapsed fit time from preprocessing through final model construction. Each independent dataset, method and level has its own account of 30 fits. Keep the 4–128 tree range, three learner families, round-robin schedule, 20% internal holdout and fixed FLAML 3.1.0 code. Widen the limits to 9–300 completed trials to accommodate the shorter and longer budgets. Selection still uses 15 positions with replacement and up to 50 eligible candidates. Rescale the 18-trial pilot's per-trial costs for the original controller's 30-trial initialization. Use four processes and one model thread each. Keep inference time separate. Preserve every overshoot and all completed scores.

## Checks and reporting

- Match dataset fingerprints, official fold sizes, HPO seeds and task order across budgets and procedures. Verify trial bounds, stack fitting, voting weights, validation-only choices and time accounts. Preserve the earlier study and its cached results separately.
- Average scores over seeds within a fold and then over ten folds per task. Compare task means in the metric's natural direction, with absolute tolerance 1e-10. Rank only the three independent procedures, splitting ties. Report comparisons by seed and problem type and the median of paired differences. Never average incompatible raw metrics.
- For each level report realized fit totals, spread, trial counts and cost of inference. The spread is the largest total divided by the smallest minus one. Retain all tasks. Show sensitivity on the subset meeting 5% three-way spread within task and check the 2% overall spread target per level. These are aggregate timing targets rather than individual response deadlines.
- Compare each method with itself as the budget increases. Count first places and report results on the three largest tasks. Interpret all comparisons descriptively. Seeds, folds and budget levels reuse observations and do not provide independent replicates. The new panel remains separate from the original 20 in all headline figures.

## Supplemental data check

The input audit found that on PhishingWebsites, 7,564 of 11,055 held-out rows have a matching full predictor vector on the training side of their official partition. As a secondary check, also report task counts after excluding PhishingWebsites, the only task with over half of its rows affected. The baseline comparisons still use every original official partition, including this task. Matching feature values do not imply matching row identities or target values.
