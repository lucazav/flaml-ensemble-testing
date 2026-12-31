# Independent evaluation of adaptive validation on 50 fresh datasets

## Decision to make

The adaptive procedure looked promising on the 105 development datasets. It sometimes saved repeated fits, yet ordinary accelerated Caruana could afford more search trials in the same time. We want to know whether the extra work improves predictions on other datasets, especially when compared with both forms of stacking. The previous 105 outcomes never enter the estimates or the statistical tests below. Freeze this protocol before fitting. Freeze the panel, software, selection and timing code before collecting the new clocks. Seal the chosen trial counts, weights and prediction identities before calculating outer scores.

## Sampling and separation

Select 50 public tabular prediction problems across independent source tables. Seek multiple domains, with extra attention to multiclass problems, plus binary classification and regression. This is a feasibility sample. Record access URLs, targets, exclusions, file hashes, predictor names, processed input hashes and split hashes. Prefer at least 200 observations and small to moderate datasets that permit many repeat fits. Allow smaller examples with adequate support. Keep at least 12 observations in every class and require every class in each outer test fold. Reject tasks where over 10% of test rows across the ten folds have identical predictors in their respective training data. Remove identifiers, known target proxies and information from after the event. Review source families and aliases. Screen against all 149 prior development and evaluation inputs using marginal predictor distributions, independent of row and column order, plus identity and raw content checks where available. Disclose remaining risks. Do not select datasets on observed accuracy or runtime. Document any necessary corrections before viewing results.

Use the published ten folds where supplied, otherwise generate ten shuffled folds with random state 701, stratified for classification. Use outer test folds 0 and 5, each with search seeds 42, 137 and 2026. A seed reuses the outer partition. Treat the six scores as repeated observations of one dataset. The outer labels are available for split creation and integrity checks. Only the outer training rows supply targets to fitting and selection. Outer predictions may be recorded for offline replay. Their scores stay unavailable to the scheduler.

## Common search and seven methods

Keep FLAML 3.1.0, single numerical threads and the same three initial configurations from the cost-three portfolio, followed by CFO with round-robin Random Forest, Extra Trees and LightGBM. Use an internal 20% holdout, 4 to 128 trees, no subsampling of rows by the search, and full training refits. Check identical dispatch and effective parameters over every common search prefix. No external model, threshold or portfolio tuning is allowed.

| Code | Procedure |
| --- | --- |
| single | Refit the configuration with the best first validation score. |
| original | Caruana selection with replacement, using the reference implementation and keeping its best prefix. |
| fast | The accelerated implementation of the same selection rule. Check greedy trajectories and weights for equality at 15 trials. |
| adaptive | The [frozen adaptive procedure](../adaptive/PROTOCOL.md). Reserve three candidates, expand by marginal error coverage adjusted for measured cost up to 90% of the available extra opportunity or ten candidates. Repeat validation only for this list. |
| repeated | Evaluate every trial on two additional 20% holdouts. As for adaptive, select an accelerated vote using equal weight for each of the three validation blocks. |
| stack | Fit the native FLAML stack, with its normal final estimator and one job. This supplies the time reference. |
| scaled | For classification only, use the same stacking procedure with a StandardScaler followed by LogisticRegression(max_iter=2000) as final estimator. This changes both scaling and the iteration limit. Keep convergence warnings and verify the fitted estimator. |

The greedy procedures consider at most 50 candidates and draw at most 15 times, capped at the original number of completed search trials. Repeated validation reuses the same two extra partitions and identical measured fits for overlapping trial positions. Neither extra partition feeds the shortlist or CFO. Preserve the frozen algorithm from commit 65e1b76 and the prior controls. The benchmark does not change the distributed package.

## Budgets

1. **Equal trials.** Use 15 completed trials per case for every eligible method. Count search configurations separately from additional validation and refit work. Measure the full training cost.
2. **Equal aggregate training time.** Use the sum of the six native stack fits at 15 trials as the target per dataset. Apply the [existing scheduler](../study105/schedule.py) to measured integral prefixes starting at three trials. Record a common library up to 144 trials, stopping after at least 15 and 1.4 times the corresponding native fit time. Guide additional probes by measured search clocks, plus the 15-trial repeat cost scaled linearly for unrestricted validation or the existing capped projection for adaptive validation. Rerun the complete scaled stack for any additional prefix it needs. Keep the 15-trial native stack fixed. Time is the only scheduling input. Require at most 5% spread within each dataset pair and at most 2% for pooled comparisons, using larger divided by smaller minus one. Publish all pairs and timing failures. A failed timing criterion blocks a positive claim.

The offline replay charges each procedure for the actual search, selection including screening, additional validation preparation and training, and distinct full fits it uses. Stacks pay the elapsed time of the full FLAML fit. Exclude unused probes, storage, downloads, external test prediction and scoring. This matches the six-case total. Individual fit times can differ substantially. Report the individual spread too.

## Analysis fixed in advance

Average the six test scores first. Use ROC AUC for binary classification, log loss for multiclass and RMSE for regression. Count a practical win for a gain above 0.001 AUC or a reduction above 1% in loss relative to the comparator. Count a practical loss beyond the reverse threshold and otherwise a tie. Give each dataset equal weight. Keep the same handling of a zero reference loss as in [the earlier analysis](../study69/stats.py).

The ten primary tests compare adaptive with single, fast, repeated, stack and scaled under each budget, using every eligible dataset. The scaled comparison covers classification only. Use two-sided paired Wilcoxon tests on signed effects expressed in units of the practical thresholds. Apply Holm correction jointly over all ten. Estimate a 95% interval for (wins minus losses) divided by dataset count with 10,000 dataset bootstrap draws stratified by metric and seed 2026. Claim an improvement only with complete qualifying coverage, a positive lower bound and adjusted p below 0.05. These intervals are pointwise. All other contrasts, per-metric and per-seed findings, convergence diagnostics and resource comparisons are descriptive. A lack of significance cannot establish equivalence.

### Clarification before fitting

A two-sided test can detect a shift in either direction. Report the positive minus negative Wilcoxon rank sum, excluding zero differences. Require it to be positive as well before interpreting a significant difference as support for adaptive validation. This conservative direction check supplements the three criteria above. It leaves the ten tests, their p-values, intervals and practical outcomes unchanged. Preserve categorical values as strings until the outer split so that a category unique to test rows cannot enter the training vocabulary.
