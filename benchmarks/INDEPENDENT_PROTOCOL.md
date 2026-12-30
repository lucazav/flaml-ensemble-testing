# Independent validation of FLAML configurations

## Freeze and scope

Freeze the estimators, helper, thresholds, three portfolio artifacts and benchmark fit adapters at Git commit `23242168068d22f2052e3e111ab8df7fbf9c8ab0` before selecting the panel. Use the existing pinned FLAML 3.1.0 and single-threaded CPU learners. New files implement only the study. Freeze the resolved input manifest and execution code before scoring any held-out rows. Store checksums of inputs, splits, implementation and timing calibration. Never use scores to change the panel, budgets, models or thresholds. Record any necessary corrections with their scope.

Select 60 distinct publicly accessible tabular problems, 20 per metric. Use established OpenML, UCI, PMLB, KEEL or comparable public benchmark collections with traceable provenance. Exclude all reserved and development sources in `portfolio/sources.json`, variants of those collections, problems used to inform previous results, and duplicates within the new panel. Check names, IDs, origin, content and available hashes. Exclude synthetic variants of existing problems, ambiguous targets, obvious target proxies, tasks requiring grouped or chronological evaluation, and unsupported formats. Restrict conclusions to interpolation under random folds. Select by provenance, coverage, availability, suitability and CPU cost only. Seek varied feature types, dimensions and row counts including the bands below 2k, 2k–20k, 20k–100k and above 100k. Prefer tractable, narrow sources for large tasks. Use full rows for the selected benchmark version. Disclose coverage and gaps. No prior model scores may inform this process.

Use ten folds, official repeat/sample zero where suitable and accessible, otherwise shuffled stratified classification or shuffled regression K-fold with seed 701. Keep row indices disjoint and verify complete test coverage, nonconstant regression, finite targets and sufficient classes for nested validation. Record repeated feature vectors. Fix the same folds for every method and search seed 42, 137 and 2026. A task is the independent unit. The 30 results on a task share observations.

## Arms

Use the existing family order RF, Extra Trees, LightGBM, CFO, 4–128 trees, 20% internal holdout, full-data refits, no augmentation, one sequential search per fit. Use the frozen original Caruana selection with up to 50 candidates and 15 positions subject to the adapter's trial limit. Permit repeated picks and multiple configurations from one family.

| Arm | Procedure |
|---|---|
| A | Independent native FLAML single |
| B | Independent native FLAML stacking with one worker |
| C | Standard initialization and original Caruana weighted vote |
| D | Original v1 first three points and original vote |
| E | Cost-v1 first three and original vote |
| F | Cost-six first six and original vote |
| G | Frozen PortfolioAutoML hybrid with original v1, capped greedy and gate |
| H | Task rule, E for classification, F for regression. Reuse exactly the chosen row and charge one search |
| I | Frozen advisor shortlist and decision rule on the training partition, then a fresh fit of the chosen procedure at the remaining budget |

Also evaluate the inner automatic single/vote decision for C–F from the same fitted searches. Respect the separate independent A baseline. Record chosen strategies and active member counts.

## Resources

Run two crossed experiments. Trial budgets are 15, 30 and 60 completed trials. Time budgets are 1×, 2×, 4× and 8×, with 2× primary. Calibrate on fold 0 training only at seed 701 using 12 trials for A, B and C. Set 1× to 70% of the longest of the three complete fits rounded up to 0.1 s with a 0.2 s floor. Pilot costs are separate. Use the existing timing controller with a six-trial minimum and 300-trial ceiling. Pilot initialization scales per-trial quantities to the controller's 30-trial units. Timing corrections use a separate 30-fit account per arm, dataset and level. Include preprocessing, tuning, ensemble construction, refitting and all overshoots. No padding or interrupted trials. Compare actual paired cumulative times using 5% per task and 2% pooled spread (larger divided by smaller minus one). Report the full record and timing-matched subsets. Treat missed time targets and ceiling saturation explicitly. Fixed trials have no time limit. Do not warm-start from shorter experiments.

**Advisor accounting.** The default three inner folds, three seeds and shortlist require 27 or 36 independent searches before fitting the final predictor. Use eight trials per inner search, giving the six-start candidate room for two further trials. Reuse this deterministic training-only decision per outer fold across search seeds and levels. Charge the wall time of the entire comparison including validation and latency probes. The first use costs 216 or 288 pilot trials plus the final model. It is infeasible at 15, 30 and 60 total trials. Report that fact. For a strict feasible comparison of all nine arms, simulate one decision per 36 retrainings on the same problem. This divides the pilot cost exactly into 6 or 8 trials per fit. Spend the remaining total on the chosen model. Deduct one thirty-sixth of the pilot duration from the time allowance before its final search. Include the share in recorded times. Simulate first-use time as a separate arm by deducting the whole pilot cost and marking exhausted budgets infeasible. Record the six-trial minimum overrun in either scenario. For 1, 5, 10, 25 and 50 uses show the total cost per model holding the final fit constant. These are cost projections under a stable choice, with no claim about distribution drift. Also report the chosen method at the full final-model budget from A–F with selection overhead explicit. Never count that view as matched total effort.

Measure test quality and inference separately. Record warm batch prediction times for 1, 100 and 1,000 rows (repeat input rows for timing only when needed), serialized predictor bytes, peak process RSS during fit, search and post-search costs, trial counts and failure reasons. Use one worker per available CPU up to four. Checkpoint individual cases and preserve failure records. No fitting on outer test data, score-based stopping, retries of slow fits, or discarding unfavorable results.

## Analysis

Maximize binary ROC AUC, minimize multiclass log loss and regression RMSE. Average seeds within folds and folds within tasks. Use practical gains strictly above 0.001 AUC or 1% relative loss reduction and larger sensitivity margins of 0.005 or 5%. Split tied ranks. Give tasks equal weight. Report results by metric and seed, spending, predictive latency, model size and failures. Require complete fold-seed grids for primary paired scores. Show counts and training-prior sensitivity for estimator failures. A method that exhausted the budget before fitting is unavailable.

Primary contrasts at 2× are C vs A, C vs B, E vs C in classification, F vs E in regression, H vs C, G vs D and I vs H. Report 95% intervals for net practical wins by resampling complete tasks within metric 10,000 times at seed 701. Use Friedman ranks on complete blocks, two-sided paired Wilcoxon tests on direction-adjusted changes in practical-margin units with Holm adjustment over the primary family. Report time-qualified comparisons separately. Treat claims of superiority as supported only with complete matched evidence, positive net practical wins, a lower interval bound above zero and adjusted p below 0.05. Other comparisons are descriptive. Inspect the change in H vs C at 8× versus 2× and the cost of G at comparable accuracy. Do not infer independence from multiple seeds, folds or budgets.
