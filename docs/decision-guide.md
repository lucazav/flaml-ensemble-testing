# Choosing a FLAML search and predictor

**Keep an independently trained single model as the baseline.** When inference can afford several predictors, start with the original Caruana vote and FLAML's own initialization (`cfo`). [Independent validation on 60 new datasets](../results/independent/REPORT.md) found 36 practical wins, 17 ties and 7 losses against the single model at matched 2× time. This was the only prespecified contrast that met all superiority criteria. Native stacking remains a useful challenger.

With a short search, try cost-constrained warm starts. The rule using three starts for classification and six for regression beat `cfo` on 33 tasks, tied on 15 and lost on 10 at 1× within the time tolerance. At 8× the result narrowed to 16/31/13 across all 60. Use local validation to choose. The [offline comparison](../results/independent/explore.html) shows timing and accuracy by dataset.

## Which combinations to try

Apply constraints first. A win means a gain **above** 0.001 ROC AUC or a relative reduction **above** 1% in log loss or RMSE. W/T/L counts datasets, with the first method as the candidate. A result labeled “lower” or “higher” compares raw means.

| Situation | First candidate | Also evaluate | Evidence and limits |
|---|---|---|---|
| Little time for training or final refits | `single` | `three` for classification or `six` for regression if there is time for final refits | At 1×, the nine methods met the per-task time tolerance together on 23/60 new tasks. Check minimum fit and refit costs locally. |
| Strict response time or memory limit | `single` | Measure `stack` and `cfo` on typical batches | At 2×, median one-row prediction times were 3.05 ms for single, 5.03 ms for stack and 7.79 ms for CFO with the original vote. [Resource tables](../results/independent/TABLES.md) |
| Binary classification, ROC AUC | `cfo` and `single` | `six` and `stack` | At 2× on 20 new tasks, CFO vs single was 13/3/4. Six vs CFO was 12/1/7, while three vs CFO was 7/3/10. |
| Multiclass classification, log loss | `cfo` and `single` | `three`, `six` and `stack` | At 2× on 20 new tasks, CFO vs single was 11/6/3. Three vs CFO was 9/8/3 and six vs CFO was 10/6/4. |
| Regression, RMSE, room for refits | `six` and `single` | `three` and `cfo` | At 2× on 20 new tasks, six vs CFO was 8/10/2 and six vs three was 6/13/1. The latter was inconclusive after multiplicity adjustment. |
| Long search relative to trial cost | `cfo` and `single` | Keep a learned prefix if it still helps locally | At 8× CFO had the best mean rank on the 58 complete tasks. Three vs CFO was 13/32/15 and six vs CFO was 17/28/15 across all 60. |
| Fixed number of trials, flexible time | `six` or `v1` with the original vote | `cfo` and `three` | At 30 trials six had the best mean rank and at 60 trials v1 did. The v1 portfolio took 2.29 times the aggregate training time of CFO at 60 trials. |
| Hard cap of three distinct predictors | `single` or [`PortfolioAutoML(max_members=3)`](portfolio-experiment.md) with a portfolio in the research checkout | Measure the accuracy cost against an unconstrained vote | At 2× hybrid vs v1 gave 7/30/19 on 56 time-qualified tasks. Across all 34 practical ties, the median model size ratio was 0.48. |
| Grouped records, future observations, overlapping entities or rare labels | Design the split first | Verify that features exist at prediction time and that every required class is represented | Use group-aware or temporal partitions throughout tuning and validation. The random-fold pilot below assumes independent rows. Repeated predictors alone do not prove dependence. [Data audit](../results/validation/REPORT.md#external-validity-and-data-sources) |

The new [paired comparisons](../results/independent/pairs.csv) cover the procedures under identical splits. The shortlists above are descriptive. The panel contains only 12 datasets with at least 2,000 rows. The [earlier warm-start study](../results/expanded_portfolio/README.md) helped develop the rule and used different datasets.

### What the switches mean

- **Search.** CFO is FLAML's Cost-Frugal Optimization. `single` and `stack` use independent native FLAML searches. `cfo` here means a Caruana vote with FLAML's own initial configurations. `three`, `six` and `v1` supply the first 3, 6 or 3 points of [cost-v1](../benchmarks/portfolio/cost-v1.json), [cost-six](../benchmarks/portfolio/cost-six.json) or [original v1](../benchmarks/portfolio/v1.json), respectively. CFO continues after those trials.
- **Combination.** A cycle runs Random Forest, Extra Trees and LightGBM. Six starts add a second configuration per family. The original Caruana selector can pick multiple configurations of one family even with zero supplied starts. The usual 15 selections with replacement over up to 50 candidates determine weights. A three-start portfolio imposes no three-member cap.
- **Fallback.** `CaruanaAutoML(strategy="auto")` compares the vote and its own winner on the tuning holdout. Both outputs incur training cost. On the 60 independent tasks at 2×, the gate gave 0/51/9 against always voting with standard starts. Use a separate `single` search to measure what spending the same time on a single predictor buys.
- **Validation.** The timed studies and pilot use a 20% internal holdout. On small independent samples with enough observations per class, [`eval_method="cv"`](../README.md#train-once-and-compare-predictions) is a separate option for collecting out-of-fold predictions. It requires more fits per trial. These benchmarks did not test a threshold for switching to CV.

For one search without the pilot, follow the [three-start example](../results/cost_portfolio/README.md#use-the-portfolio-from-this-checkout). To try six starts for regression, use `cost-six.json`, `portfolio.starts("regression", 6)`, `task="regression"` and `metric="rmse"`. Use `predict` for numeric outcomes. The adapter's own `time_budget` covers search. Budget separately for selection and refits.

### How strong is the task-type rule?

The [replay](../results/advisor/REPLAY.md) uses the 29 previously examined OpenML tasks, ten official folds and three seeds. Choosing three starts for classification and six for regression produced **13/7/0** against the default-start vote on the original 20 tasks. The same comparison on the other nine tasks gave **8/1/0** at 1×, **8/1/0** at 2× and **3/4/2** at 4×. At 2× the rule used 643.73 s and the reference 641.60 s in total. With larger practical margins of 0.005 AUC and 5% relative loss, the 2× result fell to **1/8/0**.

We chose this rule after seeing those scores. At the primary budget on the 60 independent tasks the same rule gave 24/21/15 against CFO, with an adjusted p-value of 0.149. There is no validated cutoff based on row count, width, imbalance, missing values or category counts.

## Choose on the training data

**Budget the pilot separately.** With eight trials per inner search it costs 216 binary or 288 multiclass/regression trials before a final fit. It exhausted every tested first-use time budget or failed on a small training fold. Even sharing the pilot over 36 uses, it recorded 10/25/23 against the task rule at 2× on 58 tasks. For small splits, verify that each proposed configuration falls within the learner's search space on the inner training partition.

Use the [checkout installation](../README.md#install-from-this-checkout) and run [the helper](../benchmarks/advisor.py) in a dedicated Python process. The benchmark code temporarily patches FLAML during each sequential fit. Keep concurrent FLAML work in separate processes.

First reserve an untouched test set. Inspect only the training portion. The example uses an illustrative one-second allowance per fit.

```python
from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split
from benchmarks.advisor import profile_training, compare_on_training

X, y = load_diabetes(return_X_y=True, as_frame=True)
X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=11)
profile = profile_training(X_train, y_train, task="regression")
print(profile)

# Confirm that shuffled folds match how future observations will arrive.
result = compare_on_training(
    X_train, y_train, task="regression", iid=True,
    seconds_per_fit=1.0, batch_size=1,
)
print(result.summary, result.choice)

# Reuse the measurements for a 10 ms warm latency constraint.
limited = result.with_latency_limit(10)
if limited.choice is not None:
    model = limited.refit(X_train, y_train)
    # Evaluate this final procedure once on the reserved test set.
```

1. **Check the data.** Supply the task explicitly since integer targets can be continuous quantities. The profile reports metric, dimensions, class support, rows containing missing values, all rows in duplicate predictor groups and columns exactly matching the target. Investigate duplicate entities, proxies for the outcome and data availability manually. The pilot rejects literal target copies, misaligned pandas indices, constant regression targets and classification splits with fewer than five training examples per class. Five is a conservative check for a 20% internal holdout. Even five examples can give an unstable estimate.
2. **Choose the comparison.** By default the pilot fits `single`, `cfo` and `three`, adding `stack` for multiclass and `six` for regression. Override with e.g. `methods=("single", "three", "six")`. Each method uses the same three shuffled training folds, stratified for classification, and seeds 42, 137 and 2026. FLAML receives only each fold's fitting side. It uses a further 20% holdout for tuning and selection, then refits. The helper scores on the withheld side of the training fold. Fit any custom preprocessing within those boundaries.
3. **Account for cost.** Three folds × three seeds × four candidates require 36 full searches plus a final refit. Each has a six-trial minimum. Without `seconds_per_fit` the comparison fixes `max_trials` at 15 by default. With a time target it caps trials at 150 by default and estimates remaining work from each method's prior timings, starting with no measured reserve. Timed runs allow up to 30 fold-seed pairs per method. Mean complete training time may exceed the target by up to 5% for eligibility. This is a soft budget. Compare actual means and maxima before claiming equal time. A hard deadline needs a separate enforcement mechanism.
4. **Filter and choose.** The helper measures the median of three warm predictions on the requested batch size per fit. `max_predict_ms` limits the largest of these medians. Recheck latency on production hardware and realistic traffic. The first eligible reference in order is `single`, `cfo`, `three`, `six`, `v1`, `stack`. A challenger must beat it by the practical margin both on the overall mean and for a strict majority of seeds averaged over folds. Among qualifying challengers within the margin of the best, the same priority order breaks ties. This is a conservative design choice. Seeds share validation rows and do not provide independent statistical confirmation.
5. **Confirm separately.** Inspect `result.runs` for per-fit scores, starts, trials and timings. If all methods exceed a resource limit, `choice` is `None`. A failed fit stops the comparison to avoid scoring an incomplete set of pairs. `refit` uses the first search seed on all training rows. Check final training cost, model size and serving latency again. The pilot selects a procedure. Its scores are optimistic for estimating that selection's generalization.

## Three training-only examples

For each task we used the training rows of official fold 0 and left the outer test rows out of the pilot. At 0.8 seconds per fit, three internal folds and three seeds, 99 fits took 79.65 cumulative fit seconds. [Recorded measurements](../results/advisor/pilot.csv) include a batch size of one. The 10 ms column reuses those measurements. These are examples of the decision procedure on known tasks.

| Task | Metric | Single | CFO vote | Three | Six | Stack | Choice | With 10 ms limit |
|---|---|---:|---:|---:|---:|---:|---|---|
| phoneme | ROC AUC ↑ | 0.945071 | 0.937551 | 0.945923 | — | — | Single | Single |
| eucalyptus | Log loss ↓ | 0.976865 | 0.792380 | 0.758879 | — | 0.762897 | Three | Stack |
| Moneyball | RMSE ↓ | 26.544867 | 24.880675 | 25.018751 | 23.942057 | — | Six | Single |

On phoneme the average AUC gain was 0.000852. Only one seed cleared the 0.001 margin. On eucalyptus the three-start vote's largest warm median was 16.20 ms. Stacking reached 7.94 ms. On Moneyball only the single model passed the illustrative 10 ms filter. A shuffled split on Moneyball addresses interpolation across observed teams and seasons. Forecasting future seasons needs a chronological design.

To repeat the examples with the [cached OpenML data](../README.md#reproduce-the-external-validation), use the same training sides. Timed runs may change the realized trial counts, scores and choices.

```python
from pathlib import Path
from benchmarks.advisor import compare_on_training
from benchmarks.portfolio_run import _load_task

for task_id in (168350, 359954, 167210):
    X, y, splits, _ = _load_task(task_id, Path(".cache/openml"))
    train, _ = splits[0]
    task = "regression" if task_id == 167210 else "classification"
    pilot = compare_on_training(X.iloc[train], y[train], task=task, iid=True, seconds_per_fit=0.8)
    print(task_id, pilot.summary, pilot.choice, pilot.with_latency_limit(10).choice)
```
