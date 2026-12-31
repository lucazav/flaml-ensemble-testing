# FLAML follow-up plan for shared-search ensembles and training guidance

**Goal** — Let analysts fit native stacking and accelerated Caruana voting in one AutoML run. Add a lightweight helper that inspects the training data and explains which comparisons are feasible and worth trying.

**Architecture** — Add `ensemble="both"` at the existing AutoML entry point. Share data preparation and the hyperparameter search. Build each ensemble with its own training procedure. Keep the helper independent of `AutoML.fit` so calling it never changes the search, fits a model or chooses the deployed predictor.

**Dependencies** — Python, NumPy, pandas, scikit-learn and the existing FLAML AutoML dependencies. Use FLAML's test and documentation tooling. No new runtime dependency.

**Starting point** — Branch from upstream `main` after [PR #1831](https://github.com/microsoft/FLAML/pull/1831) merges. The local `feat/shared-search-ensembles` prototype is based on `a23c33c`. Read it as an implementation reference and verify every carried change against the merged code. The latest reviewed first-PR head when this plan was written was `098dde8`.

## What users will get

The AutoML search tries different learning algorithms and settings. Stacking takes one selected configuration per participating learner and trains a final model to combine their outputs. Caruana learns voting weights from held-out predictions and can give weight to several configurations of one learner. One search can supply the candidate information for both approaches. Each final ensemble still needs its own training work.

The following interface is proposed for review. Keep the behavior of existing settings as implemented on the merged baseline.

| Fit setting | Proposed behavior |
| --- | --- |
| `ensemble=False` | Return the selected single model. |
| `ensemble=True` or the legacy stacking dictionary | Use native stacking with its existing defaults and options. |
| `ensemble="caruana"` or the accepted Caruana dictionary | Use accelerated Caruana voting with the options accepted in #1831. |
| `ensemble="both"` | Fit the native stack and the Caruana vote from one search. Stacking is the primary model. |
| `ensemble={"method": "both", "primary": "caruana", "stacking": {...}, "caruana": {...}}` | Fit both with method-specific options. Use the named primary for ordinary predictions. Both nested dictionaries and `primary` are optional. |

`"both"` always means these two methods. Use `automl.ensemble_models_` to inspect the two fitted estimators. The property returns a fresh dictionary with keys `"stacking"` and `"caruana"` after a successful combined fit, and an empty dictionary when the installed fit has no combined pair. Expose a keyword-only `ensemble_method` on `predict`, `predict_proba` and `score` to select an output through FLAML's usual input and output transforms. Without the keyword, these methods and `automl.model` use the primary. An explicit request for an unavailable result raises a clear error. Document that calling the underlying estimators directly can require FLAML-prepared inputs. Search attributes such as `best_config`, `best_estimator`, `best_loss` and `modelcount` describe the shared search. Neither the primary nor the vote weights are selected using an external test score.

## 1. Lock the upstream baseline after the merge

**Files to inspect** — `flaml/automl/automl.py`, `flaml/automl/ensemble.py`, the selector and evaluation modules they use, `flaml/automl/task/generic_task.py`, `test/automl/test_caruana.py` and the AutoML use case guide.

- [ ] Record the upstream baseline commit, installed dependency versions and the first PR's accepted public options. Compare the accepted patch with `098dde8` and list behavior changes by task, metric, validation mode, class support, search, refit and prediction. Treat documentation-only changes separately when deciding which measurements need repeating.
- [ ] Confirm the compatibility of the classification holdout path. In the reviewed version, internal uniform and stratified holdouts reject a class with fewer than two observations before preparing the split. Explicit validation follows its own requirements. Verify the merged behavior and use it in the helper rules and examples.
- [ ] Run the merged baseline's Caruana and native stacking tests. Record existing failures with their reproducible commands. Create a separate implementation branch based on this baseline. Port the relevant prototype changes as reviewable patches, including any needed adjustments from the review of #1831.

## 2. Integrate both ensembles into one fit

**Files** — `flaml/automl/ensemble.py`, `flaml/automl/automl.py`, `test/automl/test_combined_ensemble.py`.

- [ ] Add a combined-mode parser that runs before the existing Caruana-only parser. Validate the primary, dictionary shapes and supported keys. Reuse the Caruana option validator and stacking's accepted options. Preserve caller dictionaries and existing argument precedence between construction and fit.
- [ ] Apply the merged Caruana guardrails to the shared run and keep the native stack's requirements. Capture eligible held-out trial predictions through the existing Caruana callback while preserving the losses and per-learner state the search and stack use. Use one search, one trial limit and one reported search count. Call the shared setup only once.
- [ ] Factor out native stack finalization. Preserve its learner filters, final estimator, passthrough handling, fit parameters and retry behavior. Build the vote with the merged Caruana selector and refit path. Keep stacking's out-of-fold fits. Trial predictions may come from different fitted models, splits or rows and must not be used to replace them.
- [ ] Build both outputs in local variables and publish them together after both succeed. If the run cannot build both, report the reason and leave no partial combined result. Preserve the existing failure behavior for legacy modes. Test the state after validation rejects a refit, after finalization fails and after a later successful fit replaces an earlier pair.
- [ ] Route predictions to the requested estimator without temporarily switching `automl.model`. Cover labels, probability column order, sample and metric arguments to `score`, age of saved objects, normal serialization and multiple fits on the same instance.
- [ ] Instrument the sequential search and assert one call. With fixed trials and aligned data preparation, folds, learners, seeds and effective search settings, compare each result with its separate-mode equivalent. Cover binary and multiclass classification and regression, internal holdout and CV when supported, explicit validation, a configured stacking combiner, fewer than two usable stack learners, and unavailable or unsupported vote candidates. Record any intentionally different effective settings that prevent exact parity.
- [ ] Run `python -m pytest -q test/automl/test_combined_ensemble.py test/automl/test_caruana.py` and the existing tests covering native stacking, refit and persistence. Record the exact selections and results against the upstream baseline.

## 3. Measure optional reuse of equivalent final fits

**Files if justified** — `flaml/automl/ensemble.py`, `flaml/automl/automl.py`, `test/automl/test_ensemble_reuse.py`.

- [ ] Measure the shared-search implementation first. Keep the prototype's reuse of fitted stack members as an optional, separately reviewable change. It can only save a full-data refit when the vote selected the same effective configuration as a stack member.
- [ ] Restrict any reuse to known built-in native Random Forest and Extra Trees estimators. Require equivalent data and row order, targets, probability class order, effective configuration, fit parameters and reproducible random state. Fall back to the regular vote refit when a condition cannot be established, including unsupported fit overrides, weights, resource limits or custom learners.
- [ ] Verify prediction and weight parity with reuse disabled, a lower count of full-data fits when the guard succeeds and unchanged stacking fold counts. Test both successful reuse and fallback. Include this optimization only if the equivalence tests and fit counts justify the extra integration.

## 4. Implement the lightweight helper against the merged contract

**Files** — Proposed public module `flaml/automl/ensemble_advisor.py`, `test/automl/test_ensemble_advisor.py` and the AutoML use case guide. Use the profiling code in [the research advisor](../../../benchmarks/advisor.py) as a reference. Leave its training pilot in the research repo.

```python
def recommend_ensembles(
    X,
    y,
    *,
    task: str,
    metric: str | None = None,
    eval_method: str = "auto",
    split_type: str = "auto",
    external_validation: bool = False,
    estimator_list: list[str] | tuple[str, ...] | None = None,
    training_time_limited: bool = False,
    latency_sensitive: bool = False,
) -> dict:
    ...
```

- [ ] Validate that the data has compatible dimensions and, where both inputs have labeled row indices, that those indices align. Report row and feature counts, class counts for classification, missingness and possible leakage indicators such as a column exactly equal to the target. For representations the profile cannot inspect safely, skip optional checks with a reason and avoid densifying sparse input. No file or network access, mutation of inputs or call to a training method.
- [ ] Return `profile`, `metric`, `reference`, `candidates`, `comparison_fit_kwargs` and `warnings` as a documented dictionary. Give each candidate a stable method name, an eligibility status (`eligible`, `conditional` or `unsupported`) and reasons. Give warnings stable codes and messages readable without inspecting the source. When eligibility depends on details outside the signature, report the condition explicitly.
- [ ] Offer the selected single model as the reference for valid training data. For a strict serving budget, start with measuring that model and explain that ensembles can increase inference time. For a tight training budget, explain that a shared search saves search work and both final fits still consume time. Avoid unsupported hard time cutoffs.
- [ ] Determine the known parts of eligibility using the merged fit validation and metric resolution. Reuse pure checks where possible. If `eval_method="auto"` needs unspecified settings to resolve, return a conditional recommendation. For external validation, flag the need to verify disjoint observations and class coverage. For group or time splits, explain how to retain that split structure for evaluation and withhold automatic combined fit settings pending split review. For a known learner list with fewer than two distinct learners, skip stacking and `both`.
- [ ] For an eligible setup, suggest Caruana and stacking as challengers. Offer `{"ensemble": "both"}` as a way to compare the two after one shared search. The returned settings supplement the caller's common task, metric, data and search settings. Include explicit ensemble-specific fit requirements such as `retrain_full=True` if required by the merged code. A passed profile cannot guarantee usable candidates after a search.
- [ ] Keep recommendations conservative. A feature equal to the target or an unresolved split calls for review before any comparison. Dataset size, missingness, duplicate rows and class imbalance provide context for that review. Introduce a performance-based decision rule only after evidence supports it. Keep standardized logistic stacking as a documented configuration for analysts to compare on classification, without a separate public ensemble mode.
- [ ] Test explicit task selection, input validation, warnings and status codes, supported and unsupported settings, singleton and sufficiently supported classes, external validation, one learner, ambiguous splits and user resource preferences. Test NumPy and pandas input and safe behavior for sparse input. Mock the fit entry point to fail if the helper calls it. Test that examples produce the documented settings and that representative combination settings are accepted by the merged fit path.

## 5. Revalidate recommendations after the merge

**Inputs** — The 50-data-set independent panel comprises 24 multiclass problems, 14 binary problems and 12 regression problems, collected via OpenML, Rdatasets, UCI mirrors and other public sources. Use the exact source versions and exclusions recorded for each data set. The earlier experiments used a research harness. Its performance results and the upstream integration need separate verification. [Benchmark report](../../../results/prospective/REPORT.md) · [Data and sources](../../../results/prospective/SOURCES.md)

- [ ] Before seeing refreshed scores, lock the merged commit, data versions, splits, seeds, eligible methods, metric directions, practical margins, aggregation and time tolerance. Use outer folds 0 and 5, search seeds 42, 137 and 2026, ROC AUC for binary classification, log loss for multiclass classification and RMSE for regression. Use strict margins of 0.001 AUC and 1% relative loss for a practical win. Record missing and failed runs with a reason.
- [ ] Replay candidate selection against the merged version on the 300 archived validation libraries. Confirm selected configurations, weights and validation losses. This tests selector parity. Independently use the historical outer results as descriptive evidence where the relevant procedure is unchanged. If the merge changes training, candidate availability or elapsed costs, rerun the affected contrasts under both fixed trials and matched full training time. Use the [reproduction instructions](../../../benchmarks/prospective/README.md).
- [ ] Call the helper on outer training rows only. Freeze its output before evaluating any of the candidate fits on the outer test rows. Compare the selected single model, accelerated Caruana and native stacking, and standardized logistic stacking on the compatible classification cases. Track how often the shortlist contains a feasible method within the practical margin of the best observed feasible method, how many fits the shortlist would ask the analyst to run and where a method was excluded. Report single-model reference coverage separately so the shortlist score stays interpretable.
- [ ] Treat `both` as a way of obtaining two fitted predictors, with one recorded score per predictor. Compare its outputs with two separately fitted ensembles on the same effective search configuration at fixed trials. Measure shared search, ensemble selection, refits and complete wall time. Use the Fashion-MNIST subset (`po03`), home equity defaults (`po12`) and California school mathematics scores (`pr18`) for representative end-to-end trials, plus a controlled case for exact fit counts. Extend the timed comparison if results support a broader time claim. Under a matched total time budget, give each procedure an allowance that covers finalization and disclose realized times and trial counts.
- [ ] Aggregate seeds within folds and folds within data sets. Report per-task wins, practical ties and losses and denominators by task type and budget. Keep practical tradeoffs visible, including fit time and warm prediction latency where measured. Record which decisions come directly from compatibility rules and which rely on benchmark observations. If subgroup evidence does not support a reliable preference, retain both eligible challengers in the guidance.

## 6. Document and prepare the second PR

**Files** — The existing AutoML guide and API docstrings in FLAML, plus a benchmark summary and PR draft in English.

- [ ] Explain which steps are shared, how the two ensemble procedures learn their combinations and why the final fits take time. Include one runnable example with an explicit training and test split, one `ensemble="both"` fit, named predictions and a shared test metric to compare the outputs. Show the difference between selecting a primary and comparing scores.
- [ ] Include a second example that runs the helper on the training data. Show how to read an eligibility reason and choose a comparison without changing AutoML settings automatically. Describe when to compare both methods, when to measure a single model first and when class support or the split design needs more attention. Explain standardized logistic stacking where relevant.
- [ ] Include benchmark sources, task counts, time and trial definitions, compared methods, observed results and limits. Identify the study that supports each recommendation. Run the documented examples, focused and legacy tests, lint and the existing docs build before preparing the review.
- [ ] Request review of split integrity, backward compatibility, prediction routing, state publication on refit and the evidence behind each decision rule. Keep the initial shared search, optional reuse and advisor changes individually reviewable.

The implementation and recommendation checks are scheduled after #1831 merges. Until then this document records the proposed design and the evidence required before publishing its guidance.
