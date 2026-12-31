# Choosing and inspecting the optional ensemble methods

The original vote gives every observation the same set of model weights. A model chosen three times in a retained sequence of ten choices receives 30% of the vote. The original search optimizer, Cost-Frugal Optimization (CFO), tries to find a strong individual model. The vote can only combine the models it receives.

That distinction matters. Imagine two models that both predict customer cancellations well on average. If both miss the same customers, combining them may change very little. A third model with a worse individual score might correctly identify many of those customers. We can now ask CFO to look for models that improve the **combined** prediction. We can also test whether the resulting weights are stable, make the weights depend on the customer, or choose a smaller set of models for deployment.

These features are experiments in this package for local FLAML 3.1.0. All are optional. Calling `CaruanaAutoML()` preserves the previous behavior. The [development pilot](../results/improvements/REPORT.md) found different trade-offs for different tasks. It provides no basis for enabling all options together by default.

## Start with one change

This self-contained example measures the effect of speeding up selection. The final test sample stays outside both searches. The example uses the three prepared starts so the two searches begin with the same settings. You can also omit the portfolio to use ordinary CFO initialization.

```python
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

from flaml_ensemble import CaruanaAutoML, CostPolicy, EnsembleOptions

X, y = load_breast_cancer(return_X_y=True, as_frame=True)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
settings = dict(task="classification", metric="roc_auc", max_iter=15, seed=42, n_jobs=1)
ordinary = CaruanaAutoML(portfolio="cost-three").fit(X_train, y_train, **settings)
fast = CaruanaAutoML(
    portfolio="cost-three",
    options=EnsembleOptions(accelerated=True, early_exit=True),
).fit(X_train, y_train, **settings)

p = fast.predict_proba(X_test)
np.testing.assert_array_equal(ordinary.predict_proba(X_test), p)
np.testing.assert_array_equal(fast.predict(X_test), fast.classes_[p.argmax(axis=1)])
print("Test AUC", roc_auc_score(y_test, p[:, 1]))
print("Selection seconds", ordinary.selection_seconds_, fast.selection_seconds_)
print("Work on the last label request", fast.last_early_exit_)
```

With a fixed trial count, the two runs should make the same selections given the same trial predictions. Keep the environment, split, random seed and tree counts fixed. With a time limit, the number of completed trials can vary. The `time_budget` argument limits the search. Set aside additional time for voting and refits. Measure elapsed time around the entire call to `fit` when you have a deadline.

### Which question are you asking?

| Question | Option to try first | What to check before using it |
| --- | --- | --- |
| Can we make selection faster while preserving the original vote? | `accelerated=True` | Compare member identities, weights, validation score and elapsed time. |
| Can the last trials improve the vote? | `search_objective="ensemble"` | Inspect which configurations were actually tried. Compare on fresh rows. |
| Does rewarding candidates that make different mistakes help? | `search_objective="diversity"` | Look for a change in proposals compared with ensemble guidance alone. |
| Can a previously chosen model lose its place when a better combination emerges? | `corrective=True` | Inspect the proposal and removal history. Use log loss or RMSE. |
| Would a different validation sample give very different weights? | `bootstrap_repeats=20` | Check inclusion frequencies and scores on the omitted rows. Count the additional refits. |
| Can we accept a small validation loss in return for a cheaper vote? | `cost_policy=CostPolicy(...)` | Check estimated costs and benchmark the final predictor on the intended machine. |
| Should the vote change with the observation? | `conditional=True` | Check whether the validation comparison accepted the change and inspect weights for new rows. |
| Are only class labels needed? | `early_exit=True` | Compare label latency at the production batch size. Probability requests still run the entire vote. |

## How the choices work together

The pipeline first runs the search. It records validation predictions for each eligible trial and checks that every trial saw the same validation rows. With cross-validation it retains the fold boundaries. A score gives equal importance to each fold and honors supplied row weights within a fold. The normal Caruana sequence is always available as a reference. Correction can construct a different sequence. Bootstrap can repeat the chosen selection algorithm. An optional deployment policy or an observation-dependent weighting rule then determines the vote. The adapter refits each distinct selected configuration once, sharing the full fit of the individual winner when possible.

Here is a deliberately expensive example for testing the full sequence. It uses log loss to exercise correction even for a binary target. The tolerance accepts an absolute increase of up to 0.01 log-loss units relative to the best feasible candidate on the validation rows.

```python
options = EnsembleOptions(
    accelerated=True,
    search_objective="ensemble",
    ensemble_fraction=0.4,
    refresh_interval=6,
    corrective=True,
    bootstrap_repeats=20,
    cost_policy=CostPolicy(score_tolerance=0.01),
    early_exit=True,
)
model = CaruanaAutoML(options=options, portfolio="cost-three").fit(
    X_train, y_train, task="classification", metric="log_loss",
    eval_method="cv", n_splits=3, max_iter=15, seed=42,
)
print(model.diagnostics_["search"])
print(model.diagnostics_["bootstrap"]["inclusion_frequencies"])
print(model.diagnostics_["cost"]["chosen"])
print(model.members_)
```

For regression, pass `task="regression", metric="rmse"` and choose a tolerance measured in the units of the target. For example, 0.5 means half a day when predicting durations in days. Automatic regression scoring uses R². Specify RMSE explicitly for guided search, accelerated regression, conditional regression or correction.

### 1. Faster selection

The accelerated path reuses comparable individual losses from FLAML, groups identical validation predictions for repeated scoring and preserves trial order and ties. It has dedicated calculations for binary ROC AUC, log loss and RMSE. AUC respects equal probabilities. Log loss uses the probability of the observed class and the row's total probability. Regression reuses products of prediction errors when the calculation is well conditioned. Ambiguous choices are checked with the original scorer.

The default is `accelerated=False`. Other metrics, sample weights and inputs outside the numerical safeguards use the original selector. Check `diagnostics_["selector"]` and, on fallback, `selector_fallback_reason`. Acceleration applies to the greedy selector, including eligible repeated selections. It does not accelerate the optimization solver, train more trees automatically or change the search objective by itself.

### 2. Search for complementary models

With `search_objective="individual"` the search works as before. With `"ensemble"`, the last fraction of trial slots is reserved for guidance. In the 15-trial example the first three trials are prepared starts, the next six optimize individual quality and the final six optimize the contribution to a fixed reference vote. The split refers to trial counts. A slow trial can consume much more time than another.

For a reference made of ten selections, the candidate receives one part in eleven. The previous vote receives ten parts. The candidate's contribution is the reduction in validation loss from this addition. AUC is converted to loss by subtracting it from one. The candidate can have a worse individual score and still earn a positive contribution. FLAML continues to record standalone losses and preserve its individual winner.

After `refresh_interval` guided trials the reference can change. The adapter re-evaluates retained evidence against the new reference and starts a fresh CFO history per learner from the best re-scored evidence available. This keeps comparisons within the same objective. The selection library protects useful contributors as well as the best individual trial. Temporary search evidence is capped at twice `max_candidates` plus the number of learners.

Use sequential CFO, round-robin learner scheduling and ROC AUC, log loss or RMSE. The default `ensemble_fraction` is 0.4 and must be strictly between zero and one. The minimum warm-up allows for requested starts plus at least two trials or one per learner, whichever is larger. A short run can finish entirely in the individual phase. Check `diagnostics_["search"]` for actual counts and the reason, then inspect `guidance` for the dispatched configurations, individual losses, reference identifiers, combined losses and objectives. Guidance uses the ordinary vote as a reference even when later stages are enabled.

### 3. Correct the weights during selection

With `corrective=True` the algorithm begins with the best individual validation score. At each step it tries a new member and jointly adjusts the current members' weights. Every weight must be nonnegative and all weights must sum to one. An existing member can drop to zero. This changes which addition looks promising next. The correction optimizes clipped log loss or squared regression error. Each update must improve the actual validation measure, including the mean of fold RMSEs for regression. If the solver fails, the algorithm can accept an improving uncorrected proposal or keep the previous solution.

For other metrics, including AUC, the correction is skipped and `diagnostics_["corrective"]` explains why. The correction trace describes the selection on the original validation sample. When bootstrap is active, each draw runs its own selection.

### 4. Check selection stability

The default `bootstrap_repeats=0` disables resampling. With 20 repeats, the selector sees 20 samples drawn with replacement within each validation fold. For classification it samples within classes. All candidates use the same draw. A model chosen in only five draws has zero weight in the other fifteen when the weights are averaged. A model can therefore have a positive final weight even if the original sequence omitted it. Refitting a larger set of models can make deployment more expensive.

The `bootstrap` entry describes that stage before a cost policy or conditional weighting. A near tie can also be sensitive to summation order. Use `vote_score_` for the selected vote. The entry contains inclusion frequencies, weight standard deviations, valid repeat counts, coverage and scores on omitted rows. An omitted row is often called an out-of-bag observation. A draw may have too few omitted examples to score a fold. The diagnostics count these cases. No base learner is trained again for a draw. The same candidate library and earlier tuning decisions are shared by all draws.

For a separate check on the choice between three procedures, supply predictions for the same held-out observations. Every row must have been excluded from training and tuning by **all three** procedures. Use the same class column order throughout. For regression provide three vectors, omit `classes` and set `metric="rmse"`.

```python
from flaml_ensemble import estimate_selection_bias

# Each array is aligned with y_oof. The fold IDs identify the outer splits.
diagnostic = estimate_selection_bias(
    y_oof, single=p_single_oof, vote=p_vote_oof, stack=p_stack_oof,
    classes=class_order, fold_ids=outer_fold_ids, metric="log_loss",
    repeats=20, seed=42,
)
print(diagnostic["selection_counts"], diagnostic["optimism"])
```

Each draw chooses a procedure on the sampled observations and scores it on the excluded ones. Positive optimism means that choosing and scoring the winner on all supplied rows looked better than the mean excluded-row result. This estimate is conditional on the supplied predictions. Use an untouched test set to evaluate the entire selection and tuning process.

### 5. Choose a vote under cost constraints

Set one or more of `max_latency_ms`, `max_bytes` and `max_refit_seconds` on a `CostPolicy`. All caps are inclusive. Before final refitting, the adapter estimates each member's cost from a median of three warm single-row calls, its serialized byte count and trial duration divided by the number of validation folds. The refit estimate subtracts time spent inside scoring and profiling. It still includes some setup work. For cross-validation it takes the median latency and the largest byte count across folds. Shared configurations are charged once. These measurements add training time.

The choices include individual candidates, every prefix of the original greedy sequence and the proposed final vote. A point is dominated when another point is at least as good in all four measures and strictly better in at least one. The remaining points form the Pareto frontier. Within the caps and `score_tolerance` of the best feasible validation score, the policy prefers the lowest estimated latency, then fewer bytes, shorter estimated refit time and better score. The default tolerance is zero. A singleton or an earlier prefix can win even after an expensive bootstrap.

Inspect `diagnostics_["cost"]["frontier"]` and `["chosen"]`. An impossible policy raises `CostInfeasibleError` with a `diagnostics` attribute. The caps apply to estimated costs for the static vote. They exclude the separately retained single model, preprocessing, search history and orchestration. Serialized bytes measure storage. Resident memory, post-refit size and service latency can differ substantially. Verify final requirements on the deployment hardware.

Use `strategy="vote"` with a cost policy. An explicit prediction override to `strategy="single"` or `"auto"` can bypass the policy.

### 6. Reward useful diversity

With `search_objective="diversity"`, CFO receives an additional reward only when the candidate improves the reference vote. The method measures correlation between the reference's and the candidate's validation errors. It uses signed residuals for regression and one minus the probability assigned to the correct class for classification. Constant error vectors supply no correlation information. The bonus is the smaller of half the positive contribution and `diversity_weight * (1 - correlation) / 2`. The default weight is 0.01. Setting it to zero recovers ordinary ensemble guidance. This uses errors observed after fitting a candidate. Predicting diversity for configurations before training remains an open research question.

### 7. Let the weights vary by observation

Set `conditional=True` to fit a regularized weighting function over the active members. It starts from the global weights and adjusts them using disagreement, dispersion, the global prediction and classification confidence. It can also use missingness, a standardized distance from the training center over up to 16 numeric columns and up to three signed numeric coordinates. With a holdout the center uses the inner training partition. With cross-validation it uses the common training table. These signals refer to the table after FLAML preprocessing. Imputation can remove the original missingness signal. The fitted rule stores summary statistics and coefficients.

A larger `conditional_penalty` discourages departures from global weights. The default is 0.1. The function learns from log loss for classification and scaled squared error for regression. A three-way split of the validation predictions checks the fitted weighting rule on rows left out of each fit. Both this check and the final fitted rule must improve the requested validation metric. This check is internal to the selected library. The earlier search and global weight selection already used these validation rows.

The vote stays constant if there is only one member, support is insufficient, optimization fails or the check finds no measurable gain. Consult `diagnostics_["conditional"]` for the decision. Use `model.predict_weights(X_new)` for a matrix with one row per observation and one column per entry in `members_`. The values in each row sum to one. When the rule is static, every row repeats the same weights.

The conditional rule needs predictions from all active models. It is incompatible with `early_exit` and `cost_policy`. Supported metrics are ROC AUC, log loss and RMSE.

### 8. Stop as soon as the class is decided

With `early_exit=True`, a static classification vote evaluates higher-weight members first. For each row, it stops when the lead of the first class over the second exceeds the total remaining weight plus a numerical safety margin. Even unanimous support for the second class would then leave the result unchanged. Ties are resolved using the ordinary arithmetic order.

This optimization applies to `predict` for standard FLAML LightGBM classifiers and single-job Random Forest and Extra Trees classifiers with supported inputs. Other estimators, regression and requests for probabilities use full predictions. The `last_early_exit_` counters refer to the latest eligible label call. A member-row evaluation means one model scoring one observation. Processing smaller batches introduces overhead, so fewer evaluations can still take more time.

## Reading an audit trail

The entries in `diagnostics_["candidate_trial_ids"]` map library positions to actual trial identifiers. For example, the first inclusion frequency belongs to the first trial in that list. The `count` fields of `members_`, `trajectory_` and `selection_positions_` describe the original greedy sequence. Use `members_[i]["weight"]` for the final global weight and `predict_weights` for observation-specific weights. A corrected or resampled vote can have a positive weight and a zero original count.

The `single_score_` and `vote_score_` attributes refer to internal validation. The separate `strategy="auto"` comparison keeps the single model on numerical ties. Its decision is made on the same data used for tuning. For an unbiased comparison, reserve fresh observations for measuring the chosen workflow. See the [implementation plan and paper references](ensemble-improvements-plan.md), [pilot protocol](../benchmarks/improvements/PROTOCOL.md) and [results with reproduction instructions](../results/improvements/REPORT.md).
