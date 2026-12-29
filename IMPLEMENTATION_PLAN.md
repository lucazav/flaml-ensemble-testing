# Implementation plan for Caruana voting in FLAML 3.1.0

This plan precedes the implementation and fixes the primary analysis before looking at test scores. Keep code, tests and reports in English. Work on this repository only. A future FLAML fork and pull request are separate steps.

## 1. Questions and scope

1. Can a post-search ensemble reproduce the selection and weighting decisions described by the public Azure tabular runtime on the same prediction matrix?
2. At the same FLAML trial budget, how often does a weighted vote improve on standard FLAML AutoML? How often does a validation-based choice between the two help?
3. How much selection, refitting and prediction time does this cost? Track the number of unique members, repeated selections and the share of votes assigned to each trial.

Target local sequential tabular binary classification, multiclass classification and single-output regression. Support internal holdout and ordinary cross-validation. Start with dense NumPy inputs and pandas tables. Exclude distributed execution, ranking, forecasting, grouped or time-based splits and automatic feature engineering from the first integration. Do not silently substitute in-sample predictions for held-out predictions. A single trained winner cannot reconstruct discarded trials. Collect predictions while FLAML still has the fitted trial models.

## 2. Source and integration boundary

- Use the installed FLAML 3.1.0 distribution. Verify its version and isolate private hooks in an adapter. Reuse FLAML's own trial scheduling, estimator classes, hyperparameter handling, validation loss calculation, preprocessing, label decoding and full-data retraining. Avoid copying an entire AutoML module or modifying site-packages. Reference the [pinned code](https://github.com/microsoft/FLAML/tree/v3.1.0/flaml/automl) and the [comparison](comparison.md).
- Implement the selection procedure independently from its algorithmic description. Inspect the public Microsoft runtime files listed in the comparison to settle initialization, ties, normalization, CV averaging and iteration counting. Do not vendor Azure source or require Azure credentials.
- Keep the numeric selector independent of FLAML and estimators. Keep soft voting independent of the search controller. Put the bridge in a separate module so a future upstream change can replace it with a supported hook.
- Expose a local `CaruanaAutoML` with familiar `fit(X, y, task=..., metric=..., ...)`, `predict`, `predict_proba` and `classes_`. Preserve access to the underlying standard winner. Expose both the vote and an option to choose the better validation result. Expose enough metadata to audit selection without retaining all training data.

## 3. Collect a candidate library

1. Run a single FLAML search without native stacking. Use all trial records, including non-winners of a learner family. Keep a distinct, stable trial ID, learner name, effective configuration and validation score. Disable subsampling, class augmentation and label overlap for comparable validation rows. Use fixed seeds and full training data per inner fold.
2. Prefer FLAML's callable evaluation metric to observe fitted models on each validation fold. Use FLAML's native metric loss where possible. Capture class-aligned probabilities for classification and numeric predictions for regression. Record the validation targets, optional weights and fold boundaries in the same order. Check that subsequent trials share the same validation layout. Associate each batch with the finished trial through one isolated AutoML hook, after FLAML resolves effective iteration counts. If the hook proves unreliable, use an explicit training log with fixed-split replay and record the extra cost and any differences.
3. Reject non-finite trial scores and malformed predictions. Keep the best 50 eligible trials in stable primary metric order. Bound prediction memory by that cap, releasing discarded trials. Retain multiple configurations of the same family. Surface failures explicitly, including the absence of valid models.
4. Use encoded class order internally. On prediction, align probability columns by class ID, pad absent classes with zero and decode final labels through FLAML. Ensure no prediction matrix from the external test set can be passed into fit by the benchmark runner.
5. For CV compute the metric separately per fold and average fold scores. Do not score a pooled vector for a non-additive metric. Keep the original metric orientation for the relative threshold. In particular ROC AUC uses its natural score, not 1 minus AUC.

## 4. Caruana selection and voting

- Sort by individual score, resolving equal scores in trial order. Accept both maximization and minimization. Initialize from up to five top candidates within a 5% relative margin of the best score, capped at half the selection budget rounded down. Use one candidate for a one-position budget. Handle zero and negative best scores explicitly.
- Default to 15 total selection positions capped by the search trial budget. Initialization consumes positions. Allow selection with replacement even when there are fewer candidates than positions.
- At each step simulate adding each candidate, normalize averaged probabilities by row, and evaluate the primary metric. Break ties by better individual performance, then stable order. Continue through non-improving steps. Preserve the earliest strictly best prefix, including initialization. Track both the full trajectory and the chosen prefix.
- Collapse repeated IDs into frequencies divided by prefix length. Refit each distinct selected configuration once on all available training rows using FLAML. Reuse the standard refit when the selected configuration is identical. Never fit a model per repeated position.
- Compute a convex weighted sum of class probabilities or regression predictions. Choose the most probable class in canonical order. Provide a raw vote even if its validation score is worse than the best individual. For the optional automatic choice, require strict improvement to select voting, favoring the simpler single model on ties.
- Document intentional differences from managed Azure, including the refit policy, supported metrics, optional single-model choice and the absence of a full Azure service comparison.

## 5. Verification before interpreting scores

- Test known small matrices against a separate slow enumeration of one-step greedy additions. Cover maximization, minimization, signed thresholds, exact boundaries, replacement, tie resolution, non-monotone trajectories, one candidate, invalid shapes, NaNs, cap and deterministic order.
- Test class-column permutations, missing classes, non-numeric labels, row sums, weighted regression, serialization, invalid weights and mismatched inputs. Check that changing order of prediction columns cannot change a predicted label when class metadata follows the change.
- Integration checks must exercise real FLAML searches for all three task types, including repeated configurations from one family, both validation modes and explicit choice of strategy. Check metric parity with FLAML, preprocessing, independence across successive fits and serialization. Reject incompatible settings with actionable errors.
- Smoke-test the runner with a small subset and check official split integrity, target isolation, metric direction, deterministic identifiers and result aggregation. Keep network-dependent tests separate from the offline suite.

## 6. Prespecified OpenML AutoML Benchmark study

Use OpenML's [AMLB classification suite 271](https://www.openml.org/s/271) and [AMLB regression suite 269](https://www.openml.org/s/269). This is a resource-bounded subset, not an official leaderboard submission. Select small, diverse tasks before evaluating scores. Use the official task train/test splits for repeat 0, sample 0, folds 0–9. No replacement with random outer folds. Log unavailable tasks, failures and retries. Do not choose tasks or folds based on model performance.

| Task ID | Dataset | Type | Primary metric | Better |
|---:|---|---|---|---|
| 146818 | Australian | binary | ROC AUC | higher |
| 359955 | blood-transfusion-service-center | binary | ROC AUC | higher |
| 359959 | cmc | multiclass | log loss | lower |
| 359960 | car | multiclass | log loss | lower |
| 359930 | quake | regression | RMSE | lower |
| 359931 | sensory | regression | RMSE | lower |
| 359933 | space_ga | regression | RMSE | lower |
| 359935 | wine_quality | regression | RMSE | lower |

1. Fetch OpenML metadata, source data and official split files. Preserve row order, nominal types and missing values. Follow target and ignore-column metadata. Cache locally with source identifiers and checksums. Exclude downloaded datasets, models and transient output from version control.
2. Use 15 trials, seed 42, one model thread, no wall-time cutoff, internal holdout of 20%, no automatic augmentation or label overlap, no sampling, and round-robin scheduling over rf, extra_tree and lgbm. Fixed trial count avoids changing the number of candidates with machine load. Parallelize across outer folds within four CPUs and 16 GB of RAM. Limit BLAS and OpenMP threads. Count fitting overhead separately.
3. Run **unmodified FLAML AutoML with ensemble=False** as an independent control with matching search settings. Run the new adapter with the same settings. Also score the adapter's own single winner so differences from scheduling can be detected. Evaluate both the raw vote and a validation-gated choice. The primary comparison is raw vote against independent standard FLAML. Native stacking is an optional additional experiment outside this primary comparison.
4. For each task and fold, log train/test sizes, metric, scores, baseline agreement, validation decision, selected IDs, learners, weights, timing and errors. Persist resumable per-fold records. Bind cached results to the configuration and task split. Keep training separate from scoring. Do not tune against external results.
5. Report means and oriented paired deltas by task, fold win/tie/loss counts with absolute tolerance 1e-10, task-level counts and mean ranks. Do not average raw scores across different metrics. Report runtime and model size proxies, including cases with no ensemble advantage. The ten folds share training examples and cannot be treated as independent studies. Avoid significance claims from eight tasks.
6. Include a reproducible CLI, version information, a compact machine-readable results artifact, data provenance and a readable report with limitations. Record deviations from this plan and justify them. Run offline tests, lint, inspect results and verify the working tree before handoff.

## 7. Work allocation and upstream path

After this plan is saved, three GPT-6.2 Sol agents at extra-high reasoning work independently on the selector and predictor, the OpenML data layer, and the benchmark driver. The primary agent owns the FLAML bridge, cross-component tests, integration, benchmark execution and final report. Review the integrated code again before finishing. For an eventual FLAML PR, preserve the current boolean stacking behavior, add an opt-in method, expose a bounded trial-prediction callback and port small deterministic tests. Keep downloads and long benchmark runs outside upstream unit tests.

## 8. Extension requested after the first eight tasks

The first 80 outer folds were evaluated before this extension. Freeze a second group before inspecting any of its scores. Use the same two official suites and all ten official folds per task. The extension adds four binary, four multiclass and four regression tasks, chosen by size, feature count and availability. It includes more features, classes and rows while keeping CPU requirements manageable.

| Problem | Additional OpenML tasks |
|---|---|
| Binary | 168757 credit-g, 359956 qsar-biodeg, 359958 pc4, 359965 kr-vs-kp |
| Multiclass | 190146 vehicle, 168784 steel-plates-fault, 359963 segment, 359969 first-order-theorem-proving |
| Regression | 359932 socmob, 359951 house_prices_nominal, 359944 abalone, 359942 colleges |

Replace an unavailable source only before scoring and document any substitution. Keep the primary analysis, methods, search settings, metric choices and outer tie tolerance fixed. Run the independent single-model and native stacking comparisons on both groups with the same final code. Report original, extension and pooled comparisons separately. Preserve the initial task IDs and identify the new group with `extension_tasks` in the manifest.

Review of the first implementation identified a numerical issue when the vote contains only the best model. Repeated averaging can change the last bit of its score. Run every selection step to match the public Azure selector. Treat validation scores within `atol=1e-15, rtol=1e-14` as numerically tied for the optional automatic choice. The primary raw vote is independent of this choice. Check selector parity using the public runtime's selection methods, with identical validation matrices and a shared metric evaluator, on synthetic data and fold 0 of each task.
