# Tree portfolios and weighted voting for FLAML 3.1.0 — Implementation Plan

> **For agentic workers** — Use `superpowers:subagent-driven-development` or `superpowers:executing-plans` to implement this plan task by task. Check each box only after verifying its outcome.

**Goal** — Test whether inexpensive, previously learned starting configurations followed by FLAML's own search and a small weighted vote outperform the existing Azure-style vote at the same total fit time.

**Architecture** — Learn an ordered list of tree configurations offline on independent datasets. Supply a short, balanced prefix through `starting_points` and let FLAML's cost-frugal optimizer (CFO) spend the remaining trials. Select a sparse ensemble from held-out predictions, starting with the best single model, and refit each selected configuration once.

**Tech stack** — Python 3.12 for experiments, FLAML [3.1.0 at 5f950e8](https://github.com/microsoft/FLAML/tree/5f950e814dcd1773e0fe0d4383c32da13586cdcd), scikit-learn, LightGBM, NumPy, pandas and pytest. Use the existing [constraints](../../../benchmark-constraints.txt).

**Spec** — Read the [AutoML review](../../../research/automl/README.md), [paper evidence and overlap audit](../../../research/automl/PAPERS.md), [time protocol](../../../benchmarks/TIME_PROTOCOL.md) and [validation protocol](../../../benchmarks/VALIDATION_PROTOCOL.md) alongside this plan. The original prespecified design is recorded in commit `3312d10`. The original [Caruana plan](../../../IMPLEMENTATION_PLAN.md) and published results remain historical records.

## Delivery record

All seven implementation tasks are complete. The [frozen portfolio](../../../benchmarks/portfolio/v1.json) was learned from 1,080 development trials on 15 independent sources. The [benchmark report](../../../results/portfolio/main/REPORT.md) and [dataset tables](../../../results/portfolio/main/TASKS.md) cover 5,640 fresh fits on the 29 evaluation datasets. Replaying the saved development observations and rebuilding the reports reproduced identical file hashes.

The primary result did not meet the confirmation rule. The controlled follow-ups below remain separate studies. No change to FLAML defaults, fork or upstream submission is part of this delivery.

## Global constraints

- Local CPU execution only. Use `rf`, `extra_tree` and `lgbm`, in that order. Exclude TabPFN, all other neural models, remote prediction services and GPU dependencies from this study.
- Keep the package compatible with Python 3.10+. Require FLAML 3.1.0 at the adapter boundary. Preserve the existing package API, benchmark sources, pinned data, recorded metrics and result directories.
- Dense tabular pandas or NumPy inputs, single-output targets and IID splits. Binary classification maximizes ROC AUC, multiclass minimizes log loss and regression minimizes RMSE. The new adapter defaults regression to RMSE. The existing adapter retains its R² default.
- One local search at a time per worker, one model thread, four workers at most. Use all training rows, 20% internal holdout, `retrain_full=True`, `featurization="off"`, `sample=False`, `auto_augment=False`, `allow_label_overlap=False` and `ensemble=False` for the new method.
- Use only training data to set configurations, weights, validation policy and fallback choices. Keep all test scores out of stopping decisions. Write code, tests, reports and commit messages in English.
- This is a local experiment. A fork, publication, pull request or change to FLAML defaults is a later decision.

## Review focus

1. **Shared data under different names.** Require evidence of separate origins before a dataset contributes to portfolio construction. Task 3.
2. **FLAML silently adjusts or drops a starting point.** Compare requested, dispatched and effective configurations. Task 4.
3. **A weak candidate appears multiple times.** Count positions by effective configuration and fit a repeated member once. Tasks 2 and 5.
4. **Misaligned folds or probability columns.** Reject inconsistent held-out rows and restore the original label order. Tasks 4 and 5.
5. **The final refit consumes the remaining time.** Record the full overrun, return a valid fallback if available and keep the case in the report. Tasks 5–7.

---

## Decision and evidence

**Build a tree-only hybrid using the FLAML interfaces already present.** The main risk under our short budgets is spending most of the available time on initialization, repeated validation or refits. Keep the primary method small enough to leave trials for CFO.

| Choice | Reason and testable implication |
|---|---|
| Learn the starting configurations offline | [TabRepo](https://arxiv.org/pdf/2311.02971v3#page=7) found lower normalized error for the portfolio ensemble than for the portfolio winner at 1 h and 4 h. Use a portfolio-only control to measure the contribution of subsequent search in our seconds-long runs. |
| Keep the same learner families and schedule | A new learner or different family scheduler could explain a gain. CFO adapts configurations **within** each family. Round-robin fixes the order **between** families. |
| Start with three points, one per family | Leave six adaptive opportunities at the nine-trial minimum. The long-prefix diagnostic uses 15 points. Portfolio length counts initial trials. |
| Use 15 greedy steps with replacement | TabRepo Figure 5d found little improvement beyond 15. The primary method uses 15 even with fewer unique candidates. Compare 40 separately. |
| Cap active configurations at three | This is a new latency hypothesis. On the [nine-task panel](../../../results/validation/REPORT.md) at 2×, voting used 4.92 members on average and predicted a fold in 24.33 ms versus 13.03 ms for FLAML single. Test uncapped greedy voting too. |
| Retain holdout for the primary test | At 18 trials, three-fold CV fit the nominal 2× allowance on just 2/9 newer datasets. Test CV at 4× and distinguish refitting from averaging fold models. |

### What has already been checked

- FLAML already contains [portfolio mining](https://github.com/microsoft/FLAML/blob/5f950e814dcd1773e0fe0d4383c32da13586cdcd/flaml/default/greedy.py) and [nearest-neighbor configuration suggestions](https://github.com/microsoft/FLAML/blob/5f950e814dcd1773e0fe0d4383c32da13586cdcd/flaml/default/suggest.py). Its `starting_points="data"` path requests one suggestion per learner and can reorder families. Across the nine packaged RF, Extra Trees and LightGBM JSON files, 38 of 47 entries specify `n_estimators`. All 38 exceed the controlled maximum of 128. Nine omit it. Evaluate the native path separately in its own search space. Clipping those values would create a different baseline.
- A synthetic probe against the pinned version used 240 rows, ten features and nine trials for each task type. Supplying two starts per family with 6 and 12 trees produced two complete rounds in the requested order followed by three CFO proposals. Reproduce this as an integration test in Task 4. A second probe of the 24-point grid below dispatched all 24 points on each task type. The searcher can transform floating-point values slightly. For example, `max_features=0.6` reached the trial as `0.5999999999999999`. The probes tested scheduling only and measured no predictive advantage.
- [Sequential AutoML](https://github.com/microsoft/FLAML/blob/5f950e814dcd1773e0fe0d4383c32da13586cdcd/flaml/automl/automl.py) starts with the first active estimator before calling `_select_estimator`. [SearchState](https://github.com/microsoft/FLAML/blob/5f950e814dcd1773e0fe0d4383c32da13586cdcd/flaml/automl/state.py) can filter starts. [CFO](https://github.com/microsoft/FLAML/blob/5f950e814dcd1773e0fe0d4383c32da13586cdcd/flaml/tune/searcher/blendsearch.py) consumes per-learner queues. A dictionary of queues alone cannot enforce an arbitrary global ranking. Learn a **round-robin constrained** portfolio to preserve the benchmark schedule.

### Run-time flow

```text
Independent meta-training sources → fixed grid → three frozen lists
                                                      ↓ choose by task type
Outer training partition → FLAML preprocessing → initial queues → CFO trials
                                                ↓ shared inner predictions
                              best single ← greedy selection → retained prefix
                                       ↓ validation gate and full-data refits
                                         ready-to-predict estimator
Outer test partition ──────────────────→ scoring only after fit returns
```

## File and interface map

Paths below are relative to the repository root. Add `flaml_portfolio` alongside `flaml_ensemble`. The [old runner](../../../benchmarks/run.py) fingerprints Python files under `flaml_ensemble`. Leave those files intact and register both packages in `pyproject.toml`. Reuse [ValidationMetric](../../../flaml_ensemble/_capture.py), [SelectionResult](../../../flaml_ensemble/selection.py) and [WeightedVote](../../../flaml_ensemble/voting.py). The existing [adapter](../../../flaml_ensemble/automl.py) combines capture, Azure selection and refitting inside `_search`. Calling it and selecting again would double-charge the new method.

| New files | Single responsibility |
|---|---|
| `flaml_portfolio/portfolio.py` | Immutable portfolio, domain checks, stable identities and conversion to FLAML starts |
| `flaml_portfolio/selection.py` | Pure greedy selection over cached validation predictions |
| `flaml_portfolio/_search.py` | Version-checked FLAML hooks, candidate collection and refit access |
| `flaml_portfolio/automl.py`, `flaml_portfolio/__init__.py` | Public estimator, input checks, fitted state and inference |
| `benchmarks/portfolio_data.py`, `benchmarks/portfolio_build.py` | Dataset audit, offline evaluations, ordered portfolio and provenance |
| `benchmarks/portfolio_run.py`, `benchmarks/portfolio_report.py` | Paired execution, time accounts, resume, audits and analysis |
| `benchmarks/PORTFOLIO_PROTOCOL.md`, `benchmarks/portfolio/` | Frozen design, source manifests, ordered configurations and digests |
| `results/portfolio/` | New run records and reports only. Keep intermediate caches under `.cache/portfolio/`. |

The proposed API loads a local artifact explicitly. It performs no network access at fit or prediction time.

```python
from flaml_portfolio import PortfolioAutoML, load_portfolio

model = PortfolioAutoML(
    portfolio=load_portfolio("benchmarks/portfolio/v1.json"),
    prefix_size=3,
    iterations=15,
    max_candidates=50,
    max_members=3,
)
model.fit(X_train, y_train, task="classification", metric="roc_auc",
          max_iter=30, seed=42, eval_method="holdout")
probabilities = model.predict_proba(X_test)
```

`PortfolioAutoML.fit(X_train, y_train, *, task, metric="auto", max_iter=30, time_budget=-1, seed=42, eval_method="holdout", n_splits=3, sample_weight=None) -> "PortfolioAutoML"` returns the fitted instance. Use a forward reference for the return annotation on Python 3.10. A positive `time_budget` is a soft end-to-end target in seconds. `-1` selects a fixed trial count. The benchmark supplies its own time account instead of also setting that parameter. Expose `predict(X)`, `predict_proba(X)` for classification, `automl_`, `classes_`, `members_`, `trajectory_`, `selection_positions_`, `single_score_`, `vote_score_`, `chosen_strategy_`, `fallback_reason_`, `trial_log_` and `timings_`. Prediction never refits.

## Delivery sequence

Tasks 1 and 2 are independent. Task 3 can freeze the dataset manifest once Task 1 is ready. Its actual trial collection uses the hook from Task 4. Task 5 joins the runtime pieces. Task 6 requires the frozen artifact. Complete Task 7 before considering a fork. Keep each milestone in a local commit using `git add -- <listed paths>` and `git commit --only -m "<message>" -- <same paths>`. Use the same named test target for the failing and passing steps, from the repository root.

### Task 1 — Define the artifact and starting queues

**Files** — Create `flaml_portfolio/{__init__,portfolio}.py` and `tests/test_portfolio.py`. Modify `pyproject.toml`.

**Interface** — `load_portfolio(path: str | Path) -> Portfolio` and `Portfolio.starts(kind: str, prefix_size: int) -> dict[str, list[dict]]`. The three keys for `kind` are `binary`, `multiclass` and `regression`. Store each ordered sequence as an immutable tuple of `Point(learner, params_json)`. Return fresh dictionaries to FLAML.

- [x] Write `test_starts_round_trip` using a valid 15-point list and request its six-point prefix. Mutate the returned config and check that reload and a second call return the original order and values. Add `test_rejects_bad_artifact` for tampering, duplicate keys, non-finite numbers, unknown families, missing parameters and an unbalanced cycle.
- [x] Run `python -m pytest -q tests/test_portfolio.py`. Confirm the new import fails.
- [x] Implement schema version 1 with `flaml_version`, `source_manifest_sha256`, `grid_sha256`, `builder_revision`, `seed`, `by_kind` and `sha256` over canonical sorted-key JSON excluding the digest itself. Convert NumPy scalars to native values and forbid NaN. Include the learner in the configuration digest. Require complete cycles in RF → Extra Trees → LightGBM order. The published v1 artifact contains exactly 15 points per problem type. Test fixtures can construct smaller lists in memory. Permit a prefix of zero only for the no-portfolio diagnostic, where the adapter omits `starting_points`. Reject unknown versions and invalid prefixes before starting a search.
- [x] Rerun the file and verify both tests pass. Verify the wheel includes both importable packages in a clean environment. Leave generated build files untracked.
- [x] Commit `Define versioned tree portfolios and validated FLAML start queues`.

### Task 2 — Implement the independent greedy selector

**Files** — Create `flaml_portfolio/selection.py` and `tests/test_portfolio_selection.py`.

**Interface** — `select_greedy(predictions: np.ndarray, score: Callable, *, maximize: bool, iterations: int, max_members: int | None, classification: bool) -> SelectionResult`. Input order is the stable candidate order from Task 4. Indices always refer to that input.

- [x] Write `test_earliest_best_prefix` with this exact regression fixture.

```python
p = np.array([[0., 0.], [3., 3.]])
s = select_greedy(p, lambda v: np.sqrt(np.mean((v - 1.) ** 2)),
                  maximize=False, iterations=4, max_members=2, classification=False)
assert s.trajectory == (0, 1, 0, 0)
assert s.best_size == 3 and s.score == 0
assert s.indices == (0, 1)
np.testing.assert_allclose(s.weights, [2 / 3, 1 / 3])
```

- [x] Add `test_selector_contract` against an independent slow enumeration. Cover maximization and minimization, equal candidates, cap one, one valid model, all invalid, missing probability mass, repeated picks, strict prefix retention and a later improvement after a plateau. Verify the winner alone is always feasible.
- [x] Run `python -m pytest -q tests/test_portfolio_selection.py` and confirm failure before implementation.
- [x] Start with the best valid individual. At position `k+1` evaluate `(running_sum + prediction[i]) / (k+1)` for every eligible index. Normalize classification rows. After reaching the unique-member cap, continue testing existing members. Prefer an existing member on ties, then better individual score, then input order. Use `np.isclose(rtol=1e-14, atol=1e-15)` for numerical ties. Track the earliest strictly best prefix, including position one. Return counts divided by prefix length in first-appearance order. Evaluate each CV fold separately through `ValidationMetric.score`.
- [x] Rerun the new tests and `python -m pytest -q tests/test_selection.py tests/test_voting.py`. Require agreement with the reference and unchanged Azure behavior.
- [x] Commit `Add single-start greedy selection with a distinct-member cap`.

### Task 3 — Freeze independent meta-training data and the candidate grid

**Files** — Create `benchmarks/portfolio_data.py`, `benchmarks/portfolio/{sources,grid}.json` and `tests/test_portfolio_data.py`.

**Interface** — `audit_sources(records, reserved) -> list[dict]` and `grid(kind: str) -> tuple[Point, ...]`. Read both existing manifests and the [51-task screening table](../../../research/automl/overlap.csv).

- [x] Write `test_rejects_related_sources` for an exact ID, a checksum match, changed IDs with the same origin, an alias, a projection with repeated rows and unknown provenance. Write `test_grid_is_complete` asserting 24 unique configurations per task type, eight per family, all tree counts within 4–128.
- [x] Run `python -m pytest -q tests/test_portfolio_data.py` and confirm the audit and grid are missing.
- [x] Reserve all 29 local datasets, known variants and the entire TabArena v0.1 panel. Screen the other 75 AMLB tasks in ascending task ID order. Start with dense IID datasets of 500–100,000 rows, at least five examples per class and usable official folds 0–2. Check original source citations, aliases, data hashes, feature projections and task suitability. Quarantine uncertain origins. Keep an exclusion log. Use at most ten and at least five independent sources per problem type. If a type falls short, expand the source search to other OpenML tasks under the same rules before scoring. A hand-set grid can exercise integration while data collection continues.
- [x] Freeze IDs, original source families, OpenML versions, targets, ignored fields, split and data checksums, license, sizes and screening decisions. Never choose a source by its model results. Rebuild the overlap audit before locking the manifest.
- [x] Cross `n_estimators ∈ {4, 12, 32, 64}` with the two profiles below. Add `criterion="gini"` to classification forests only. For LightGBM fix `log_max_bin=8`, `colsample_bytree=1.0`, `reg_alpha=0.0009765625` and `reg_lambda=1.0`. These are proposed grid values. CFO still searches the common 4–128 domain.

| Family | Profile A | Profile B |
|---|---|---|
| RF and Extra Trees | `max_features=0.6, max_leaves=8` | `max_features=1.0, max_leaves=32` |
| LightGBM | `num_leaves=8, min_child_samples=20, learning_rate=0.1` | `num_leaves=32, min_child_samples=8, learning_rate=0.05` |

- [x] Rerun the tests. Run `python -m benchmarks.portfolio_data --audit` twice and check identical manifest digests, no unresolved accepted sources and no reserved origin in the selected set.
- [x] Commit `Freeze disjoint portfolio training sources and tree grid`.

### Task 4 — Capture real FLAML trials and build the ordered lists

**Files** — Create `flaml_portfolio/_search.py`, `benchmarks/portfolio_build.py` and `tests/test_portfolio_search.py`. Generate `benchmarks/portfolio/v1.json` and `results/portfolio/offline/{scores.csv,manifest.json}`.

**Interface** — `PortfolioSearch(AutoML)` provides `_log_trial(search_state, estimator)`, `_search()` and a per-instance `_select_estimator(estimator_list)` stop check. `learn_order(losses, costs, points, *, size=15) -> tuple[Point, ...]` consumes task-by-configuration matrices of finite mean losses and elapsed seconds.

- [x] Write `test_six_starts_then_cfo` using `make_classification(n_samples=240, n_features=10, n_informative=6, n_classes=k, random_state=8)` for `k=2,3` and `make_regression(n_samples=240, n_features=10, random_state=8)` with `seed=42`, `max_iter=9` and `hpo_method="cfo"`. Assert the first six dispatched tree counts are `[6, 6, 6, 12, 12, 12]` and the next three events follow queue exhaustion. Use complete starts with eight leaves, forest `max_features=0.6` and LightGBM profile A except `min_child_samples=8`.
- [x] Add `test_capture_invariants` for a rejected or skipped start, incomplete folds, shuffled indices, mismatched sample weights, an invalid prediction, repeated effective configurations and a non-winning trial. Add `test_complementary_rank` where two equally ranked candidates help different tasks. Ensure the second choice improves coverage and the order is deterministic under input permutation.
- [x] Run `python -m pytest -q tests/test_portfolio_search.py` and confirm the missing interfaces fail.
- [x] Use `log_type="all"` and a fresh `ValidationMetric` for each fit. Deep-copy each family queue. Verify compatibility against the pinned learner domains after applying `custom_hp`. Compare the prepared `SearchState.init_config` with the intended queue before searching. Record queue position, original request, actual trial config before effective iteration adjustment, sanitized effective config, learner, loss, trial ID and elapsed time. In `_update_search_state(self, search_state, result, time_used)` deep-copy `result["config"]` before calling `super()`. FLAML mutates that dictionary when updating effective iteration counts. In `_log_trial` extract the effective configuration with `AutoMLState.sanitize`. Match queue requests with exact keys and discrete parameters and `rtol=1e-12, atol=1e-15` for continuous values. Use the actual effective values without rounding for identity and refit. Test `0.6` versus `0.5999999999999999` and a genuine mismatch of `0.6` versus `0.5`. Invalidate a dropped or reordered start. Log an unconsumed suffix separately if time runs out.
- [x] On each completed trial call `finish_trial` once. Preserve all scalar audit rows. For the live prediction pool deduplicate by learner and effective config, retaining the best finite loss and earliest tied trial. Keep the best 50 unique candidates ordered by loss and trial ID. Bound persistent prediction storage to the pool plus one incoming trial. Include temporary selection arrays in the memory measurement. Verify that the best candidate agrees with the native winner. Clear pending data on failure. Never retain all fitted learners.
- [x] Offline, run the 24 explicit grid points in balanced queues with `max_iter=24` and no adaptive tail on the training partitions of official folds 0, 1 and 2, using seed 701. Use only internal holdout scores. Record every cost and effective configuration, including failures. Recheck all requested IDs. Record trial-level invalid losses as failures. A failed configuration becomes ineligible across the whole problem type. Abort on an incomplete or misidentified queue. Require five eligible points per family and at least one with at most 12 trees per family.
- [x] Average the three losses per dataset and configuration, rank within each dataset with averaged ties, and learn one list per task type. For each of 15 slots restrict to the next family in the cycle. In slots 1–3 also require at most 12 trees. Choose the unused point minimizing `mean_task(min(best_rank_so_far, candidate_rank))`. Initialize every best rank to infinity and update it elementwise after each selection. Break ties by lower median fit time then canonical configuration ID. Persist the ordered IDs and rationale for each slot. Keep offline costs separate.
- [x] Rerun the tests. Run `python -m benchmarks.portfolio_build --manifest benchmarks/portfolio/sources.json` and rebuild from the saved observations. Require identical bytes and digests, 15 points per list and three distinct families in every cycle. At 30 datasets this stage costs 90 searches and 2,160 planned trial evaluations.
- [x] Record FLAML initialization, offline learning and frozen outputs in commits `d3d5c35`, `259140d` and `9c778fa`.

### Task 5 — Return a complete predictor within a soft budget

**Files** — Create `flaml_portfolio/automl.py` and `tests/test_portfolio_automl.py`. Extend `flaml_portfolio/_search.py` and `flaml_portfolio/__init__.py`.

**Interface** — Implement the public class above, `PortfolioSearch._search(self) -> None` and `should_stop(elapsed: float, completed: int, minimum: int, target: float, reserve: float) -> bool`. Keep the estimator independent of the benchmark package.

- [x] Write `test_predictor_end_to_end` on binary string labels, multiclass with shuffled class columns, regression, missing features, nonuniform weights and three-fold CV. Compare with manual weighted predictions, verify probability sums, label decoding, pickle round-trip, a second fit and no fitting during prediction.
- [x] Write `test_failure_and_budget` with a fake clock and refit counters. Assert one refit per distinct configuration, reuse of the winning configuration, single-model fallback on ties or failed extra refit, explicit failure with no valid winner, all temporary matrices released and exact accounting of an overrun. Require a clear error for unsupported metrics, non-finite targets, too few examples per class and incompatible FLAML settings.
- [x] Run `python -m pytest -q tests/test_portfolio_automl.py` and verify the missing class fails.
- [x] Validate `2 <= max_iter`, `prefix_size <= max_iter`, positive integer iteration and candidate limits and `1 <= max_members <= max_candidates` or `None`. Allow a short time budget to end a prefix early and report dispatched and completed counts. Keep the fit signature closed to arbitrary user-supplied starting points and overrides of pinned settings. Preserve the existing label and sample-weight checks. A failed second fit must not expose stale fitted state.
- [x] Call the native `AutoML._search` exactly once. Before FLAML releases its training state, run Task 2 on the valid pool. Keep `SelectionResult.trajectory` as pool positions inside the selector and translate it to trial IDs before releasing the pool. Store each active member’s effective configuration, learner, trial ID, count and weight. Keep the single winner unless the vote improves its internal validation metric beyond numerical tolerance. For every other distinct selected configuration call `_state._train_with_config(learner, config, data_size_full, is_retrain=True)` once. Construct `WeightedVote` with encoded classes. Transform raw inputs once via FLAML and decode using the original label transformer. Use native prediction directly on fallback.
- [x] Abort on alignment errors, invalid artifacts or missing winners. On an extra-model training failure caused by memory exhaustion or an estimator fit error, discard the partial vote, retain the native winner and log the cause. Propagate unexpected exceptions. Never silently renormalize an incomplete vote. Clear predictions, fold buffers and training references in a `finally` block. Store configuration metadata and weights, with no validation rows in logs.
- [x] Apply the soft stop between completed trials via the search instance. Pass an immutable budget policy into the search. With `time_budget=-1` and no benchmark policy, run to `max_iter`. Disable FLAML's own trial deadline in this mode. After the minimum, stop when `elapsed + 0.5 × elapsed / completed + reserve >= target`. For standalone positive budgets use a minimum of two trials and an initial reserve of two mean trial times. For benchmark runs use Task 6's pilot and recent history. Charge the native winner refit, selection and extra refits even on fallback. Record non-overlapping phases with `perf_counter` and total elapsed fit time. Time the end of `_search_sequential` separately from the end of the parent `_search`, which includes native retraining.
- [x] Repeat the tests and run `python -m pytest -q`. Check the original adapter still passes its existing tests. Commit `Fit and serve a budgeted FLAML portfolio vote`.

### Task 6 — Freeze the experiment and implement the paired runner

**Files** — Create `benchmarks/PORTFOLIO_PROTOCOL.md`, `benchmarks/portfolio_run.py` and `tests/test_portfolio_run.py`. Store new runs beneath `results/portfolio/main/` and optional studies beneath `results/portfolio/diagnostics/`.

**Interface** — `run_block(task_id, method, level, *, cases, cache, output) -> dict`. Methods are `single`, `stack`, `vote` and `hybrid`. Identify every fit by panel, method, task, level, fold, seed, data fingerprint, code digest, environment digest and portfolio digest.

- [x] Write `test_pairing_and_resume` to detect a changed artifact, mismatched fold, corrupt record, wrong case order, cross-budget reuse and duplicate key. Write `test_training_isolation` proving that permuting outer labels leaves the configuration and decision traces unchanged under a fixed fake clock. Test an overrun and verify that changing prior **scores** cannot change the next allowance.
- [x] Run `python -m pytest -q tests/test_portfolio_run.py` and confirm failure before adding the runner.
- [x] Charge the entire fit. Call the existing [timed control](../../../benchmarks/timed.py) for the first three arms in isolated workers, using the corresponding original or validation initializer and limits. Implement the hybrid stop on its own instance. Reuse `allowance` and `reserve("vote", ...)` for the hybrid with its **own** last five timing records, the same vote pilot for a cold start and the same half-trial rule. Do not wrap the hybrid in the controls' class-level patch. Pass only durations, trial counts and cost estimates to timing functions.
- [x] Rebuild each estimator from scratch. Rotate method order across tasks. Match the official fold and seed order from `timed.CASES`. Keep data loading, warmup and test inference outside fit. Log split fingerprints, validation scores, trial counts by phase, accepted and skipped starts, distinct members, weights, fallback status, timings, peak memory and test scores. Measure first and repeated prediction separately on the same full test batch. Persist atomic checkpoints and resume only an identical prefix of the expected cases.
- [x] Freeze the artifact, source hashes and thresholds below before any outer scoring. Run `python -m benchmarks.portfolio_run --matrix smoke --workers 1` for synthetic dry runs and one training-only pilot per problem type with seed 701. Confirm each method receives the same allowance and diagnostics cannot enter the primary result folder. Rerun the file and commit `Freeze the four-method portfolio benchmark and timing checks`.

#### Prespecified main matrix

| Panel | Tasks | Budget levels | Fits per method | Fits for four methods | Nominal fit seconds per method |
|---|---:|---|---:|---:|---:|
| Original | 20 | Original matched-time allowance | 600 | 2,400 | 1,152 |
| Later panel | 9 | 1×, **2× primary**, 4× | 810 | 3,240 | 2,247 |
| Total | 29 | Separate fresh searches | 1,410 | **5,640** | 3,399 |

Use repeat 0 and sample 0, folds 0–9 and search seeds 42, 137 and 2026. Preserve 18–150 trials on the original panel and 9–300 on the later one. Allow 4–128 trees by using `tune.lograndint(4, 129)`. The primary cell is 9 × 10 × 3 × 4 = 1,080 fits at 2×. The main matrix allocates 13,596 cumulative fit seconds across four methods. Four perfectly utilized workers would take about 57 minutes before overhead. This excludes portfolio generation, diagnostics and confirmation. A 1.5× supplement adds 1,080 fits if run. Keep both panels separate in every headline result.

### Task 7 — Audit, compare and decide whether to proceed upstream

**Files** — Create `benchmarks/portfolio_report.py` and `tests/test_portfolio_report.py`. Generate `results/portfolio/main/{runs.json,paired.csv,summary.json,REPORT.md}`. Link the completed report from `README.md`.

**Interface** — `audit_run(raw: dict) -> None` and `summarize_pairs(rows, *, seed=701, draws=10000) -> dict`. Use the same digest and identity fields as Task 6. Keep the existing report modules untouched.

- [x] Write `test_reporting_contract` using hand-computed AUC, log loss and RMSE examples. Test inverted metric direction, ties, equal dataset weights, zero reference loss, missing methods, fallback counts, timing reconstruction and mismatched weight totals. Assert that replicating seeds cannot manufacture more independent datasets.
- [x] Run `python -m pytest -q tests/test_portfolio_report.py` and verify it fails before implementation.
- [x] Implement the analysis and gates below. Check hashes, finite predictions, distinct members, selection counts, vote weights, actual learner families, timing bounds and full fit coverage. Persist errors with their case IDs. Report observed complete pairs and a separate AMLB-style sensitivity using training class priors or training means for failures. A fallback to a valid single model remains an observed result.
- [x] Rerun the file, the entire test suite and `ruff check flaml_portfolio benchmarks/portfolio_*.py tests/test_portfolio*.py`. Run `python -m benchmarks.portfolio_run --matrix main --workers 4` followed by `python -m benchmarks.portfolio_report --matrix main`. Require 5,640 case records including failures. Rebuild summaries from raw records and compare digests. Commit `Report matched-time tree portfolio results and robustness checks`.

#### Primary decision rule

1. **Main question.** Compare hybrid against the existing independent raw Azure-style vote on the nine later tasks at 2×. Compare both against independent FLAML single and stack. Show the hybrid's own single winner only as a diagnostic. Report sensitivity to the existing automatic validation gate.
2. **Pairing.** Average seeds within each fold, then the ten folds per task. Use absolute tolerance 1e-10 for raw ties. Report mean ranks with shared ties, task wins/ties/losses and per-seed sensitivity. Measure paired AUC difference or relative loss reduction `1 − hybrid / reference`. For zero reference loss, report absolute differences and treat any positive loss as a deterioration. Never average raw AUC, log loss and RMSE.
3. **Practical impact.** Proposed pre-run margins are 0.001 absolute AUC and 1% relative loss. Report improvements beyond the margin, equivalent scores and deteriorations. Repeat at 0.005 and 5%. Report paired dataset bootstrap intervals for the net proportion of practical wins minus losses, resampling tasks within metric and panel, preserving each task's complete block. Use 10,000 draws and 2.5/97.5 percentiles. Nine datasets provide limited precision.
4. **Resource checks.** Target at most 5% spread across methods per dataset and 2% overall per panel and budget. Show all cases, matched subsets and the pairwise primary comparison if stacking overruns. Report per-task fold-batch latency ratios, median and 90th percentile, model size and peak RAM. Inspect the published car extremes and PhishingWebsites duplicates without removing them from the main table.
5. **Go to confirmation only if** the primary pair meets both timing thresholds, has no missing fits, records more practical wins than losses against both vote and single, and has median warm latency no higher than vote. Require a positive net practical win count against vote at two or more individual seeds. A tie or inconsistent result calls for a qualified report. Do not tune against these 29 tasks. These proposed engineering thresholds do not establish statistical significance.

## Controlled follow-ups and contribution boundary

Follow-ups A and B are complete. The [fixed-trial ablation](../../../results/ablation/README.md) compares all three prefixes at both trial counts and replays six selectors per search. The [protocol](../../../benchmarks/ABLATION_PROTOCOL.md) records the analysis before scoring. Follow-ups C through E remain separate.

| Order | Separate comparison | Fixed conditions and reporting |
|---|---|---|
| A | Standard CFO vs portfolio alone vs prefix of three followed by CFO | At exactly 15 completed trials, use the same greedy selector and common families. The portfolio-only arm exhausts 15 explicit starts. Report actual time separately. Repeat with a 15-point warm start at 30 trials against a 3-point warm start and plain CFO. |
| B | Azure selection vs single-start greedy, uncapped vs three members, 15 vs 40 positions | Replay identical inner predictions in memory. Document duplicate handling. Charge final refits separately for each reported outer score. Replay can explain selection effects. Only independent full runs establish a time advantage. |
| C | Holdout vs three-fold CV at 4×, then full refit vs averaging fold models | For an identical CV selection, train and retain only selected fold predictors by replaying the recorded training indices if FLAML has released them. Verify replay predictions and charge the extra work. Label this a replay-cost comparison. A native fold-retention implementation would need separate timing. |
| D | Native FLAML `starting_points="data"`, static FLAML, optional AutoGluon tree-only system | Use separate, common longer budgets and report the full search spaces, effective starts, coverage and hardware. For AutoGluon explicitly allow only tree learners and verify fitted types. This custom control differs from published GPU and neural presets. |
| E | Independent confirmation | Screen at most 45 remaining TabArena datasets for shared sources and meta-training overlap. Freeze eligibility, protocols and the artifact before scoring. Report grouped and temporal problems separately if ever supported. |

If confirmation supports a useful gain, prepare a narrow upstream design exposing an opt-in selector over validation predictions and supported trial callbacks. Keep the portfolio builder, benchmark orchestration and third-party data outside FLAML core. Preserve the default single and stacking paths. If most gains come from starting points, document that result and prefer the existing FLAML interface over extra public API. If gains come from cheaper scoring, require numerical and trajectory parity before proposing a performance patch.
