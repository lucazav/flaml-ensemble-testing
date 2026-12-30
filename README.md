# Caruana voting for FLAML 3.1.0

`CaruanaAutoML` trains a FLAML search once, saves held-out predictions from the trials and combines selected models by weighted voting. It supports binary classification, multiclass classification and single-output regression. The selector follows the public Azure AutoML tabular runtime. Training and inference run locally.

- [Independent validation on 60 new datasets](results/independent/REPORT.md) compares nine procedures at four time budgets and three trial caps. At matched 2× time, the standard-start Caruana vote had 36 practical wins, 17 ties and 7 losses versus the FLAML single winner. The comparison with stacking was inconclusive. [Explore pairs offline](results/independent/explore.html) or [inspect the full tables](results/independent/TABLES.md).
- [Decision guide and training-only pilot](docs/decision-guide.md) shows when to try a single model, native stacking or a Caruana vote with zero, three or six supplied starts. The [exploratory replay](results/advisor/REPLAY.md) checks a simple rule on saved predictions. The [pilot](benchmarks/advisor.py) compares independent fits on your training folds and can filter by measured latency.
- [Six warm starts](results/expanded_portfolio/README.md) tests two configurations per family against the cost-constrained three-start portfolio and CFO. All arms use the original Caruana vote. At matched fit times, the six-start extension helped some tasks and gave mixed results across the primary panel.
- [Cost-constrained warm starts](results/cost_portfolio/README.md) compares a cheaper three-point portfolio with the current portfolio and standard CFO. All three use the original Caruana vote. The study covers 4,230 matched-allowance fits on the same 29 OpenML tasks.
- [Fixed-trial ablation](results/ablation/README.md) isolates the portfolio and the selector on all 29 tasks. Three learned starts improved 27 tasks at 15 trials and 25 at 30, at about four times the aggregate search cost. The capped greedy selector had no practical main-effect wins. See the [interactive chart](results/ablation/effects.html) or the [task-level tables](results/ablation/TASKS.md).
- [Four-method benchmark](results/portfolio/main/REPORT.md) compares 5,640 fresh fits on the same 29 OpenML tasks. The [tree portfolio](#train-a-tree-portfolio) adds learned starting points, adaptive search and a small weighted vote. See [scores and timings by dataset](results/portfolio/main/TASKS.md) and the [implementation plan](docs/superpowers/plans/2026-12-29-flaml-tree-portfolio.md).
- [Tabular AutoML research](research/automl/README.md) compares current approaches, reanalyzes historical AMLB results for the same 29 tasks and measures validation costs before proposing a fourth method. The [full-paper review](research/automl/PAPERS.md) checks dataset overlap with TabRepo and TabArena.
- [External validation](results/validation/REPORT.md) compares the three procedures on nine new OpenML tasks with up to 53,940 rows. [Compare all budgets](results/validation/TABLES.md) or open the [interactive seed comparison](results/validation/explore.html) locally.
- [Matched-time study](results/multiseed/REPORT.md) and [seed and timing tables](results/multiseed/TABLES.md) compare three training procedures on 20 datasets and three search seeds.
- [Original 15-trial report](results/REPORT.md) and [per-task scores](results/TABLES.md) compare standard FLAML, FLAML stacking, weighted voting and a validation-based choice on 20 OpenML tasks.
- [Implementation plan](IMPLEMENTATION_PLAN.md) records the primary comparison and a separate 12-task extension.
- [FLAML and Azure comparison](comparison.md) links to the upstream implementations and examples of generated Azure code.

## Install from this checkout

Use Git and Python 3.12 to reproduce the experiment. The package pins Microsoft's [FLAML v3.1.0 commit](https://github.com/microsoft/FLAML/tree/5f950e814dcd1773e0fe0d4383c32da13586cdcd) because availability on package indexes varies.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -c benchmark-constraints.txt -e '.[benchmark,test]'
python -m pytest -q
```

For inference and training alone, use `python -m pip install -e .`. The Azure runtime is optional and used only by the parity diagnostic.

## Train a tree portfolio

**Keep the existing Azure-style vote as the reference for now.** The hybrid missed the prespecified confirmation rule on the nine later tasks at 2×. The median across tasks of each task's median paired warm prediction time ratio was 0.81 for hybrid versus vote. Total hybrid training time was 21% higher. Among the seven tasks with comparable training times, it had three practical wins and three losses. Only one of the three search seeds produced a positive balance on the full panel.

| Panel and allowance | Hybrid vs Azure-style vote, W/T/L | Hybrid extra fit time | Tasks within 5% for the pair | W/T/L on those tasks |
|---|---:|---:|---:|---:|
| Original | 8/6/6 | 2.38% | 18/20 | 6/6/6 |
| Later 1× | 8/0/1 | 90.67% | 3/9 | 2/0/1 |
| Later 2×, primary | 3/2/4 | 21.26% | 7/9 | 3/1/3 |
| Later 4× | 1/1/7 | 2.76% | 8/9 | 1/1/6 |

Wins, ties and losses use 0.001 absolute ROC AUC or 1% relative loss as the practical margin. Each task contributes once after averaging the three seeds within each of ten official folds. The pairwise subset ignores timing differences in the other two arms. At 1× the hybrid stopped at the nine-trial minimum in 214 of 270 fits. Search alone exceeded the nominal allowance in 125 fits. Its eight wins came at a substantially higher training cost.

The hybrid's deployed predictor beat its **own** single winner on seven of the nine primary tasks with two practical ties. It kept the single winner in 28 of 270 fits. Its independent search completed a median of 13 trials versus 34 for the Azure-style vote. The [fixed-trial follow-up](results/ablation/README.md) separates initialization and selection by replaying the selectors on the same validation predictions. Its results support learned starts when the number of trials is the limiting resource.

### Example

The experimental `PortfolioAutoML` estimator loads [three lists of starting points](benchmarks/portfolio/v1.json) from this checkout. Training and prediction work offline. For example, try binary classification on a held-out split.

```python
from sklearn.datasets import load_breast_cancer
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

from flaml_portfolio import PortfolioAutoML, load_portfolio

X, y = load_breast_cancer(return_X_y=True, as_frame=True)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, stratify=y, test_size=0.2, random_state=42
)
model = PortfolioAutoML(
    portfolio=load_portfolio("benchmarks/portfolio/v1.json"),
).fit(X_train, y_train, task="classification", max_iter=30, seed=42)
print(model.chosen_strategy_, model.fallback_reason_, model.timings_)
print(roc_auc_score(y_test, model.predict_proba(X_test)[:, 1]))
```

The default prefix spends three trials on random forest, Extra Trees and LightGBM, in that order. FLAML continues with CFO within each family, keeping the round-robin schedule. The selector ranks up to 50 distinct configurations using the same validation rows. It starts with the strongest individual and makes 15 picks in total, allowing repeats and at most three distinct members. Counts in the earliest best prefix determine voting weights. A validation tie keeps FLAML's full-data winner. If an extra fit fails due to memory or a supported estimator error, the entire vote is discarded and the reason is recorded.

| Option | Behavior |
|---|---|
| `task` | `"classification"` selects binary ROC AUC or multiclass log loss by class count. `"regression"` uses RMSE. The estimator accepts dense NumPy arrays and pandas data frames, one target per row and optional sample weights. |
| `eval_method` | `"holdout"` uses 20% internal validation. `"cv"` averages fold scores with `n_splits=3` by default. Both modes refit selected configurations on all training rows. |
| `prefix_size` | Use a multiple of three from 0 to 15. Zero omits learned starts. A full prefix of 15 at `max_iter=15` leaves no CFO trials. |
| `time_budget` | `-1` runs to the trial limit. A positive target in seconds covers the full fit. At least two trials run. A trial or refit may exceed the target. Check `timings_["overrun_seconds"]` and `skipped_starts_`. |
| `iterations`, `max_members` | Greedy positions are independent of search length. Use `max_members=None` to remove the distinct-member cap. |

`trial_log_` records requested, dispatched and effective configurations. `trajectory_` contains trial IDs, `selection_positions_` identifies the retained prefix and `members_` describes the deployed predictor. `single_score_` and `vote_score_` are internal validation scores. Use an untouched test set to compare methods. The [development manifest](benchmarks/portfolio/sources.json) identifies the 15 datasets used to learn the starting points. Exclude these and related sources from independent evaluations.

### Reproduce the portfolio experiment

The [source audit](benchmarks/portfolio/SOURCES.md) describes the exclusions. The [benchmark protocol](benchmarks/PORTFOLIO_PROTOCOL.md) defines the four arms, pairing, timing controller and decision thresholds. To reconstruct the distributed artifact from the [saved development scores](results/portfolio/offline/scores.csv) without rerunning training, use a separate output file.

```sh
python -m benchmarks.portfolio_build --replay --artifact .cache/portfolio/replay.json
cmp benchmarks/portfolio/v1.json .cache/portfolio/replay.json
```

For a fresh offline build, run `python -m benchmarks.portfolio_data --audit` and `python -m benchmarks.portfolio_build --output .cache/portfolio/rebuild --artifact .cache/portfolio/rebuild/v1.json`. This evaluates 24 configurations on the training rows of each of three official folds per development dataset. Equal objectives are resolved by measured training cost and then by configuration ID. A new measurement can change the order. The main runner checks the frozen artifact and provenance before scoring.

To regenerate the tables from the committed fit records, run `python -m benchmarks.portfolio_report --matrix main`. A separate full rerun uses the frozen portfolio and regenerates all four methods. Keep new timings in their own directory.

```sh
python -m benchmarks.portfolio_run --matrix smoke --workers 1 \
    --portfolio benchmarks/portfolio/v1.json \
    --checkpoints .cache/portfolio/pilot/checkpoints --output .cache/portfolio/pilot/results
python -m benchmarks.portfolio_run --matrix main --workers 4 \
    --checkpoints .cache/portfolio/fresh/checkpoints --output .cache/portfolio/fresh/results
python -m benchmarks.portfolio_report --matrix main --input .cache/portfolio/fresh/results/runs.json
```

The benchmark uses Linux process RSS sampling and file locks. The run used four single-threaded workers with a four-CPU quota and a 16 GiB memory limit on an AMD EPYC 9V45 host. Repeating the runner command with identical settings resumes completed cases. Timed runs can change the number of trials, predictions and scores across machines. The report can be regenerated deterministically from the same raw records.

## Train once and compare predictions

```python
from sklearn.datasets import load_breast_cancer
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

from flaml_ensemble import CaruanaAutoML

X, y = load_breast_cancer(return_X_y=True, as_frame=True)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, stratify=y, test_size=0.2, random_state=42
)
model = CaruanaAutoML(strategy="auto").fit(
    X_train, y_train, task="classification", metric="roc_auc",
    max_iter=15, eval_method="holdout", split_ratio=0.2, seed=42,
)
print(model.chosen_strategy_, model.single_score_, model.vote_score_)
for member in model.members_:
    print(member["trial_id"], member["learner"], member["count"], member["weight"])

for strategy in ("single", "vote", "auto"):
    proba = model.predict_proba(X_test, strategy=strategy)
    print(strategy, roc_auc_score(y_test, proba[:, 1]))
```

For regression with out-of-fold predictions, use the same API.

```python
from sklearn.datasets import load_diabetes
from sklearn.metrics import root_mean_squared_error
from sklearn.model_selection import train_test_split

from flaml_ensemble import CaruanaAutoML

X, y = load_diabetes(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=42)
model = CaruanaAutoML().fit(
    X_train, y_train, task="regression", metric="rmse", eval_method="cv", n_splits=5
)
print(root_mean_squared_error(y_test, model.predict(X_test)))
```

### How to choose a prediction

| Strategy | Behavior |
|---|---|
| `"vote"` (default) | Return the selected weighted vote even if its validation score trails the single winner. |
| `"single"` | Return the FLAML winner from the same search. The underlying fitted search is available as `model.automl_`. |
| `"auto"` | Use the vote only if its validation score improves on the single winner. Numerical ties favor the single model. |

All three strategies fit both outputs. A prediction override never retrains. `chosen_strategy_` records the automatic decision regardless of the default strategy. The two scores use the metric's natural units. These are selection scores on the same inner data used for tuning. Assess generalization on untouched outer data.

## Implementation and scope

1. [The adapter](flaml_ensemble/automl.py) subclasses FLAML's `AutoML` for two private hooks, `_log_trial` and `_search`. [The validation metric](flaml_ensemble/_capture.py) observes fitted estimators before FLAML releases them. It uses FLAML's metric losses and checks fold alignment. FLAML still handles preprocessing, search, fitting, label encoding and retraining. A previously saved single winner cannot recover the other trials.
2. Keep the best 50 eligible trials by default. Several configurations of the same learner can enter. Invalid prediction shapes, non-finite values and invalid losses disqualify a trial. Classification needs probability estimates. The selector scores probability averages using the canonical class order. For label metrics, native search uses the model's own `predict` rule. In CV each fold contributes equally to the score.
3. [Caruana selection](flaml_ensemble/selection.py) initializes with up to five models within 5% of the best score, capped at half the budget rounded down with a minimum of one. It tries every addition with replacement, breaking ties by individual performance and then trial order. It retains the earliest strictly best prefix, including initialization. The default budget is `min(15, max_iter)`. Override it with `iterations` and the candidate cap with `max_candidates` in the constructor.
4. [Weighted voting](flaml_ensemble/voting.py) uses occurrence counts in that prefix divided by its length. It averages class probabilities or numeric predictions. A trial chosen 6 times in a 12-position prefix receives weight 0.5. Refit each distinct selected configuration once on all training rows and reuse FLAML's full-data winner when possible. This refit policy is specific to the adapter. The optional automatic decision is also local.
5. Inspect `trajectory_` for all zero-based trial IDs in selection order, `selection_positions_` for the retained prefix length, and `members_` for configurations, counts, weights and validation scores. The fitted object releases cached validation predictions. Prediction memory during search grows with the candidate cap, number of validation rows and class count.

Use dense tabular NumPy arrays or pandas frames with a one-dimensional target. Set `eval_method` to `"holdout"` or `"cv"` and supply at least two trials. The default learners are `rf`, `extra_tree` and `lgbm`. Binary classification defaults to `roc_auc`, multiclass to `log_loss`, and regression to `r2`.

| Task | Supported metrics |
|---|---|
| Classification | `log_loss`, `accuracy`, `macro_f1`, `micro_f1`, plus `roc_auc` and `ap` for binary targets |
| Regression | `rmse`, `mse`, `mae`, `r2` |

The bridge supports `estimator_list`, `n_splits`, `split_ratio`, `max_iter`, `time_budget`, `seed`, `n_jobs`, `sample_weight`, `learner_selector`, `verbose`, `log_file_name`, `starting_points`, `custom_hp`, `hpo_method` and `early_stop`. A positive time budget limits search. Selection and final fitting add time. Local sequential trials use a shared split, full-size samples, no class augmentation or label overlap, and full retraining. FLAML fits its common preprocessing on the input to `fit` before the inner split. Keep test rows outside this call. Distributed search, grouped or time-based splits, custom metrics and automatic feature engineering are outside this version's scope.

## Reproduce the external validation

The [protocol](benchmarks/VALIDATION_PROTOCOL.md) and [frozen dataset and timing specifications](benchmarks/validation_panel.json) define a separate test on nine OpenML tasks. The design crosses three independent methods, ten official folds, search seeds 42, 137 and 2026, and three budgets per task. The total is 2,430 fits. At each level the methods share the same target time per dataset summed over all 30 fold and seed combinations. The trial limits are 9 and 300. The middle budget (2×) is primary.

To recheck the published records without training or downloading data, run `python -m benchmarks.validation_report`. It audits the three `runs.json` files, matches the training sources and rebuilds the summaries, tables, [paired CSV](results/validation/paired.csv), [figure](results/validation/overview.svg) and offline HTML view. To run a new experiment in a separate directory, use the benchmark installation above and run the following from the repository root.

```sh
python -m benchmarks.validation_data --output .cache/repeat/data_checks.csv
python -m benchmarks.validation --runs .cache/repeat/checkpoints --output .cache/repeat
python -m benchmarks.validation_report --results .cache/repeat
```

The first command verifies suite membership, data hashes, training and test partitions, and counts repeated predictor vectors. The second uses four workers with one thread per model and resumes from matching checkpoints. The training targets sum to 6,741 seconds across workers. Machine load and speed affect how many trials can finish. Use a fresh checkpoint directory for a new measurement. The runner also accepts `--levels 2` to run only the primary level. The combined report needs all three levels.

The [exploratory midpoint](benchmarks/VALIDATION_SUPPLEMENT.md) adds a separate 810 fits after the short budget proved too tight for stacking. To audit all four sets of published records, use `python -m benchmarks.validation_report --midpoint`. For a new measurement, run the three commands above followed by the two below. The [midpoint tables](results/validation/1.5x/TABLES.md) and [midpoint pairs](results/validation/1.5x/paired.csv) remain separate from the three prespecified levels.

```sh
python -m benchmarks.validation_midpoint --runs .cache/repeat/checkpoints --output .cache/repeat/1.5x
python -m benchmarks.validation_report --midpoint --results .cache/repeat
```

## Reproduce the matched-time study

From the repository root, use the benchmark dependencies above. The [timing protocol](benchmarks/TIME_PROTOCOL.md) and [frozen budgets](benchmarks/time_budgets.json) define the comparison. Each method independently trains all 20 tasks on 10 official folds with 3 seeds. This entails 1,800 fits. The budget applies to the total of 30 fits per method and dataset, including selection, stacking and refitting. Each fit completes 18 to 150 trials. The runner uses four worker processes and limits model threads to one.

```sh
python -m benchmarks.data fetch
python -m benchmarks.timed
python -m benchmarks.timed_report
```

The runner checkpoints completed fits under `.cache/timed`. Restarting it resumes each block with its timing history. Use a fresh `--runs` directory to measure new fits. To keep the recorded experiment intact, use `--output .cache/new-study/runs.json` and pass `--results .cache/new-study` to the report command. Results include [one paired CSV row per task, fold and seed](results/multiseed/paired.csv), [full fit records](results/multiseed/runs.json) and a [machine-readable summary](results/multiseed/summary.json). The report command expects the full design and the exact training sources used to create the records.

To exercise just one fold and all three seeds on one dataset, use a separate smoke-test cache.

```sh
python -m benchmarks.timed --tasks 146818 --cases 3 --runs .cache/timing-smoke --output .cache/timing-smoke.json
```

## Reproduce the benchmark

Run from the repository root. The [manifest](benchmarks/manifest.json) pins task and dataset IDs, target columns, excluded columns, split URLs and checksums. The first run downloads the OpenML data. The runner validates cached inputs and resumes successful folds with matching configuration, data, sources and package versions. Use a new `--run-cache` path to measure fresh timings.

```sh
python -m benchmarks.data fetch
python -m benchmarks.run --workers 3
python -m benchmarks.run --workers 3 --control stacking
python -m benchmarks.report
```

For a quick check that keeps the full artifacts intact, run a single fold on three tasks.

```sh
python -m benchmarks.run --tasks 146818 359959 359935 --folds 0 --output .cache/smoke.json
```

Each JSON file includes settings, software versions, source digests, task fingerprints, errors, per-fold scores, timings, trial trajectories and member weights. The stacking control records the fitted meta-learner. Its baseline validation score belongs to the single winner before stacking. The report command audits the paired records, member frequencies, automatic choices and repeatability before rebuilding `results/TABLES.md` and `results/folds.svg`.

## Check selector parity with Microsoft's runtime

The optional [diagnostic](benchmarks/azure_parity.py) checks the SHA-256 digest of the official Azure wheel before executing selected methods from its `EnsembleSelector` class. It supplies the same predictions, folds and metric evaluator to both selectors. The Python version flag only selects a compatible wheel for download. There is no need to install the Azure SDK or provide credentials.

```sh
python -m pip download --only-binary=:all: --no-deps --python-version 3.11 \
  --index-url https://pypi.org/simple --dest .cache azureml-automl-runtime==1.62.0.post1
python -m benchmarks.azure_parity \
  --wheel .cache/azureml_automl_runtime-1.62.0.post1-py3-none-any.whl \
  --output results/azure-parity.json
```

The check isolates selection. Azure's model training, metric implementation, deployment and managed job scheduling are outside this experiment. No Microsoft source files are redistributed here.

## Earlier stacking investigation

Run `python verify_stacking.py` for the 12 synthetic checks behind [microsoft/FLAML#1786](https://github.com/microsoft/FLAML/issues/1786). Compare `winner`, `supplied` and `fitted` in the output to identify the search winner and the supplied and fitted meta-learners.
