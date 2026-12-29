# FLAML ensemble benchmark

This benchmark tests when FLAML's native stacking ensemble beats the individual models found by the same AutoML search. It measures the effect of `model_history`, inspects the fitted stack's members, and varies the learner pool, feature passthrough, and final estimator.

The project pins **FLAML 3.1.0** to its official GitHub release commit. On December 29, 2026, GitHub listed 3.1.0 as the latest release and PyPI listed 2.8.0. The dependency installs from the tagged source revision. [GitHub release](https://github.com/microsoft/FLAML/releases/tag/v3.1.0) · [PyPI](https://pypi.org/project/FLAML/2.8.0/)

## Results

### Two-seed matrix

With 12,000 training images per seed, the four-member stack with `passthrough=False` and a histogram gradient boosting final estimator had the highest mean selection accuracy. It reached **85.03% mean test accuracy** against **83.45%** for the strongest standalone refits. It gained 1.19 percentage points on seed 20 and 1.96 on seed 42. The two-member default stack gained accuracy on both seeds and had slightly higher mean test log loss than its strongest standalone refits (0.4789 versus 0.4768). [Matrix report](results/reference/report.json) · [CSV](results/reference/summary.csv)

| Case | Members | Mean test accuracy | Mean test margin vs. best single |
| --- | ---: | ---: | ---: |
| Best single model | | 83.45% | |
| Default stack | 4 | 84.28% | +0.83 pp |
| Stack with `passthrough=False` | 4 | 84.67% | +1.22 pp |
| Stack with histogram gradient boosting final estimator | 4 | **85.03%** | **+1.58 pp** |
| Default stack with `retrain_full=False` | 4 | 84.40% | +0.95 pp |
| Default stack with two learners | 2 | 84.02% | +0.57 pp |
| One-learner fallback | 0 | 83.45% | |

Across the four paired `model_history` comparisons, the trial traces, fitted membership, selection and test predictions, and test log loss matched. Enabling history retained the three fitted non-winning learners. The one-learner control returned a single model on both seeds.

### Full development pool

With 54,000 training images and seed 42, all three four-member stacks beat the strongest standalone refit, L2 logistic regression, on the 10,000-image official test split. The histogram gradient boosting configuration selected in the two-seed matrix led on both selection and test accuracy in the full-pool follow-up. Its search trace and standalone refits matched those of the two other stacks. [Full report](results/full/report.json) · [Follow-up report](results/full-boosted/report.json)

| Case | Selection accuracy | Test accuracy | Test log loss | Test margin vs. best single |
| --- | ---: | ---: | ---: | ---: |
| Best single model | 86.43% | 84.54% | 0.4433 | |
| Default stack | 87.48% | 85.47% | 0.4081 | +0.93 pp |
| Stack with `passthrough=False` | 87.28% | 85.74% | 0.4126 | +1.20 pp |
| Stack with histogram gradient boosting final estimator | **87.97%** | **86.20%** | **0.3858** | **+1.66 pp** |

## Dataset

Fashion-MNIST is a source dataset in FLAML's multiclass random forest portfolio. It contains 70,000 grayscale clothing images across ten classes. Each image supplies 784 numeric pixel features. The loader downloads the four canonical archives from Zalando's repository at a pinned revision, checks SHA-256 digests, and scales the flattened pixels to `[0, 1]`. [FLAML portfolio](https://github.com/microsoft/FLAML/blob/v3.1.0/flaml/default/rf/multiclass.json#L320-L326) · [Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist/tree/b2617bb6d3ffa2e429640350f613e3291e10b141)

## Run the benchmark

Use Python 3.12 and Git. The first run downloads about 30 MB of data into `.data/`.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python benchmark.py --output .results/reference
python -m unittest discover -s tests -v
```

The default run evaluates nine cases with seeds 20 and 42, stratified training samples of 12,000 rows, and three search iterations per learner. Use `--train-rows 0` for all 54,000 development rows. Repeat `--case` to run a subset of the matrix. `--help` lists the case names and the controls for training size, search iterations, seeds, threads, and FLAML's search metric.

Reproduce the full-pool checks with these commands.

```bash
python benchmark.py --output .results/full --train-rows 0 --seeds 42 \
  --case four-off-history-off \
  --case four-default-history-off \
  --case four-no-passthrough-history-off

python benchmark.py --output .results/full-boosted --train-rows 0 --seeds 42 \
  --case four-boosted-meta-history-off
```

## Experiment design

The official 60,000-image training split supplies a fixed, stratified 6,000-image selection set and a 54,000-image development pool. Each seed draws a stratified training sample from that pool. FLAML searches using its own 80/20 holdout within the sample. The fitted predictors are scored on the selection set and the official 10,000-image test split.

Searches use round-robin learner scheduling and a fixed iteration cap, with full-size search trials and an unlimited wall-clock budget. Each run records the ordered trial trace. The paired history check compares learner names, configurations, sample sizes, and losses while excluding timing fields from the comparison. The stacking jobs run serially through joblib, and learners can use the configured CPU threads.

Every learner with a winning search configuration is fitted again on the same full training sample. The script replays each configuration through a single-learner FLAML fit with `max_iter=1` and `retrain_full=True`. Identical configurations within the same seed share one refit. This gives each stack a standalone comparison for every tuned learner, including learners FLAML excluded from the stack.

The primary metric is **accuracy**. The report also includes macro F1 and log loss. The case ranking uses mean selection accuracy among configurations that produced a stack for every requested seed. The held-out margin is measured in percentage points against the highest test accuracy among that run's refits. The report also gives the test margin against the selection-set winner and compares each stack with the strongest test refit anywhere in the matrix for the same seed.

### Cases

| Learner pool | Ensemble setting | `model_history` | `retrain_full` |
| --- | --- | --- | --- |
| Four | `False` | Off and on | True |
| Four | `True` | Off and on | True |
| Four | `passthrough=False` | Off | True |
| Four | `passthrough=False`, custom histogram gradient boosting final estimator | Off | True |
| Four | `True` | Off | False |
| Two | `True` | Off | True |
| One | `True` | Off | True |

The four-learner pool contains `lgbm`, `rf`, `extra_tree`, and `lrl2`. The two-learner pool contains `lgbm` and `lrl2`. The one-learner control uses `lrl2`.

The custom final estimator uses histogram gradient boosting with 60 iterations, a maximum tree depth of 3, early stopping disabled, and the run's seed.

### How FLAML builds the stack

FLAML 3.1.0 takes one tuned configuration per eligible learner and sorts them by validation loss. It takes the first two, then adds a learner if its loss is **strictly below four times** the best search loss. With fewer than two eligible learners, FLAML returns a single model. The report reads the actual fitted members from scikit-learn's `StackingClassifier` and compares them with this rule. [FLAML source](https://github.com/microsoft/FLAML/blob/v3.1.0/flaml/automl/automl.py#L3837-L3912)

The public ensemble dictionary accepts `passthrough`, `final_estimator`, and `n_jobs`. Use `estimator_list` to bound the number of candidate learners. The loss rule determines the realized size. With passthrough enabled, the final estimator receives both the original features and the base learners' out-of-fold predictions. FLAML supplies no fitted winner to the stack in the tested default holdout refit path, so scikit-learn uses logistic regression. The `retrain_full=False` case exercises the path that supplies the search winner as the final estimator. [FLAML docs and source](https://github.com/microsoft/FLAML/blob/v3.1.0/flaml/automl/automl.py#L3884-L3922) · [StackingClassifier](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.StackingClassifier.html)

`model_history=True` retains fitted learner models in memory. Native stacking constructs fresh learner instances from their tuned configurations. The benchmark checks retention for non-winning learners because `best_model_for_estimator` returns the final stack when called with the winner's name. Every case writes the trial log independently of model retention. [FLAML source](https://github.com/microsoft/FLAML/blob/v3.1.0/flaml/automl/automl.py#L720-L735)

### Output

- `report.json` records versions, settings, per-run scores, refit configurations, stack members, and paired history comparisons.
- `summary.csv` gives one row per case. Stack margins and win counts refer to fitted stacks. A fallback is recorded as a single model.
- One `.jsonl` file per run contains FLAML's trial log.

The experiment describes these learner pools, search caps, and one dataset. The seeds share the official test set, so seed-to-seed variation describes repeat runs on that split.
