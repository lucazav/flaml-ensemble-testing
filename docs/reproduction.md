# Reproducing the earlier FLAML studies

The [independent 60-dataset study](../results/independent/REPORT.md#reproduce-or-inspect) has a separate protocol and reproduction instructions. These earlier experiments use different datasets, budgets and criteria for counting ties.

## Use the training code that produced the published results

The audit compares each training file with the version recorded for the study. The public portfolio option changed the adapter after the experiments. To verify the published results, run the following commands at the root of a Git clone. They put the last revision before that change in a separate directory and leave your current checkout in place.

```sh
git worktree add --detach ../flaml-studies 6cc5a8562b5e74fcb25ab57967bf3577be5928dd
cd ../flaml-studies
```

Follow the [installation instructions](../README.md#install-from-this-checkout) in that directory. Run the study commands from there as well. If you train with the current adapter, keep those new results in a separate output directory.

## Reproduce the external validation

The [protocol](../benchmarks/VALIDATION_PROTOCOL.md) and [frozen dataset and timing specifications](../benchmarks/validation_panel.json) define a separate test on nine OpenML tasks. The design crosses three independent methods, ten official folds, search seeds 42, 137 and 2026, and three budgets per task. The total is 2,430 fits. At each level the methods share the same target time per dataset summed over all 30 fold and seed combinations. The trial limits are 9 and 300. The middle budget (2×) is primary.

To recheck the published records without training or downloading data, run `python -m benchmarks.validation_report`. It audits the three `runs.json` files, matches the training sources and rebuilds the summaries, tables, [paired CSV](../results/validation/paired.csv), [figure](../results/validation/overview.svg) and offline HTML view. To run a new experiment in a separate directory, use the benchmark installation above and run the following from the repository root.

```sh
python -m benchmarks.validation_data --output .cache/repeat/data_checks.csv
python -m benchmarks.validation --runs .cache/repeat/checkpoints --output .cache/repeat
python -m benchmarks.validation_report --results .cache/repeat
```

The first command verifies suite membership, data hashes, training and test partitions, and counts repeated predictor vectors. The second uses four workers with one thread per model and resumes from matching checkpoints. The training targets sum to 6,741 seconds across workers. Machine load and speed affect how many trials can finish. Use a fresh checkpoint directory for a new measurement. The runner also accepts `--levels 2` to run only the primary level. The combined report needs all three levels.

The [exploratory midpoint](../benchmarks/VALIDATION_SUPPLEMENT.md) adds a separate 810 fits after the short budget proved too tight for stacking. To audit all four sets of published records, use `python -m benchmarks.validation_report --midpoint`. For a new measurement, run the three commands above followed by the two below. The [midpoint tables](../results/validation/1.5x/TABLES.md) and [midpoint pairs](../results/validation/1.5x/paired.csv) remain separate from the three prespecified levels.

```sh
python -m benchmarks.validation_midpoint --runs .cache/repeat/checkpoints --output .cache/repeat/1.5x
python -m benchmarks.validation_report --midpoint --results .cache/repeat
```

## Reproduce the matched-time study

From the repository root, use the benchmark dependencies above. The [timing protocol](../benchmarks/TIME_PROTOCOL.md) and [frozen budgets](../benchmarks/time_budgets.json) define the comparison. Each method independently trains all 20 tasks on 10 official folds with 3 seeds. This entails 1,800 fits. The budget applies to the total of 30 fits per method and dataset, including selection, stacking and refitting. Each fit completes 18 to 150 trials. The runner uses four worker processes and limits model threads to one.

```sh
python -m benchmarks.data fetch
python -m benchmarks.timed
python -m benchmarks.timed_report
```

The runner checkpoints completed fits under `.cache/timed`. Restarting it resumes each block with its timing history. Use a fresh `--runs` directory to measure new fits. To keep the recorded experiment intact, use `--output .cache/new-study/runs.json` and pass `--results .cache/new-study` to the report command. Results include [one paired CSV row per task, fold and seed](../results/multiseed/paired.csv), [full fit records](../results/multiseed/runs.json) and a [machine-readable summary](../results/multiseed/summary.json). The report command expects the full design and the exact training sources used to create the records.

To exercise just one fold and all three seeds on one dataset, use a separate smoke-test cache.

```sh
python -m benchmarks.timed --tasks 146818 --cases 3 --runs .cache/timing-smoke --output .cache/timing-smoke.json
```

## Reproduce the benchmark

Run from the repository root. The [manifest](../benchmarks/manifest.json) pins task and dataset IDs, target columns, excluded columns, split URLs and checksums. The first run downloads the OpenML data. The runner validates cached inputs and resumes successful folds with matching configuration, data, sources and package versions. Use a new `--run-cache` path to measure fresh timings.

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

The optional [diagnostic](../benchmarks/azure_parity.py) checks the SHA-256 digest of the official Azure wheel before executing selected methods from its `EnsembleSelector` class. It supplies the same predictions, folds and metric evaluator to both selectors. The Python version flag only selects a compatible wheel for download. There is no need to install the Azure SDK or provide credentials.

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
