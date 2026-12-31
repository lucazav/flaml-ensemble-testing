# Reproduce the independent classification comparison

The [protocol](PROTOCOL.md) defines the four primary comparisons. The [report](../../results/confirm/REPORT.md) explains what the measurements mean. Use the [dataset register](../../results/confirm/sources.csv) to locate a source and the [frozen manifest](../../results/confirm/frozen.json) to check its outcome, feature exclusions and fold hashes.

## Verify the published experiment

Run from the root of a clean checkout on Linux with Python 3.12. The package pins Microsoft's FLAML 3.1.0 commit. Use the library versions in the repository constraints file.

```bash
python -m pip install -c benchmark-constraints.txt -e '.[benchmark,test]'
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 PYTHONHASHSEED=0
python -m benchmarks.confirm.verify
python -m benchmarks.confirm.analysis
python -m benchmarks.confirm.resources
python -m benchmarks.confirm.details
python -m benchmarks.confirm.explore
python -m pytest -q tests/test_confirm*.py
```

These checks work without downloading the datasets. The first command after the environment setup verifies file checksums and replays all time allocations. It checks which fits were kept, the paired partitions, learner starts, stack configuration and vote membership. The analysis rebuilds the tables from the recorded scores. The explorer reads those tables and embeds them in a single HTML file. The result can be opened locally without a server.

To check the inputs as well, run `python -m benchmarks.confirm.panel`. It downloads the pinned source files into `.cache/confirm` and checks their contents and every split against the lock. The data sources are public and have their own terms of use. This repository does not redistribute their raw data.

The attached [probability archive](../../results/confirm/selected.npz) provides an additional level of verification. Supply it with `python -m benchmarks.confirm.verify --probabilities results/confirm/selected.npz`. This requires the original datasets. It reconstructs the labels using a training-only encoder, checks the digest of each prediction array and recomputes every selected score with scikit-learn. The compressed archive contains class probabilities without predictor values or test labels.

## Fit all models from scratch

Use a separate checkout with a fresh cache. Preserve the published results by moving the entire results directory aside and copying back the original input lock. These commands require four CPU workers. Each uses one numerical thread.

```bash
mv results/confirm results/confirm-published
mkdir results/confirm
cp results/confirm-published/frozen.json results/confirm/
python -m benchmarks.confirm.panel
python -m benchmarks.confirm.runner train
python -m benchmarks.confirm.runner score
python -m benchmarks.confirm.verify --probabilities .cache/confirm/fits/*/selected.npz
python -m benchmarks.confirm.resources
python -m benchmarks.confirm.details
python -m benchmarks.confirm.explore
```

The train command measures all 15-trial fits and then the extra fits the [timing rule](../study69/README.md#how-the-time-comparison-works) requests. A completed fit is saved as one JSON record and one probability array in a subdirectory named by the SHA-256 digest of the lock. The JSON checkpoint is written last. Repeat the train command to resume an interrupted run before the schedule has been sealed.

On completion, the training process replays the allocation and seals the observations and chosen trial counts. The separate scoring command verifies that seal before using the test labels. It scores only the selected arrays, once per distinct fit, then runs the analysis. Wall-clock time depends on the machine and other workloads. A fresh run can select different trial counts even with identical inputs and seeds. Use the saved timing record to reproduce the published allocation exactly.

## Read the records

- `frozen.json` contains the data definitions, screening fingerprints, ten outer split identities, code digests and main software versions. The three source files in this directory document original and alternative download locations, exclusions and preparation rules. The lock was created with `python -m benchmarks.confirm.panel --freeze` before training.
- `probes.jsonl.gz` is the record of every complete fit. It includes the number of trials, elapsed seconds, prediction digest, convergence warnings, and either the stack details or the selected trial identifiers and weights. It contains no test scores.
- `schedule.json` records the timing decisions in fold-major order. Fold 0 precedes fold 5. Within each fold the seeds are 42, 137 and 2026. A probe entry contains the zero-based case index and requested number of trials. Matching uses the sum over the six cases.
- `scores.json` stores the schedule digest and each unique selected score. Each row lists the dataset key, fold, seed, method, trial count and test score. The two comparisons may use the same measured fit. In particular, the native stack provides the same reference for both.
- `runs.csv` shows the selected fits by budget. `datasets.csv` gives paired differences averaged over six cases. `seeds.csv` shows the same comparisons separately by seed, averaging the two folds. Positive improvements favor the first method. A reversal means that at least one seed gave a practical win and another gave a practical loss.
- `comparisons.csv` contains the aggregate effects, uncertainty and tests. The historical table format uses `fixed_trials` for the 15-trial comparison, `matched_time_exploratory` for pairs passing the 5% time rule and `all_time_exploratory` for all timed pairs including any misses. The four primary rows on this new panel are identified by their Holm-adjusted p-values. The protocol also requires complete coverage and the 2% pooled time check for a time-based superiority claim.
- `subgroups.csv` breaks the results down by source and by convergence warnings from native stacking. These are descriptive checks. A source group describes the route used to acquire and prepare the collection. OpenML can also host data originally published by UCI.
- `resources.csv` shows costs, trial ranges and warning counts by method. Rows marked `measured` cover all unique physical fits. Rows marked `unused` are calibration costs that contribute to neither final comparison. Neither category should be added to the selected budgets. Individual time gaps in this table use the native stack as the reference. For other pairings consult `datasets.csv`.
