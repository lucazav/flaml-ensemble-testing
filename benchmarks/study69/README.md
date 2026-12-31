# Reproducing the 69-dataset comparison

Use the [frozen study design](PROTOCOL.md) together with the [method guide](../../docs/ensemble-options.md). The [results](../../results/study69/REPORT.md) explain what changed and which tasks were eligible.

## Inspect without training

Use a separate checkout on Linux with Python 3.12. The experiment uses the FLAML 3.1.0 commit in `pyproject.toml`. From the repository root, run the following commands.

```bash
python -m pip install -c benchmark-constraints.txt -e '.[benchmark,test]'
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 PYTHONHASHSEED=0
python -m benchmarks.study69.archive
python -m benchmarks.study69.explore
python -m pytest -q tests/test_study69*.py
```

The archive command replays the time allocation from the saved measurements and verifies each decision. It also checks the paired inputs, outputs, fitted memberships, timing evidence and eligibility sets before writing the summaries. Rebuilding the summaries does not fetch datasets or fit a model. The two compressed JSON Lines files and the environment file in `results/study69` are the evidence needed for this step, along with the two historical dataset manifests and the code in this revision.

## Train from scratch

Keep the original `results/independent/frozen.json`, `results/independent/screen.json` and `results/specialists/large.json` files in place. The panel loader checks data and splits against the historical manifests. The first run may download source files. Start with an empty `.cache/study69` directory in the new checkout. Run one command at a time in the environment above.

```bash
python -m benchmarks.study69.collect fixed
python -m benchmarks.study69.preflight
python -m benchmarks.study69.collect time
python -m benchmarks.study69.archive --pack --out .cache/study69/new-results
```

The first command trains the 15-trial comparison. The preflight checks completed trial counts, starts, paired stack searches and exact vote equivalence across the whole panel. The time command runs the additional calibration fits for every method except the native stack, which supplies the time allowance. Both commands use four processes and one numerical thread per process. Each fixed-trial job runs all methods on one split and seed in a reproducibly shuffled order. Each time job handles all six cases of one dataset and method. Larger input tables are scheduled first. Avoid concurrent compute-intensive jobs on the machine. Hardware and system load affect elapsed seconds and can change which configurations fit the time allowance.

Completed fits are saved atomically under a fingerprint of package and fitting code, software versions, data manifests and thread settings. Repeating an interrupted command resumes from the local cache. If you change the matching rule, use a fresh experiment directory as the fitting fingerprint intentionally excludes the separate analysis and allocation modules. The option `--keys b17 m07 r12` on the two collection commands limits a smoke run to those three tasks. The archive requires the full panel.

## How the time comparison works

For each dataset, add the elapsed seconds of the six 15-trial native stack fits. Each other method gets this same total. This allows different numbers of completed configurations on different folds and seeds. Every selectable candidate is a separately completed full fit. Each distinct trial count for a given case is measured at most once. There is no waiting to consume a budget and no interpolation of scores.

1. Begin with the existing 15-trial measurements. For cases far from the native stack cost, predict a nearby affordable trial count. First-round proposals aim 5.5% beyond the target in the direction of the adjustment. Skip gaps smaller than 8.5% or, if they run counter to the total gap, smaller than 16%.
2. To propose another count, scale search time in proportion to trial count. Estimate selection growth from changes in the permitted sequence length and library width. Scale the remaining time more slowly. These estimates only choose the next measurement. Values used for cost comparisons always come from the full training timer.
3. Enumerate combinations of one measured count per case. Minimize the excess above a symmetric 0.8% block discrepancy, defined using larger divided by smaller. Within that band favor smaller absolute case differences, penalize the worst relative difference and retain a smaller penalty for the block discrepancy. Resolve exact ties by the ordered trial counts.
4. Request further measurements to close the remaining gap. When the block is already in the target band, try to improve individual cases with deviations above 30% if fewer than ten extra fits have been tried. Stop at 18 extra measurements per block, at most six distinct counts per case, or when no eligible proposal remains. The [scheduler](schedule.py) defines the exact rule.
5. The recorded schedule contains the requested trial counts, durations and chosen allocation. The audit reconstructs the proposals without passing any predictive outcomes to the matching routine. Evaluation scores are recorded after each fit and joined to the selected counts after the timing decision. A schedule reconstructed from the archive must account for every measured fit.

Use the 5% per-dataset criterion separately for each pair of methods. The final pairwise check compares their actual sums, including when neither is the time anchor. The same calculation on pooled spending must be within 2%. Check the number of eligible datasets, the number meeting both criteria and the distribution of individual case gaps. A matched six-fit sum can hide variation across seeds. This study answers a question about overall training resources across repeated runs. It gives no single-call time guarantee. Search, selection and remaining time use implementation-specific boundaries. Only total elapsed fit time is directly comparable across native stacking and votes.

## Reading the files

- `environment.json` holds the code and data hashes used by the fitting cache and the numerical environment. `sources.csv` lists each original dataset, target, row count and source.
- `probes.jsonl.gz` stores every measured fit, including extra timing probes, test score, elapsed cost, dispatch and prediction digests where available, and method-specific diagnostics. `schedule.jsonl.gz` stores the timing decisions for non-anchor methods. The native stack always uses 15 trials. A probe index refers to folds 0 then 5, with seeds 42, 137 and 2026 in that order inside each fold.
- `runs.csv` contains one selected fit per eligible case and comparison regime. If both regimes choose 15 trials, both rows describe the same fit. `budget` is the case's measured native stack duration. The matching target is the sum of those durations within each dataset.
- `resources.csv` gives measured cost totals, trial distributions, individual case ratios, average and median trial counts, and warning counts. `stages.json` summarizes use of conditional weighting, guided dispatch, resampling, cost selection and early label decisions. `audit.json` records integrity checks and separately counts fits used for calibration only.
- `datasets.csv` holds paired dataset means, seed consistency and timing differences. `seeds.csv` contains within-seed comparisons averaged over the two folds. `comparisons.csv` summarizes practical outcomes by task type and eligibility. Use `scope=all` for the common set of a specific comparison. This can mean 69 tasks, 46 classification tasks, 46 tasks supporting correction or 23 multiclass tasks depending on the methods.
- `fixed_trials` includes the full eligible 15-trial panel. `all_time_exploratory` includes timing misses, if any. `matched_time_exploratory` restricts the comparison to pairs within the per-dataset tolerance. Read `aggregate_time_matched` and `coverage` before using those rows.
- Net win rate is (wins minus losses) divided by the number of datasets, including ties. Percentile intervals use 10,000 resamples of datasets within metric groups. The signed-rank tests use paired changes in units of the practical thresholds and a Holm adjustment across the 18 prespecified time comparisons against stacking. Tests are exploratory. Some sources are related and the original studies informed the hypotheses.

### Supplementary breakdowns

The descriptive file `subgroups.csv` separates the original 60 datasets from the additional nine larger tasks. It also groups classification results by whether at least one of the six fixed-trial native stack fits emitted a convergence warning. Both regimes use the same warning groups. These additional breakdowns were chosen after the fixed-trial phase. They use no further hypothesis tests. They describe the observed data and should be checked prospectively before being used as decision rules.

### Reproduce the separate allowance check

The [supplemental design](SUPPLEMENT.md) was added after the two minimum-trial timing misses were known. The primary schedules remain unchanged. After the archive command, run `python -m benchmarks.study69.supplement` to verify the additional 30-trial stack schedules from the saved evidence. The `supplement` folder contains the additional raw fits, schedule decisions, replacement rows for both affected tasks and a separate comparison table for the entire panel. To repeat training from scratch with a newly packed primary archive at `results/study69`, run `python -m benchmarks.study69.supplement --train`. This intentionally repeats the same two task keys. The identity of any timing misses in a fresh run could differ.
