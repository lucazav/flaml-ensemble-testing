# Reproduce the Caruana weight study

The [results report](../../results/study105/REPORT.md) explains what the changes did in practice. The [protocol](PROTOCOL.md) records the hypotheses, comparisons and interpretation rules chosen before the experiment. This code is confined to the benchmark. A configuration name such as `full` is an experiment identifier and cannot be passed to FLAML as an ensemble setting.

## Choose a verification level

Use a clean Python 3.12 environment from the repository root. The archived runs used Linux, four worker processes and one numerical thread per process. Keep these environment variables in the same shell for all steps. The earlier classification panel also checks the interpreter, package versions, hashes and thread settings when it loads.

```bash
python -m pip install -c benchmark-constraints.txt -e '.[benchmark,test]'
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 PYTHONHASHSEED=0
export LOKY_MAX_CPU_COUNT=2
python -m pytest -q tests/test_study105*.py
```

**Check the evidence without downloading data.** The following commands replay the budget choices, check the selected rows against the sealed plans and verify the stored prediction hashes. They then rebuild the statistical tables and the standalone HTML explorer. The first command checks predictions against their hashes. Recomputing a score from its predictions also requires the correct answers from the original dataset.

```bash
python -m benchmarks.study105.verify
python -m benchmarks.study105.stats
python -m benchmarks.study105.diagnostics
python -m benchmarks.study105.transitions
python -m benchmarks.study105.tables
python -m benchmarks.study105.explore
```

**Check every score.** The next command loads the original tasks, checks their identities and splits, encodes the class labels using the training portion of each fold, and computes scikit-learn metrics from the archived test predictions. It may download data. Sources have their own terms of use. Neither the raw feature matrices nor the test labels are part of the prediction archive.

```bash
python -m benchmarks.study105.verify --recompute
```

**Run a new experiment.** Work in a fresh checkout. Move the published results aside so they cannot be confused with new measurements. Start without a `.cache/study105` directory. Keep all earlier result directories and manifests in place. The panel combines the [60-task collection](../../results/independent/frozen.json), [nine larger problems](../../results/specialists/large.json) and [36 classification problems](../../results/confirm/frozen.json). Public source files are cached under `.cache`. Source bytes or processing rules that differ from the frozen inputs can prevent a repeat.

```bash
mv results/study105 results/study105-published
python -m benchmarks.study105.collect
python -m benchmarks.study105.allocate
python -m benchmarks.study105.archive
```

Review `results/study105/lock.json` before scoring. The report gives the largest time discrepancy across methods on any dataset, the pooled spread and the list outside 5%. If a machine produces a miss, keep it visible and check pairwise coverage in the results. The cost trace is specific to the machine and its load. A new measurement can select different trial counts even with identical predictions for the first 15 trials.

```bash
python -m benchmarks.study105.score
python -m benchmarks.study105.verify --recompute
python -m benchmarks.study105.stats
python -m benchmarks.study105.diagnostics
python -m benchmarks.study105.transitions
python -m benchmarks.study105.tables
python -m benchmarks.study105.explore
```

The collection and allocation commands resume at complete cases and datasets respectively. They support `--keys b02 m06` for debugging. Archiving requires the complete panel. Treat the local binary caches as trusted working files created by your own run. The public verification commands use JSON, CSV and numerical arrays loaded with pickle disabled.

## What the timer records

A case is one dataset, one outer test fold and one random seed. In each case the native stack runs with a limit of 15 trials. A second search records a longer candidate history. The collector compares both the requested and effective configurations of the first 15 trials with the native stack. It stops extending the library after a complete trial reaches 140% of the reference duration, subject to a minimum of 15 and a ceiling of 144. Each distinct configuration is retrained once on all available outer training data and timed separately.

The second stage measures any extra holdouts and the selection rules. The two repeated splits use independent seeds, stratification for classification and separate preprocessing fitted within each training partition. They can overlap. Their combined measurement continues to at least 15 trials and then until their own cumulative time reaches the reference or the library ends. The search itself only saw its ordinary holdout. The extra fits are replayed with the effective hyperparameters selected during the original search.

A reported training time is the sum of four disjoint charges.

| Column | Work included |
| --- | --- |
| `search` | Preprocessing and evaluation through the last trial in the chosen prefix. The stack uses its own native search clock. The other methods use the common recorded search. |
| `repeat` | Training and validation on both additional holdouts for every trial in the prefix, including split preparation. Zero for the ordinary holdout procedures. |
| `selection` | Computing weights, including optimization and acceptance checks when requested. Native stacking includes its aggregation work in the next column. |
| `post` | Final fits of the distinct configurations in a vote, native stack construction after search, or both for a blend. The `refits` column is the vote portion of this amount and must not be added again. |

The stack itself is timed through its complete native fit. The blend pays for the shared search once, native stack work after the search, selection of the accelerated vote and its own final fits. A blend with a different trial limit uses a new native stack at that limit, after checking its search path against the common history. Member counts for a blend include both components. The single model receives one full fit. The experiment charges only the final models a vote needs. A production integration that always refits a separate incumbent, or that reuses a model across components, can have a different cost.

The scheduler receives elapsed times only. It starts at 15, proposes whole trial counts from the observed cost curve, measures those choices and balances the sum over six cases. Estimates guide the next probe only. All selected rows refer to measured work. When several allocations meet the 0.8% target around the reference, the scheduler prefers one that also keeps individual runs close. Each comparison qualifies separately at 5% per dataset and 2% pooled, using the larger total divided by the smaller total minus one. The overhead of testing unused choices, copying evidence to disk, predicting on the test set and scoring it are outside the training budget.

## Inspect individual decisions

Files below are in [results/study105](../../results/study105). Open the HTML file locally to change the two methods, metric, task group or budget without a server.

| Evidence | Contents |
| --- | --- |
| `inputs.json`, `methods.json`, `sources.csv` | Environment and code hashes, input fingerprints, task names, targets, dimensions, source links and outer split identifiers. The later panel supplies extra source and screening notes. Earlier tasks have blank cells in those additional fields. |
| `plans.jsonl.gz`, `lock.json` | One JSON record per dataset, including timing curves, probes, accepted and rejected optimization proposals, selected weights and trial counts. The lock binds the training files and timing plans before test scoring. |
| `runs.csv`, `selected.npz`, `audit.json` | One row per budget, procedure and case. The `predictions` digest retrieves the unique array in the compressed archive. The audit includes checks against fixed-trial results from both earlier studies. |
| `datasets.csv`, `seeds.csv` | Effects for each paired procedure comparison after averaging six scores, and after averaging the two folds for each seed separately. |
| `comparisons.csv`, `resources.csv` | Outcome counts, uncertainty and training costs. Use `scope=all` and `cohort=fixed_trials` or `matched_time` for the main comparisons. The `all_time` rows include timing misses if present. |
| `decisions.csv` | How often a mechanism actually changed the selection decision at 15 trials and what happened to test quality in those cases. A score change above 1e-12 counts numerically. A practical change uses the larger, metric-specific margin. |
| `transitions.csv` | For each procedure, counts of datasets where the comparison with the single changed from loss, tie or win for the original vote to each possible outcome for the procedure. The time analysis uses datasets within 5% across all procedures. |

Trial positions inside a plan start at zero. For example, the following code prints the weights of the full procedure at 15 trials in the first case, followed by its trial allowance under matched time.

```python
from benchmarks.study105.archive import read_tables

table = next(read_tables())
record = table["records"][0]
print(record["job"])
print(record["probes"]["full"]["15"]["weights"])
print(table["selected"]["full"]["trials"][0])
```
