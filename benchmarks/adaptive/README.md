# Reproduce the adaptive candidate study

Read the [main results](../../results/adaptive/REPORT.md) and the [protocol](PROTOCOL.md) first. The five identifiers defined here are benchmark procedures. The package and FLAML fork retain their existing APIs.

## Check the archived measurements

The measurements used Linux, Python 3.12 and four processes, each with a single numerical thread. From the repository root, install the pinned dependencies and set the variables in the shell that will run the experiment.

```bash
python -m pip install -c benchmark-constraints.txt -e '.[benchmark,test]'
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 PYTHONHASHSEED=0
export LOKY_MAX_CPU_COUNT=2
python -m pytest -q tests/test_adaptive*.py
python -m benchmarks.adaptive.verify
```

The last command reads the published evidence. It checks fingerprints, the pilot order, marginal choices, stop rules, repeated fit costs, final weights, proposal counts and all prediction hashes. It rebuilds the timing decisions from the measured clocks. It requires the previous study and shortlist result directories in place. To audit their initial schedules as well, run `python -m benchmarks.study105.verify` and `python -m benchmarks.shortlist.verify`.

```bash
python -m benchmarks.adaptive.verify --recompute
```

This additional check obtains the original data from the local cache or their published sources. It checks the input and split identities, encodes class labels within the training portion and recalculates the test scores from the three numerical prediction archives. The source data have their own terms of use. The prediction archives contain neither the original feature matrices nor the test labels.

The commands below regenerate the reports from the case rows and allocation records. Run them in order.

```bash
python -m benchmarks.adaptive.stats
python -m benchmarks.adaptive.diagnostics
python -m benchmarks.adaptive.sensitivity
python -m benchmarks.adaptive.tables
python -m benchmarks.adaptive.explore
```

## Repeat the training

Use a separate checkout with clean caches for new measurements. Follow the [earlier paired training procedure](../shortlist/README.md#measure-a-new-run), including the study105 preparation and verification. This produces the exact control files for the new run and the private training histories in `.cache/study105`. Only open binary caches produced by your own trusted run.

Preserve the newly generated controls. Move the published adaptive results aside and start without an existing `.cache/adaptive` directory. The allocator can resume completed datasets. It rejects different source fingerprints, training histories or split identities.

```bash
mv results/adaptive results/adaptive-published
python -m benchmarks.adaptive.allocate
python -m benchmarks.adaptive.archive
```

Before scoring, inspect `results/adaptive/lock.json` for completeness and the time spread. The target is the total of six native stack fits for each task. Different loads and processors can alter the chosen prefixes. They may also alter cost-adjusted rankings at 15 trials, since cost is a measured input to screening. Preserve any misses in the resulting comparison.

```bash
python -m benchmarks.adaptive.score
python -m benchmarks.adaptive.verify --recompute --reselect
```

The optional `--reselect` flag requires the exact matching local trial histories from this run. It recalculates each pilot, row error, marginal coverage and stopping point from raw validation predictions and compares the full decisions with the archive. Run the five report commands above after verification.

## How to inspect decisions

The [results directory](../../results/adaptive) contains the following evidence.

| Files | Meaning |
| --- | --- |
| `methods.json`, `plans.jsonl.gz`, `lock.json` | Input fingerprints, one JSON record per dataset, all new timing probes, clock sums, selected prefixes and checksums prior to scoring. The plans include marginal improvements for every evaluated step. |
| `runs.csv`, `selected.npz`, `audit.json` | Every selected case and its prediction digest. The new prediction arrays are keyed by this digest. Use the archives in `results/study105` and `results/shortlist` for their 13 and five respective controls. The first 22,680 case rows are unchanged. |
| `comparisons.csv`, `datasets.csv`, `seeds.csv` | The 110 ordered method comparisons, with metric, panel, dataset and seed breakdowns. Filter on `primary=True` for the ten prespecified tests. Select `fixed_trials` or `matched_time` in the cohort column. The `all_time` cohort keeps all cases even when timing qualification fails. |
| `resources.csv`, `lengths.csv` | Training stage totals, trial counts and final members, plus the distribution of shortlist sizes and reasons for stopping. Selection time includes the screening time. The post-search fit cost already includes the full refits. |
| `decisions.csv`, `exclusions.csv` | Selection length, coverage, cost and new candidates per case. The exclusion check compares membership with unrestricted repeated validation only at 15 trials, when every procedure saw the same search history. |
| `sensitivity.csv` | A post hoc diagnostic that removes each task in turn and recomputes all ten signed-rank tests and the Holm adjustment. It does not redefine the primary tests. |

For example, to inspect the case described in the report, read the first method's selected trial positions and the final weights. Stored positions start at zero. The report uses trial numbers starting at one.

```python
from benchmarks.adaptive.archive import read_tables

task = next(t for t in read_tables() if t["key"] == "m13")
case = next(r for r in task["records"] if r["job"] == ["m13", 5, 42])
for method in ("adaptive", "same_size"):
    p = case["probes"][method]["15"]
    print(method, p["shortlist"], p["weights"])
```

The screening functions in [errors.py](errors.py) and [select.py](select.py) receive the holdout block and elapsed prefix clocks. [allocate.py](allocate.py) reuses the earlier [two-split evaluator](../shortlist/replay.py). It charges both additional fits for each retained candidate and the preparation of their splits. Caching avoids repeating identical work for different probes. Each procedure pays its full cost on every selected row. The original common search and full refit clocks are reused. The test outcomes are first joined to new predictions by [score.py](score.py) after sealing the plans.
