# Selective repeated validation benchmark

The [report](../../results/shortlist/REPORT.md) explains the results. The [protocol](PROTOCOL.md) specifies how we selected the five candidates and chose the ten primary tests. The main method is `top5`. The identifiers in this study are internal to the benchmark. This repository's published estimators and the FLAML fork are unchanged.

## Verify the published study

Run the following from the repository root in a clean Python 3.12 environment. The original measurements used Linux with four workers and one numerical thread per worker.

```bash
python -m pip install -c benchmark-constraints.txt -e '.[benchmark,test]'
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 PYTHONHASHSEED=0
export LOKY_MAX_CPU_COUNT=2
python -m pytest -q tests/test_shortlist*.py
python -m benchmarks.shortlist.verify
```

This checks the frozen code and source fingerprints, replays the schedules from the saved measurements, reconstructs the shortlists from their screening evidence, checks final weights and costs, and verifies the prediction arrays against their hashes. It works without the private training cache or original labels. To verify the earlier study's own timing decisions as well, run `python -m benchmarks.study105.verify`.

To recompute all 22,680 test scores from the two sets of prediction arrays, use the following command. The source loaders can download the public datasets. Their checks require the original versions, environments and folds.

```bash
python -m benchmarks.shortlist.verify --recompute
```

The following commands rebuild the tabular reports, the fixed-trial exclusion analysis and the interactive HTML file. The HTML works locally with JavaScript enabled. Its link to the comparison CSV expects the file beside it.

```bash
python -m benchmarks.shortlist.stats
python -m benchmarks.shortlist.diagnostics
python -m benchmarks.shortlist.tables
python -m benchmarks.shortlist.explore
```

## Measure a new run

A fresh training run requires the full FLAML trial histories in `.cache/study105`. The published evidence provides the selected predictions, fingerprints and weights. It omits the private Python caches. Only read caches created by your own trusted run.

1. In a separate checkout, follow the [earlier study's full training instructions](../study105/README.md#choose-a-verification-level) from collection through `python -m benchmarks.study105.verify --recompute`. The frozen source manifests in the earlier result directories must remain in place. This prepares both the old results and their matching library of trial settings, validation predictions, full fits and timings.
2. Start with an empty `.cache/shortlist` directory and move the published shortlist results aside. Keep the newly generated `results/study105` evidence. The following commands reuse those exact earlier baseline fits. The allocator can resume completed datasets. A study with mixed trial histories fails the input checks.

```bash
mv results/shortlist results/shortlist-published
python -m benchmarks.shortlist.allocate
python -m benchmarks.shortlist.archive
```

3. Inspect the elapsed-time checks in `results/shortlist/lock.json`. All 105 tasks are required to seal the grid. A timing miss must remain visible in the report. The timing target is a dataset total over six cases. A different computer can choose different trial counts even if the same settings give identical predictions.
4. Score the frozen choices and run the four reporting commands above.

```bash
python -m benchmarks.shortlist.score
python -m benchmarks.shortlist.verify --recompute
```

## What each stage does

* [select.py](select.py) ranks trials using the initial holdout. For Vote 5 it runs a preliminary accelerated vote and orders by decreasing weight, with lower individual loss and earlier trial as tie breakers. All retained candidates return to their original trial order for final selection. The number of picks depends on the original search length. With 15 trials and three retained candidates, Caruana can still make 15 picks with replacement.
* [replay.py](replay.py) refits the requested configurations on the two additional training partitions and predicts on their validation portions. It measures split preparation once per case and the cost of each configuration on both partitions. The cache is indexed by original trial position, so a repeated request does not trigger redundant work. A method always pays the sum of its requested measurements. Screen 5 pays for neither of these additional splits.
* [allocate.py](allocate.py) charges the earlier search through the chosen trial, the new screening and selection, extra validation when applicable and the measured full fits of all distinct final configurations. The initial 15-trial measurement guides which trial counts to probe. Only complete measured choices enter results. It checks every overlapping extra validation prediction and loss against the earlier study within 10⁻¹². The search library supplies the original hyperparameters, data splits and training-only predictions. The selectors have no access to the outer test answers.
* [archive.py](archive.py) verifies the screening decisions, measurement coverage, vote paths and weights. It repeats the same elapsed-time scheduling algorithm as the previous study. Hashes of the sealed plans are checked before scoring. The clocks include the measured work of each procedure, excluding unused probes, evidence storage and outer prediction or scoring. As in the previous replay, assembling cached prediction blocks for reuse is experimental bookkeeping.
* [score.py](score.py) uses the frozen trial choices to combine the full-data models' test predictions. It places all 16,380 earlier control rows first and appends the 6,300 new rows. [verify.py](verify.py) can independently evaluate the predictions with scikit-learn.
* [stats.py](stats.py) summarizes each new method against each other method. [diagnostics.py](diagnostics.py) examines exclusions after scoring. Diagnostic comparisons have a common 15-trial history. Under matched time, different trial limits change which candidates exist in the first place.

## Evidence map

The [results directory](../../results/shortlist) holds the new files. The [study105 directory](../../results/study105) holds the unchanged controls, their trial histories in summarized form and the shared [source register](../../results/study105/sources.csv).

| Files | How to use them |
| --- | --- |
| `methods.json`, `plans.jsonl.gz`, `lock.json` | Check code identities, the new shortlists, loss order, preliminary vote weights, probe timings, selected trial counts and costs of each selected fit. Trial positions start at zero. |
| `runs.csv`, `selected.npz`, `audit.json` | Look up a prediction array by the SHA-256 digest in the row. For the 13 controls use `results/study105/selected.npz`. For the five new methods use `results/shortlist/selected.npz`. Multiple rows can share one prediction array. |
| `comparisons.csv`, `datasets.csv`, `seeds.csv` | Inspect summary, dataset and seed results for all 85 ordered comparisons. Use `scope=all` and cohort `fixed_trials` or `matched_time` for the main tables. The `all_time` cohort retains any time misses. Select `primary=True` to see the ten prespecified statistical comparisons. |
| `resources.csv` | Compare search time, extra validation, selection, final training and numbers of trials and final members. Screening time is part of selection. Full refits are part of final training. |
| `exclusions.csv`, `exclusion_summary.csv` | Inspect each candidate list against the unrestricted repeated vote, the share of its final weight omitted and the paired outcomes. These are individual cases. A dataset contributes six cases. |

For a worked example, inspect the first Wheat Seeds case. The [report](../../results/shortlist/REPORT.md) discusses what changed.

```python
from benchmarks.shortlist.archive import read_tables

task = next(t for t in read_tables() if t["key"] == "m02")
case = task["records"][0]
for method in ("top5", "vote5"):
    decision = case["probes"][method]["15"]
    print(method, decision["shortlist"], decision["weights"])
```
