# Independent validation on 60 new tabular datasets

**The original Caruana vote with standard FLAML initialization is the strongest candidate for an opt-in contribution.** At the primary time budget it beat the independently trained single model on 36 datasets, tied on 17 and lost on 7. Total fit time differed by 0.009%. This was the only one of seven prespecified tests to meet every criterion for superiority. The comparison with native stacking remained inconclusive.

[Compare any two procedures offline](explore.html) · [Results and costs](TABLES.md) · [All pairs](pairs.csv) · [Dataset scores](tasks.csv) · [Sources](SOURCES.md) · [Protocol](../../benchmarks/INDEPENDENT_PROTOCOL.md)

## What to use

| Situation | First comparison to run | Independent evidence |
| --- | --- | --- |
| General tabular task with room for an ensemble | Compare C with single A and native stack B | At 2×, C beats A by 36/17/7. C vs B is 27/13/20 with adjusted p = 0.496. |
| Very short search | Compare cost-aware starts with C. Try E for classification and F for regression as a simple rule H | H vs C gives 33/15/10 across 58 time-qualified tasks at 1× and 37/11/12 across 60 tasks at 15 trials. |
| Larger search budget | Start with C and benchmark starts separately | H vs C narrows from 24/21/15 at 2× to 16/31/13 at 8× on the same 60 tasks. |
| Fixed trial cap, variable cost acceptable | Include F and the original three starts D | F leads by mean rank at 30 trials and D at 60. D consumes 2.29 times C's training time at 60 trials. |
| Tight serving budget | Keep A. If up to three predictors are allowed, also measure G | In the primary run, median warm single-row times were 3.05 ms for A, 5.06 ms for G and 7.79 ms for C. |
| One-off training or a tiny dataset | Pick a candidate directly and check that all starts fit the training split | The advisor exhausted every tested first-use allowance or failed during its pilot. H needs one search. |

W/T/L means wins, practical ties and losses for the first procedure. A win requires a gain **above** 0.001 ROC AUC or a relative reduction **above** 1% in log loss or RMSE. Larger sensitivity margins are 0.005 and 5%. A practical tie can include a small difference in either direction. A–I use one common set of splits and seeds. Each dataset contributes once.

## What was frozen

1. Commit `2324216` fixes FLAML 3.1.0 adapters, portfolios, selection, gates and the training-only advisor. Commit `bef4f7e` fixes the [protocol](../../benchmarks/INDEPENDENT_PROTOCOL.md) before sourcing the panel.
2. Commit `818aaeb` records [implementation hashes and partitions](frozen.json) and the [content screen](screen.json) before calibration. The loaders give LightGBM safe positional feature names for every procedure and retain the ordered original names. No study score informed the panel, hyperparameters or stopping policies.
3. Training-only [calibration](calibration.json) and [advisor decisions](choices.json.gz) were sealed in [the training lock](lock.json) before the first outer score. Commit `56a5163` archives these files. Analyses added after the freeze, including the interactive filters and all-pairs export, are descriptive.

The 60 datasets comprise 20 binary, 20 multiclass and 20 regression tasks. Their 144,239 total rows span 120–28,155 per task, with median 487. There are 1–57 features, 42 tasks with categorical columns and 13 with missing values. We used 25 published ten-fold partitions and 35 seeded ten-fold partitions, stratified for classification. Each row serves as a test observation once per seed. The three search seeds are 42, 137 and 2026.

This is a new panel assembled from public collections, including OpenML, UCI and published statistical datasets. It is not a single official leaderboard. We checked source provenance, reserved identifiers and aliases, file hashes, and distributions of predictors against the 29 earlier test tasks and 15 portfolio development tasks. These checks can miss partial overlap or re-encoded copies. [The input inventory](SOURCES.md) identifies every source and includes the fraction of test rows with matching predictors in training.

## Comparing the nine procedures

A is the independent FLAML winner. B is FLAML stacking with one worker. C–F share original Caruana ensemble selection with replacement, up to 50 candidates and 15 selections, with weights proportional to selection counts. C uses the standard Cost-Frugal Optimization (CFO) initialization. D, E and F use original v1 three starts, cost-v1 three starts and cost-six six starts. F allows two configurations per family. G is the capped portfolio hybrid with its original gate. H charges exactly one existing E or F run according to task type. I makes a training-only choice and pays one thirty-sixth of its cost before refitting. All searches use random forests, Extra Trees and LightGBM.

Two comparisons answer different questions. One fixes total fitting time including preprocessing, search, selection and refitting. The other fixes completed search trials and allows training time to vary. The time ladder uses a 12-trial training calibration for A, B and C on each task. The base allowance is 70% of the longest fit, rounded up to 0.1 seconds with a 0.2-second floor. In this environment 49 tasks used the floor and 11 used 0.3–0.8 seconds. These multipliers are hardware-specific. Each run starts afresh.

### Mean ranks at comparable effort

Lower is better. Timed rows require all nine complete grids and at most 5% spread across all nine cumulative times within each task. The pooled spread on each of these subsets was below 0.31%. The advisor's errors and budget exhaustion reduce the number of eligible tasks. Compare methods within a row. The [full tables](TABLES.md) also report all complete grids and pairwise coverage.

| Budget | Tasks | A single | B stack | C CFO | D original 3 | E cost 3 | F cost 6 | G hybrid | H rule | I advisor |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1× | 23 | 7.00 | 5.91 | 5.96 | 4.26 | 4.63 | 3.91 | 5.09 | **3.46** | 4.78 |
| 2× | 53 | 7.32 | 5.26 | 5.13 | 5.02 | 4.34 | **3.71** | 5.17 | 3.82 | 5.23 |
| 4× | 57 | 7.35 | 5.32 | 4.47 | 4.81 | 4.50 | **3.92** | 5.82 | 3.93 | 4.88 |
| 8× | 58 | 7.41 | 5.03 | **4.16** | 4.97 | 4.58 | 4.32 | 5.86 | 4.22 | 4.45 |
| 15 trials | 58 | 7.81 | 5.21 | 5.81 | 3.95 | 4.23 | 3.94 | 4.83 | **3.71** | 5.52 |
| 30 trials | 58 | 7.71 | 5.34 | 5.62 | 3.81 | 4.54 | **3.63** | 5.09 | 3.86 | 5.40 |
| 60 trials | 58 | 7.55 | 5.40 | 5.19 | **3.74** | 4.59 | 4.04 | 5.38 | 4.15 | 4.97 |

Ranks split exact ties and respond to even tiny score differences. A best rank alone does not establish a practically important advantage. At 2×, F vs C has 30/17/13 on all 60 matched tasks. That comparison was exploratory. The primary test for F was against E on regression.

### Paired results

Counts below use the largest complete subset for each pair meeting the per-task time condition or exact trial count. The pooled time condition also holds for all timed cells below. Except where shown, each cell covers 60 tasks.

| Budget | C vs A | C vs B | H vs C | F vs C | H training time / C |
| --- | --- | --- | --- | --- | ---: |
| 1× | 26/14/20 | 17/3/22 (42) | 33/15/10 (58) | 31/15/10 (56) | 1.00 |
| 2× | 36/17/7 | 27/13/20 | 24/21/15 | 30/17/13 | 1.00 |
| 4× | 41/17/2 | 26/21/13 | 20/26/14 | 19/26/15 | 1.00 |
| 8× | 41/18/1 | 28/16/16 | 16/31/13 | 17/28/15 | 1.00 |
| 15 trials | 40/19/1 | 20/10/30 | 37/11/12 | 35/14/11 | 1.33 |
| 30 trials | 45/14/1 | 24/15/21 | 29/15/16 | 28/17/15 | 1.35 |
| 60 trials | 46/13/1 | 26/19/15 | 22/23/15 | 23/22/15 | 1.38 |

At 2×, C and A spent 888.38 and 888.30 seconds in aggregate. The primary effect was **+48.3 percentage points** in net practical wins, with a stratified task-bootstrap 95% interval of **+30 to +65 points**. The two-sided paired Wilcoxon test on changes scaled by the practical margin had Holm-adjusted p = 0.000318 across seven contrasts. At the wider margins C vs A gave 16/37/7. Its three seed-specific counts were 35/13/12, 30/19/11 and 31/17/12.

| Metric at 2× | C vs A | Median paired gain | H vs C |
| --- | --- | ---: | --- |
| ROC AUC | 13/3/4 | +0.00398 AUC | 7/3/10 |
| Multiclass log loss | 11/6/3 | 1.63% reduction | 9/8/3 |
| Regression RMSE | 12/8/0 | 1.16% reduction | 8/10/2 |

The classification comparison E vs C gave 16/11/13. F vs E on regression gave 6/13/1. Neither met the prespecified criteria. H vs C had a net-win interval of −5 to +35 percentage points and adjusted p = 0.149. The independent panel weakens the case for hard-coding the rule from [the earlier replay](../advisor/REPLAY.md). See [all seven tests](TABLES.md#prespecified-tests-at-2) for the alternative contrasts.

## Cost and reliability

- **Timing.** The controller carries time debt within each task, arm and budget. It permits whole trials, a minimum of six and a ceiling of 300. Timing checks use realized costs across 30 fits, with limits of 5% per task and 2% pooled. D spent 993.87 seconds and G spent 956.51 seconds at 2×. D exceeded the adjusted target at the six-trial floor 188 times and G did so 118 times. At 8×, A hit the ceiling 129 times and C 42 times. [Timing tables](TABLES.md) retain all overshoots.
- **Prediction.** At 2× C used multiple configurations in 1,695 of 1,800 fits. Its median serialized estimator core was 73.5 KiB against 17.4 KiB for A, excluding the outer preprocessing wrapper. Prediction timings use warm calls, with repeated rows for large batches when needed. Peak RSS covers the worker process. These measurements depend on hardware and workload.
- **Compact vote.** G vs D gave 7/30/19 on the 56 time-qualified tasks at 2×. Across all 34 practical ties, the median G/D size ratio was 0.48 and the single-row latency ratio was 0.64. This is a quality-selected subset. Measure the accuracy trade-off before imposing a cap.
- **Automatic gate.** At 2× the C gate selected single 318 times and vote 1,482 times. It gave 0/51/9 against always voting from the same search. The D, E and F gates gave 2/50/8, 3/47/10 and 1/51/8. These comparisons reuse searches. A remains the independent single baseline.
- **Advisor.** A first decision requires 216 binary or 288 multiclass/regression pilot trials. It could not fit any of the fixed trial caps or produce a first-use model at any tested time budget, even 8×. The median successful decision took 3.62 seconds. Across 580 successful choices, the advisor chose E 350 times, C 67, A 82, B 49 and F 32. For I, sharing a decision across 36 retrainings charges exactly six or eight pilot trials per fit. At 2×, I vs H gave 10/25/23 on 58 tasks. The 36-use assumption is a cost projection for a stable problem.
- **Small training folds.** All ten advisor decisions failed on both Cuckoo Egg Host Species and Blue Jay Body Mass. The Extra Trees start requests 32 leaves. Nested splitting reduces the training sample enough that FLAML's sample-dependent upper bound excludes this value. The outer portfolio fits succeeded. The frozen procedure retained those errors. A future helper should check the space on each inner training split before dispatching starts.
- **Accounting.** The archives contain 108,000 scheduled outer cases, with 100,029 scored fits, 7,311 exhausted allowances and 660 failure records. The last two counts include repeat charges for the same decisions. The 20 failed decision attempts explain every failure record. The seven directly fitted A–G arms completed all 88,200 cases. H reuses E or F. Scored outer fits completed 5,334,399 final-search trials. Calibration and the 19,080 recorded inner searches from successful decisions are separate. Failed pilot attempts retain elapsed time and error text. Their partial trial counts are unavailable.

## Limits and sensitivity

The panel emphasizes small problems. There are 48 datasets below 2,000 rows, ten at 2,000–19,999, two at 20,000–99,999 and none above. Sources include two simulation tasks and an enumerated game. The study covers random-fold interpolation with these three learner families. It does not evaluate large-scale, grouped or future observations, nor Azure's hosted service.

Three **exploratory** checks qualify C vs A at 2×. Excluding the six tasks where at least half the test inputs recur in training gives 33/14/7. Restricting to the 25 published partitions gives 18/3/4. The 12 datasets with at least 2,000 rows give 2/8/2. There is too little evidence to recommend a size threshold. Repeated inputs can represent different observations. The checks cannot rule out every form of dependence.

For a first upstream PR, keep the original vote optional, preserve native defaults and expose the selected weights and costs. The data support testing learned starts as a separate feature. The pilot, automatic gate and capped hybrid need independent user constraints or additional validation before becoming defaults.

## Reproduce or inspect

First [open the archived training revision](../../docs/reproduction.md#use-the-training-code-that-produced-the-published-results) and install the pinned environment there. Run from that directory. The following commands verify source hashes, locks, splits, trial counts and budget debits, regenerate the comparisons from archived observations and build the local explorer. They require no dataset downloads.

```sh
python -m benchmarks.independent_report
python -m benchmarks.independent_pairs
python -m benchmarks.independent_explore
```

[The summary](summary.json) holds per-budget statistics. [The paired CSV](pairs.csv) covers both directions of all 36 pairs under seven budgets and eight scopes. The qualified counts require complete paired scores and the per-task resource criterion. Check pooled time separately. Time ratios are candidate divided by reference. Median gains are absolute AUC or fractional loss reduction within one metric. Reversing the comparison changes the denominator for relative gains. The [task CSV](tasks.csv) includes per-seed scores and resource measurements. Each compressed observation archive has a sibling SHA-256 file. J charges full first use and U adds the full pilot to an existing full-budget fit as a diagnostic only.

To repeat training, use fresh output and checkpoint directories on Linux. The archived screen includes the prior fingerprints. Raw datasets and published split files are downloaded and verified on a cold cache. The runner checks the new panel against those fingerprints. To rebuild prior fingerprints too, run `python -m benchmarks.independent_sources --rebuild-prior` in a separate clean checkout with access to the earlier sources.

```sh
out=$(mktemp -d)
mkdir -p "$out/results"
cp results/independent/screen.json "$out/results/"
export MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 PYTHONHASHSEED=0
python -m benchmarks.independent_run --phase freeze --output "$out/results" --checkpoints "$out/cases"
python -m benchmarks.independent_run --phase all --output "$out/results" --checkpoints "$out/cases"
python -m benchmarks.independent_report --input "$out/results"
python -m benchmarks.independent_pairs --input "$out/results"
python -m benchmarks.independent_explore --input "$out/results"
```

The measured run used four single-threaded workers and took about 6 hours 27 minutes including training pilots. Wall-time stopping, learner scheduling and hardware can change the results of a new run. Reuse the same output and checkpoint directories to resume an interrupted run.
