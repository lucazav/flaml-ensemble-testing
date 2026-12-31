# Reproducing the matched-start study

The [protocol](PROTOCOL.md) defines the research questions, practical margins, eligibility rule and confirmation tests. The code here belongs to the research suite. Installing the Python package leaves the production voting algorithm unchanged.

## Inspect the saved results

Use Linux with Python 3.12. Run the following in a checkout of this study from the repository root.

```bash
python -m pip install -c benchmark-constraints.txt -e '.[benchmark,test]'
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 PYTHONHASHSEED=0
python -m pytest -q tests/test_specialists.py
python -m benchmarks.specialists.report dev
python -m benchmarks.specialists.report large
python -m benchmarks.specialists.tables
python -m benchmarks.specialists.explore
```

These two report commands use the compressed observations and the earlier 15-trial control archive. They check the locked file hashes, data and split identities, paired starts, budgets, cost totals, recipe, trial counts and completeness. The development command recomputes which recipe qualifies. The final two commands rebuild the [detailed tables](../../results/specialists/TABLES.md) and [offline explorer](../../results/specialists/explore.html). These inspection steps work without model fitting or network access.

## Train from scratch

Use a separate clean checkout with an empty `.cache/specialists` directory. Keep the historical `results/independent` archive. Move the published `results/specialists` output aside in that checkout so the new experiment gets its own lock. After setting the environment above, run these steps in order.

```bash
mv results/specialists results/specialists-published
mkdir results/specialists
python -m benchmarks.specialists.external
python -m benchmarks.specialists.collect dev
python -m benchmarks.specialists.replay dev base
python -m benchmarks.specialists.report freeze
python -m benchmarks.specialists.replay dev combined
python -m benchmarks.specialists.report dev
python -m benchmarks.specialists.collect large
python -m benchmarks.specialists.replay large base
python -m benchmarks.specialists.replay large combined
python -m benchmarks.specialists.report large
python -m benchmarks.specialists.tables
python -m benchmarks.specialists.explore
```

The first command using Python downloads the [nine sources](sources.json), checks byte hashes, constructs the partitions and checks for prior use. The development collector verifies its inputs against the earlier [60 tasks](../../results/independent/SOURCES.md). Public hosts can change or withdraw data. A checksum mismatch is a reason to stop and recover the original source. No raw third-party data or trained models are distributed here.

Four worker processes each use one thread per model. The collector saves local Python pickle checkpoints in `.cache/specialists/libraries`. Only load files you generated yourself. The replay stores a JSON checkpoint for each dataset, initialization and stage. Repeating an interrupted command in the same experiment resumes completed items. Use a new checkout or empty cache after any code, data or environment changes. Measured wall times vary by machine, which can change the number of trials affordable under time matching.

## How to read the output files

All output files are under `results/specialists`. Files beginning with `dev` concern the 60 tasks used to select the recipe. Files beginning with `large` concern the nine new tasks.

- `large.json` contains sources, predictors, targets, exclusions, split hashes and the screening results. The full development equivalent is `results/independent/frozen.json`.
- `recipe.json` records the fixed choice by task type, the practical wins, ties and losses used to make it and the checksums of the main implementation and inputs.
- `*-base.jsonl.gz` contains arms A through G and `*-combined.jsonl.gz` contains H. Each line is a JSON record. Each unique combination of dataset key, portfolio size, fold, seed, regime and arm occurs once. The same stack is used in both regimes. If H coincides with an individual arm, its record is reused without timing noise.
- `*-datasets.csv` contains the mean outer test score over the six paired cases, means by seed, total training seconds, total stack allowance, median trials, median number of members and a warm prediction latency estimate in milliseconds. The counts in `partitioned` and `active` indicate how many of the six cases found a split or assigned a positive local weight under routing.
- `*-cost.csv` describes phase costs, trial ranges and timing departures across individual cases. The native stack's post-search stage includes all stack fitting and appears in `refits`. Its separate selection field is zero because the native implementation is measured as a whole. Warm latency is measured end to end for stacking. For votes it is estimated by summing median warm component calls, preprocessing and combination. Each median uses three single-row calls.
- `*-summary.json` contains all comparisons against stacking and the original vote. A count such as `4/3/2` means four wins, three ties and two losses for the left method against the right method. The `all` scope covers eligible datasets, excluding regression for calibration. `low_overlap` is an exploratory check on the four new tasks where fewer than half of predictor vectors recur in training across the full ten-fold manifest. `matched_tasks` uses the per-dataset criterion. `matched` requires all pairs and the pooled criterion. The separate `large` count inside each comparison uses wider margins of 0.005 AUC or 5% relative error. `seeds` follows the order 42, 137 and 2026.
- `control_differences.csv` lists individual differences above 1e-9 from the comparable controls in the older 15-trial study.

## What the timer covers

Each native stack runs through FLAML's own fitting path. We record two independent trial sequences for the vote, one for a 20% internal holdout and one for three-fold internal validation. Each sequence runs for at least 15 trials and at most 72. Beyond trial 15 collection stops after reaching 125% of the corresponding stack's elapsed time. The collector fits every distinct candidate once on the full outer training portion so that several methods can share the same fitted prediction.

The charge for a vote includes preprocessing and search through the chosen trial, its measured selection time and the full training time of every distinct member it needs. It excludes unused candidates' final refits, testing, local checkpoint writes and the cost of exploring alternative time allocations. The selector only receives inner data. The matcher sees costs, chooses a number of completed trials per case and then the evaluator scores outer predictions. The matched-time comparison reconstructs a training budget offline. It cannot guarantee that a live process would stop at the same instant.

Each block contains the six cases of one dataset and one initialization. We first measure 15 trials, then probe nearby trial counts using the remaining allowance after selection and final fitting. We carry the spending difference into subsequent cases and minimize the absolute total deviation plus 0.08 times the sum of absolute individual deviations. When the block remains more than 1.5% off target, up to two extra rounds probe further trial counts. The minimum of six retains every portfolio entry. The protocol checks the final realized cost, including overruns. No decisions use outer scores.

The fixed-trial comparison holds search length constant. In particular, three-fold validation means that each configuration requires three fits. The matched-time comparison allows trial counts to differ and therefore measures the combined effect of the training cost and the change to the algorithm. Training times are comparable within a given initialization. Each initialization has its own measured stack allowance.
