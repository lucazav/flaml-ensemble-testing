# Independent validation on 50 public datasets

The [study protocol](PROTOCOL.md) records the question, controls, timing rules and statistical criteria. The [report](../../results/prospective/REPORT.md) explains the outcome. The [dataset register](../../results/prospective/SOURCES.md) identifies every target, data provider and preparation rule. The methods in this folder are benchmark procedures. Installing the package leaves the FLAML interface unchanged.

## Check the archived experiment

Use the repository root as the working directory. We used Linux with Python 3.12, four worker processes and one numerical thread per process. The [frozen manifest](../../results/prospective/frozen.json) pins software versions and hashes. Use the same environment for verification.

```bash
python -m pip install -c benchmark-constraints.txt -e '.[benchmark,test]'
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 PYTHONHASHSEED=0
export LOKY_MAX_CPU_COUNT=2
python -m pytest -q tests/test_prospective.py
python -m benchmarks.prospective.archive
```

With a published lock in place, the last command verifies the hashes, allocation decisions and prediction bytes without downloading data. It replays the timing scheduler against the recorded probes. It checks which trial positions formed each vote and how much the search, extra validation, selection and final training cost.

```bash
python -m benchmarks.prospective.verify
```

This command downloads any missing input files, validates the processed tables and fold identities, and recomputes all test scores using the stored predictions and the original labels. The raw datasets remain subject to the terms of their providers. The repository stores derived measurements and selected predictions. The input files and intermediate model histories stay in a private local cache.

The following commands rebuild the numerical and human-readable summaries from the case rows. The explorer is an offline HTML file. Open it locally with JavaScript enabled.

```bash
python -m benchmarks.prospective.stats
python -m benchmarks.prospective.crosscheck
python -m benchmarks.prospective.sensitivity
python -m benchmarks.prospective.tables
python -m benchmarks.prospective.explore
```

The standalone cross-checker reads the frozen inventory and case rows without importing the benchmark's scheduling, scoring or statistics modules. It checks every method pair's timing and independently computes the primary wins, ties, losses, rank direction, confidence intervals and adjusted p-values.

The sensitivity command is an exploratory check added after scoring. It removes one dataset at a time and repeats the ten adjusted tests. This shows how much the result depends on the panel composition.

## Repeat the entire training experiment

Use a fresh checkout for new measurements. Preserve the published study separately. Start with no existing `.cache/prospective` directory. Only use pickle caches created locally by your own trusted run.

```bash
mv results/prospective results/prospective-published
python -m benchmarks.prospective.panel --freeze
python -m benchmarks.prospective.fit
python -m benchmarks.prospective.archive
```

The first command preserves the published files. The panel command checks the 50 sources and 149 historical fingerprints before recording a new manifest. Training can resume after interruption with the same manifest. A different software environment, data source, selection procedure or protocol invalidates the cache.

The input adapters preserve category values as raw strings at the split boundary. This prevents a category present only on test rows from influencing the ordinal codes used during training. FLAML builds its vocabulary on each outer training set, with the usual internal search preprocessing. Each additional validation split fits its own transformer on its training subset.

The search recorder traces every learner, configuration and elapsed time. It checks that native stacking, the standardized stack where applicable and the voting library agree on their shared prefix. It refits every distinct candidate once for offline replay. The measured cost of that refit enters a method's budget only when the method actually uses the model. The same principle applies to repeated validation on the two additional training partitions.

The scheduler receives elapsed times. With full stacks it measures each requested prefix by fitting FLAML. For votes it combines measured search, validation, selection and refit times. It selects a whole number of trials for each case to match the total of six native stack fits for a dataset. It never uses the outer scores. Machine load can change both the scheduled prefixes and the cost adjustment inside adaptive selection. Fresh measurements can therefore change results even at 15 trials.

Inspect `results/prospective/lock.json` before scoring. The lock identifies the schedules and the unscored prediction arrays. Preserve timing misses and failures. The protocol specifies how they affect a claim.

```bash
python -m benchmarks.prospective.score
python -m benchmarks.prospective.stats
python -m benchmarks.prospective.crosscheck
python -m benchmarks.prospective.verify --reselect
python -m benchmarks.prospective.sensitivity
python -m benchmarks.prospective.tables
python -m benchmarks.prospective.explore
```

The optional `--reselect` check needs the original local search histories. It independently rebuilds each adaptive candidate list from the first holdout predictions and labels, including the pilot vote, row errors, cost adjustment and stopping decision. The written interpretation in the published report concerns only the archived run.

## Verify selector parity on the proposed FLAML branch

The selection replay feeds the fixed 15-trial validation predictions from this study to the reference and accelerated selectors in the proposed FLAML branch. It checks selected member order, weights and validation score. It uses the archives of the original search internally and does not score the outer test rows.

First complete the training replay above to populate the local library cache. Then use the proposed FLAML checkout on the import path for this separate verification. The research runs above require stock FLAML 3.1.0.

```bash
PYTHONPATH=/path/to/flaml-pr-checkout python -m benchmarks.prospective.replay_pr
```

The published replay agreed on all 300 libraries. The selection times printed by this command cover only candidate selection and vary with the hardware and machine load.
