# Which changes to Caruana voting are worth a larger test?

**Start with the faster selector.** It made exactly the same choices as the original selector on 1,242 recorded libraries. Selection ran 8.71 times as fast. In a separate end-to-end pilot the total time for 18 fits fell from 9.62 to 8.13 seconds, a reduction of 15.6%. That smaller figure includes the search and refits.

**Compare bootstrap voting with a well-configured stack.** Averaging the results of 20 selections improved two tasks relative to the original vote, tied on four and lost on none under the thresholds below. Training took 84% longer in total. Against the standard stack, bootstrap won all four classification tasks. A follow-up check showed that scaling the inputs of the final logistic regression and allowing more iterations reversed two of those wins and turned a third into a tie. The apparent advantage over stacking depends strongly on its configuration.

**Keep the current defaults.** The extra guided trials produced new configurations. They also made some predictions appreciably worse. Applying all compatible learning and cost steps together cost more than three times as much training time as the original vote and lost to it on three tasks.

This is a development check on previously studied data. It measures the behavior of eight optional changes. The main pilot used a common number of trials. It provides no estimate of which method wins with a common time limit on new datasets.

## What was compared

The [plan](../../docs/ensemble-improvements-plan.md) and [protocol](../../benchmarks/improvements/PROTOCOL.md) precede the pilot. The [user guide](../../docs/ensemble-options.md) explains the options. There are three separate sets of measurements.

1. We replayed both selectors on the same recorded validation predictions from 69 datasets. We checked the decisions and timed the selectors.
2. We trained 203 fresh models and ensembles. Of these, 174 belong to the main holdout comparison and 29 to additional cross-validation checks. Each run evaluated 15 configurations. Each method trained its own models. We report the complete rerun after fixing how the holdout feature reference, training label encoding and cost estimates were calculated. Timing ratios from the earlier engineering run are superseded.
3. After seeing convergence warnings we ran 12 more classification fits as a diagnostic. We changed the final learner in the stack. These results are shown separately below. They did not determine the original comparison or any voting settings.

### Where the pilot data came from

| Key and source | Rows | Prediction | Test measure | Better result |
| --- | ---: | --- | --- | --- |
| b17 · [UCI Raisin](https://archive.ics.uci.edu/dataset/850/raisin) | 900 | Raisin variety | ROC AUC | Higher |
| lb3 · [Chicago taxi trips, modeldata via Rdatasets](https://vincentarelbundock.github.io/Rdatasets/doc/modeldata/taxi.html) | 10,000 | Whether the passenger tipped | ROC AUC | Higher |
| m07 · [Date Fruit Varieties, Koklu and Incicek](https://www.muratkoklu.com/datasets/) | 898 | Date variety | Log loss | Lower |
| lm1 · [Pen digits, OpenML 32](https://www.openml.org/d/32) | 10,992 | Handwritten digit | Log loss | Lower |
| r12 · [Forbes 2000, HSAUR via Rdatasets](https://vincentarelbundock.github.io/Rdatasets/doc/HSAUR/Forbes2000.html) | 2,000 | Company sales | RMSE | Lower |
| lr2 · [Youth survey, OpenIntro via Rdatasets](https://vincentarelbundock.github.io/Rdatasets/doc/openintro/yrbss.html) | 12,579 | Body weight | RMSE | Lower |

ROC AUC measures the ability to rank positive cases above negative cases. Log loss penalizes low probabilities assigned to the true class, especially confident mistakes. Root mean squared error (RMSE) measures prediction error in the original outcome units and gives more importance to large errors. Sales and body weight have different units, so their RMSE values cannot be averaged to rank methods.

The [60-task manifest](../independent/frozen.json) and [nine-task manifest](../specialists/large.json) identify every source, file, target and split, including the other 63 replay tasks. All six pilot tasks had been used in earlier work. We deliberately included examples where specialization had looked promising. We used the original outer fold 0 for testing in all runs. The other nine tenths of each dataset supplied the training data. The main comparison used an internal 20% validation sample and seeds 42, 137 and 2026. Repeating seeds on the same outer rows does not create independent test samples.

Each run received the same three prepared configurations, one per learner, followed by 12 proposals. We used sequential round-robin CFO with Random Forest, Extra Trees and LightGBM, 4–128 trees, FLAML 3.1.0, four worker processes and one numerical thread per process. Stack used the native FLAML ensemble with one worker. For the vote, the adapter retained validation predictions, chose weights and refitted the required configurations. The test labels were kept outside every fit. A retrospective diagnostic using held-out scores made no deployment decisions.

## Does the acceleration change the answer?

The replay used 69 datasets, outer folds 0 and 5, the three seeds and three starting conditions (ordinary CFO, three and six prepared starts). This gives 1,242 libraries of 15 trials. Each pair used the same predictions. The accelerated method could reuse the losses already measured by FLAML. We alternated call order, made three measurements per method and summed the median time per library.

| Measure | Libraries | Original selection | Accelerated selection | Original time divided by accelerated time |
| --- | ---: | ---: | ---: | ---: |
| Binary ROC AUC | 414 | 46.467 s | 6.667 s | 6.97× |
| Log loss | 414 | 41.746 s | 3.604 s | 11.58× |
| RMSE | 414 | 7.703 s | 0.741 s | 10.39× |
| All | 1,242 | 95.916 s | 11.012 s | **8.71×** |

All 1,242 selection sequences, retained prefixes, member identifiers and weights agreed exactly. The largest observed absolute difference was zero for both validation and archived test scores. These timings exclude model training, file access and test prediction. The [individual measurements](parity.csv) cover the pinned environment and unweighted folds. Weighted and unsupported inputs use the reference selector.

## How well did the votes predict new rows?

We averaged the three test scores within each dataset. A practical win requires an AUC increase greater than 0.001 or a reduction in log loss or RMSE greater than 1% relative to the comparator. A practical loss uses the opposite change. Smaller differences are ties. These thresholds describe changes we chose to count. They provide no test of statistical significance.

All experimental voting variants below include acceleration. The accelerated control also enables exact early exit for label requests. Scores for classifiers always use complete probabilities. The integrated version uses ensemble guidance, correction where supported, 20 bootstrap draws and a static cost policy.

| Method | Raisin AUC ↑ | Taxi AUC ↑ | Date log loss ↓ | Digit log loss ↓ | Sales RMSE ↓ | Weight RMSE ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Native stack | 0.906667 | 0.640823 | 1.309935 | 0.215272 | 12.345708 | 14.614359 |
| Original vote | 0.909547 | 0.633880 | 0.344322 | 0.070263 | 14.332457 | 14.624175 |
| Accelerated vote | 0.909547 | 0.633880 | 0.344322 | 0.070263 | 14.332457 | 14.624175 |
| Ensemble guidance | 0.910206 | 0.627808 | 0.313961 | 0.121391 | 14.379022 | 14.658517 |
| Guidance with diversity | 0.910206 | 0.627808 | 0.313961 | 0.121391 | 14.379022 | 14.658517 |
| Iterative weight correction | — | — | 0.342119 | 0.061281 | 14.315436 | 14.631034 |
| Bootstrap vote | 0.909630 | 0.644058 | 0.333900 | 0.070171 | 14.367798 | 14.632539 |
| Cost policy | 0.909712 | 0.626452 | 0.345061 | 0.070263 | 14.243125 | 14.713865 |
| Conditional weights | 0.909300 | 0.633880 | 0.342381 | 0.069999 | 14.275826 | 14.624513 |
| Integrated version | 0.909547 | 0.625416 | 0.310879 | 0.134539 | 14.469138 | 14.813561 |

The next table counts datasets from the perspective of the method in the first column. Each triplet reads **wins / ties / losses**. The correction row covers the four tasks where that optimization is supported. The other rows cover six tasks.

| Method | Against original vote | Against native stack | Fit time relative to accelerated vote on the same tasks |
| --- | ---: | ---: | ---: |
| Native stack | 2 / 1 / 3 | — | 2.06× |
| Original vote | — | 3 / 1 / 2 | 1.18× |
| Accelerated vote | 0 / 6 / 0 | 3 / 1 / 2 | 1.00× |
| Ensemble guidance | 1 / 3 / 2 | 3 / 1 / 2 | 1.12× |
| Guidance with diversity | 1 / 3 / 2 | 3 / 1 / 2 | 1.10× |
| Iterative weight correction | 1 / 3 / 0 | 2 / 1 / 1 | 1.12× |
| Bootstrap vote | 2 / 4 / 0 | 4 / 1 / 1 | 2.18× |
| Cost policy | 0 / 5 / 1 | 3 / 1 / 2 | 1.07× |
| Conditional weights | 0 / 6 / 0 | 3 / 1 / 2 | 1.05× |
| Integrated version | 1 / 2 / 3 | 3 / 0 / 3 | 3.85× |

### Why the stack comparison needs a second look

The native stack trained a logistic regression for classification and RidgeCV for regression. The classifier received the original features alongside the base predictions on three datasets. On those three datasets the native fit emitted a convergence warning for every seed, nine warnings across the twelve classification fits. A warning means the optimizer stopped before satisfying its convergence criterion. A score from that fit may understate what the same stacking approach can achieve.

For a separate **post-hoc sensitivity check**, we repeated all twelve classification fits. The final estimator applied a standard scaler to its inputs and then fitted logistic regression with a maximum of 2,000 iterations. All 15 proposed configurations, base learner names, original feature passthrough choices and outer partitions matched each original run. The new fits emitted zero convergence warnings. We changed two settings together, so we cannot assign the improvement to either setting alone.

| Classification task | Native stack | Stack with scaling and higher limit | Bootstrap vote | Bootstrap compared with adjusted stack |
| --- | ---: | ---: | ---: | --- |
| Raisin AUC ↑ | 0.906667 | 0.910453 | 0.909630 | Tie |
| Taxi AUC ↑ | 0.640823 | 0.638107 | 0.644058 | Win |
| Date log loss ↓ | 1.309935 | 0.168122 | 0.333900 | Loss |
| Digit log loss ↓ | 0.215272 | 0.044129 | 0.070171 | Loss |

The original vote tied on raisins and lost the other three comparisons with the adjusted stack. Bootstrap won on taxi tips, tied on raisins and lost on dates and digits. The classification comparison is sensitive to the final learner. A future study should fix both stacking controls before looking at new test data. [Diagnostic runs and iteration counts](stack_check.csv) are separate from the main pilot.

## Where did the gains and costs come from?

| Method | Fits | Total fit time | Median fit | Total selection time | Median distinct members | Median predictor bytes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Native stack | 18 | 16.75 s | 0.692 s | — | 3 | 150,377 |
| Original vote | 18 | 9.62 s | 0.445 s | 1.69 s | 5 | 271,661 |
| Accelerated vote | 18 | 8.13 s | 0.347 s | 0.25 s | 5 | 271,661 |
| Ensemble guidance | 18 | 9.08 s | 0.415 s | 0.24 s | 6 | 364,801 |
| Guidance with diversity | 18 | 8.92 s | 0.399 s | 0.26 s | 6 | 364,801 |
| Iterative weight correction | 12 | 7.51 s | 0.516 s | 1.07 s | 3 | 299,724 |
| Bootstrap vote | 18 | 17.73 s | 0.837 s | 8.33 s | 9 | 468,325 |
| Cost policy | 18 | 8.71 s | 0.404 s | 0.52 s | 1 | 162,510 |
| Conditional weights | 18 | 8.51 s | 0.378 s | 0.41 s | 5 | 271,661 |
| Integrated version | 18 | 31.31 s | 1.284 s | 22.24 s | 2 | 164,104 |

Total fit time includes search, measurement overhead, selection and final training. It is the sum of elapsed times for individual fits running in parallel workers. Ratios divide totals over the same tasks. Larger jobs have more influence. The stack has no separate Caruana selection timer. Its search timer ends before stacking. The adapter's search timer includes FLAML's own refit of the individual winner. Compare total fit times across procedures. The byte counts measure the serialized fitted vote or stack alone, excluding common FLAML preprocessing and history. The stack count excludes its final learner. Median byte counts are rounded to the nearest byte.

- **Guidance changed the search.** The first nine dispatched configurations matched stacking in every block. Of 108 directed slots, 104 produced distinct configurations absent from the corresponding stack search, counting within each block. Guidance helped on date varieties but hurt on taxi tips and pen digits. The diversity bonus changed feedback on 37 directed trials. It changed zero proposals relative to ordinary ensemble guidance and all their test predictions matched. A more complex diversity predictor remains untested.
- **Correction changed membership.** In two of twelve runs, a previously selected member was removed. The practical gain was on pen digits, where log loss fell from 0.070263 to 0.061281. Correction uses a continuous objective, so the two AUC tasks were excluded.
- **Bootstrap improved taxi AUC and date log loss.** All 360 draws were usable and had scorable omitted rows. The average share of validation rows scored at least once outside a draw was 99.99%. The median number of refitted members rose from five to nine. The additional selection work and larger vote matter for both training and serving.
- **A lower-cost vote can sacrifice accuracy.** The policy allowed 0.001 AUC, 0.01 log-loss units or 1% of the training target's standard deviation in RMSE. These are absolute validation tolerances. We applied no hard resource cap in the pilot. Ten of eighteen chosen votes had one member. Total serialized bytes fell about 42% and the sum of warm one-row latencies fell about 36% versus the original vote. Taxi AUC fell from 0.633880 to 0.626452. The costs used to choose the vote are estimates from validation models. The measurements here use the refitted predictors.
- **Conditional weights seldom changed the outcome.** The internal check accepted them in six fits. Ten failed to improve cross-fitted validation scores and two had only one member. No task crossed the practical margin in either direction.
- **The integrated version often discarded expensive work.** The cost policy kept the final bootstrap mixture in only one of eighteen fits. The others chose individual models or prefixes of the reference sequence. Combining every stage is a poor starting point in this pilot.

### Can labels be predicted sooner?

All 6,840 classification decisions in the main pilot equaled the class with the highest full-vote probability. Early exit avoided 18,497 of 29,100 possible model-by-observation evaluations (63.6%). The following times compare label requests on the same fitted accelerated model. Each run used one warm-up and the median of five calls. The table gives the median across twelve runs. The larger batch used 90 rows on raisins and dates, and 100 on taxi tips and digits.

| Rows requested | Full probabilities then highest class | Early label decision | Runs where early exit was faster |
| --- | ---: | ---: | ---: |
| One | 3.92 ms | 3.15 ms | 10 of 12 |
| Up to 100 | 4.14 ms | 4.16 ms | 5 of 12 |

Filtering unresolved rows can offset the saved work on batches. Measure the actual request size. The complete probability calculation is unchanged.

### How optimistic is choosing the best procedure on the same sample?

After all choices were fixed, we used held-out predictions of the single winner, original vote and stack for a retrospective resampling diagnostic. Across 360 draws the sampled rows favored the single model 94 times, the vote 136 times and the stack 130 times. In all 18 blocks, the apparent score from choosing and evaluating a winner on the same rows was better than the average score on rows omitted from the bootstrap draws. This illustrates the risk of picking the procedure on a test sample. It cannot correct for earlier search or estimate future performance independently.

## Separate cross-validation checks

We ran three additional blocks with three internal folds, one seed (42) and the same outer partition as before. They verify the implementation across folds. They contribute nothing to the six-task win counts above.

| Method | Raisin AUC ↑ | Date log loss ↓ | Sales RMSE ↓ |
| --- | ---: | ---: | ---: |
| Native stack | 0.907160 | 1.309935 | 12.486099 |
| Original and accelerated votes | 0.896296 | 0.299748 | 13.798899 |
| Ensemble guidance with or without diversity | 0.905185 | 0.311388 | 14.035337 |
| Iterative weight correction | — | 0.300365 | 13.806149 |
| Bootstrap vote | 0.902222 | 0.301503 | 13.699403 |
| Cost policy | 0.902222 | 0.301959 | 13.788593 |
| Conditional weights | 0.896296 | 0.299748 | 13.798899 |
| Integrated version | 0.905679 | 0.314456 | 13.427594 |

The two classification stacks also produced convergence warnings here. The scaled-stack diagnostic covered the main holdout comparison only. The original and accelerated votes had identical test predictions in all 21 blocks. All 203 fits completed their 15 trials. Each guided search executed six directed trials.

## Inspect or reproduce

The [raw pilot archive](pilot.jsonl.gz) has one JSON object per block, including source and dependency fingerprints, dispatched guided trials, prediction digests, selected weights, bootstrap and cost details, convergence warning counts and early-exit measurements. [Individual fits](pilot.csv), [task averages](tasks.csv) and [paired comparisons](comparisons.csv) are available as CSV. In comparisons, the raw counts use only numerical tolerance. The practical counts use the stated margins. The accelerated classifier uses early exit for latency measurements.

From the repository root on Linux, use the pinned Python 3.12 environment. The report command validates the saved evidence, regenerates the task and comparison CSV files and prints timing and diagnostic summaries. It requires no new training.

```bash
python -m pip install -c benchmark-constraints.txt -e '.[benchmark,test]'
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 PYTHONHASHSEED=0
python -m benchmarks.improvements.report
```

For fresh measurements use a separate checkout with an empty local cache. Keep the published manifests and the original specialist results in place. The first two commands below build the local trial libraries used only for the selector replay. Only load pickle files you trained yourself. The pilot and sensitivity check train directly from the data. The pilot resumes complete blocks under a fingerprint of its code, settings, dependencies and data manifests. A rerun overwrites the corresponding measurement files in this checkout. Timing, cost-based choices and resulting scores can vary by machine.

```bash
python -m benchmarks.specialists.collect dev
python -m benchmarks.specialists.collect large
python -m benchmarks.improvements.parity --repeats 3
python -m benchmarks.improvements.pilot
python -m benchmarks.improvements.report
python -m benchmarks.improvements.stack_check
```
