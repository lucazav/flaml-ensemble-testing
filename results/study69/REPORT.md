# When does a change to Caruana voting help?

**The most useful change for FLAML is the accelerated selector.** At 15 trials it reproduced the original vote's predictions exactly on all 414 train/test cases and reduced total fitting time by 20.8%. With a common allowance for training, it afforded 31.7 trials on average, compared with 23.1 for the original selector. When allowed to spend the saving on more search, it beat the original vote on 19 datasets, tied on 40 and lost on 10.

**The study does not establish that a vote consistently beats stacking.** At matched total time the accelerated vote beat the native stack on 31 of 69 datasets, tied on 15 and lost on 23. Against a stack with a standardized final logistic regression it won 21 of 46 classification tasks, tied on 11 and lost on 14. Both comparisons remain uncertain after accounting for the variation across datasets. Binary classification favored stacking more often. Multiclass classification favored voting more often.

**The budget changes the decision about bootstrap voting.** At 15 trials, averaging 20 bootstrap selections improved on the accelerated vote on 18 datasets and lost on 12. At matched total time it improved on 11 and lost on 25. Much of its training allowance went to repeated selection and refitting more members. The bootstrap vote could explore only 13.0 configurations on average.

[Open the offline explorer](explore.html) · [Inspect all 69 sources](sources.csv) · [See the frozen protocol](../../benchmarks/study69/PROTOCOL.md) · [Rebuild the study](../../benchmarks/study69/README.md)

## Study design

We tested the eight changes in the [user guide](../../docs/ensemble-options.md) on the same 60 datasets from the [original panel](../independent/frozen.json) and the nine from the [larger follow-up](../specialists/large.json). The panel contains 23 binary classification, 23 multiclass classification and 23 regression tasks. The [source table](sources.csv) gives every dataset name, original link, prediction target, size, number of features and split identifiers. The data include OpenML, UCI, Rdatasets and other public sources. All 69 datasets were already known to us. The [pilot](../improvements/REPORT.md) influenced this design. This is a development study.

For each dataset we reused outer folds 0 and 5, with seeds 42, 137 and 2026 on each fold. A fold is a part of the original dataset that supplied test rows. The seed changes the search and internal sampling while keeping those test rows fixed. The six cases for a dataset are related. We averaged their scores first and counted the dataset once. A task with 30,000 observations therefore has the same influence on the win count as one with 300.

All methods used the same three initial configurations, one each for Random Forest, Extra Trees and LightGBM. FLAML 3.1.0 then used round-robin Cost-Frugal Optimization (CFO), with 4–128 trees per configuration and a 20% internal holdout. The test data stayed outside training, selection and budget matching. We measured four parallel workers with one numerical thread per worker.

| Procedure in the report | What changed |
| --- | --- |
| Native stack | FLAML combined learner predictions through its standard final estimator, using logistic regression for classification and RidgeCV for regression. |
| Scaled stack | For classification we standardized inputs to the final learner and allowed logistic regression 2,000 iterations. This is a separate control. |
| Original vote | Caruana selected a sequence from the fitted trials. Selection counts in the best prefix gave the weights. |
| Accelerated vote | The same rule used faster scoring. We also verified early class decisions against full probabilities. |
| Ensemble guidance | The last 40% of trial slots, subject to warm-up, sought models that improved a fixed reference vote. |
| Guidance with diversity | Positive contributions could receive a bounded reward for making different errors. |
| Iterative weight correction | As members entered, the selector could move weights between them or remove one. This requires log loss or RMSE. |
| Bootstrap vote | We repeated selection on 20 resampled validation sets and averaged the weights, including zeros. |
| Cost policy | The method could choose a smaller static vote within a validation tolerance, using estimated latency, storage and refit time. |
| Conditional weights | An internal cross-fitting check could accept a weighting function that changes with each observation. |
| Integrated version | Guided search, correction when supported, 20 bootstrap draws and cost selection ran in sequence. |

All experimental votes use acceleration. To isolate one change, compare it with the accelerated vote. To isolate the diversity bonus, compare it with ordinary guidance. The integrated version tests several changes together. It cannot isolate any one of them.

## What changed when each method had 15 trials?

Each cell gives the number of datasets where the row method **won / tied / lost** against the column method. A higher AUC wins. Lower log loss or RMSE wins. We count differences of at most 0.001 AUC or 1% of the comparator's error as ties. The counts use the six-run average for each dataset.

| Method | Against native stack | Against scaled stack | Against accelerated vote | Total fit seconds | Median members |
| --- | ---: | ---: | ---: | ---: | ---: |
| Native stack | — | — | — | 237.27 | 3 |
| Scaled stack | 18 / 9 / 19 | — | — | 160.13 | 3 |
| Original vote | 33 / 11 / 25 | 19 / 8 / 19 | 0 / 69 / 0 | 150.30 | 5 |
| Accelerated vote | 33 / 11 / 25 | 19 / 8 / 19 | — | 119.10 | 5 |
| Ensemble guidance | 28 / 12 / 29 | 20 / 5 / 21 | 10 / 37 / 22 | 129.31 | 5 |
| Guidance with diversity | 28 / 12 / 29 | 20 / 5 / 21 | 10 / 37 / 22 | 130.33 | 5 |
| Iterative weight correction | 24 / 10 / 12 | 12 / 4 / 7 | 2 / 44 / 0 | 96.03 | 3 |
| Bootstrap vote | 30 / 14 / 25 | 21 / 9 / 16 | 18 / 39 / 12 | 273.64 | 11 |
| Cost policy | 26 / 13 / 30 | 17 / 9 / 20 | 5 / 39 / 25 | 134.69 | 1 |
| Conditional weights | 32 / 11 / 26 | 19 / 8 / 19 | 1 / 65 / 3 | 121.84 | 5 |
| Integrated version | 23 / 14 / 32 | 17 / 8 / 21 | 9 / 29 / 31 | 577.70 | 1 |

**Read the denominators first.** The scaled stack covers 46 classification tasks. Weight correction supports 23 multiclass and 23 regression tasks. Their intersection is the 23 multiclass tasks. All other methods cover all 69 tasks. Total fit seconds include six fits per eligible dataset, so the two 46-task totals are for different panels. For a cost comparison on common tasks, the scaled stack used 0.99 times the corresponding native stack time and correction used 1.11 times the corresponding accelerated vote time. Stack member counts exclude the final learner.

### Separating the effects

**Acceleration preserved the result.** The original and accelerated selectors agreed on the entire selection order, member identities, weights, validation score and outer test predictions in all 414 fits per method. Selection time fell from 33.64 to 3.98 seconds in total, a factor of about 8.4. The reduction in complete fit time was 20.8%. Acceleration alone does not improve a prediction when all 15 trials and their weights are the same. The time comparison tests the value of spending that saving on search.

**Correction won twice against the same underlying vote.** Its 24 wins against the native stack include gains already present in the ordinary vote. Compared directly with the accelerated vote, correction reduced pen-digit log loss from 0.07073 to 0.06718 and fish-weight RMSE from 47.76 to 47.22. The other 44 changes were practical ties. Its strong record against the stack cannot be attributed entirely to correcting the weights.

**Bootstrap was less consistent than the pilot suggested.** At 15 trials it improved 18 datasets against accelerated voting, tied on 39 and lost on 12. It used 2.30 times as much fitting time. A typical vote contained 11 distinct configurations instead of five. The practical outcome changed from a win under one seed to a loss under another seed on 18 datasets when we averaged the two folds for each seed. The six-run aggregate matters.

**Guidance and local weighting changed little for the better.** Guidance lost more tasks than it won against the accelerated baseline. Adding the diversity bonus produced 69 practical ties with ordinary ensemble guidance. Only four conditional-weight outcomes crossed a practical threshold. The cost policy usually favored a very small vote. That can matter for deployment, but it gave up predictive quality on 25 tasks. This study did not measure production latency or resident memory.

### Why include both stacks?

On a classification task FLAML can supply the base predictions and the original features to a final logistic regression. Those inputs may have very different scales. We used the same search settings and changed the final learner to a pipeline that standardizes its inputs and permits up to 2,000 optimizer iterations. In all 276 paired fixed-trial classification fits the stack searches proposed the same configurations and made the same choice about passing the original features through.

The native stack emitted convergence warnings on 118 classification fits. The scaled stack emitted none. Despite this, the scaled stack beat the native stack on 18 datasets, tied on nine and lost on 19. Pen-digit log loss fell from 0.20584 to 0.05110. For thoracic surgery, AUC fell from 0.63690 to 0.61250. A warning indicates a numerical issue to investigate. Removing a warning carries no guarantee about performance on new observations.

| At least one native convergence warning across the six fits | Datasets | Scaled stack wins | Ties | Native stack wins |
| --- | ---: | ---: | ---: | ---: |
| Yes | 21 | 14 | 1 | 6 |
| No | 25 | 4 | 8 | 13 |

This warning breakdown is exploratory. We looked at it after the fixed-trial results. It suggests validating both choices when warnings appear. It does not evaluate an automatic rule for selecting a stack, and the scaled pipeline changes two settings at once.

## What changed when total training time was matched?

The allowance for each dataset was the **sum of six native stack fits at 15 trials**. The timer covered preprocessing, search, validation, cost profiling when enabled, selection, training of the single incumbent, additional full-data member refits and stack fitting as applicable. It excluded data download, test prediction and writing results. We ran additional complete fits with different trial limits. The scheduler used elapsed seconds and trial counts only. We then joined the selected counts to their test scores. Replaying all 644 schedules reproduced the choices.

This is an offline comparison of total resources across six runs. For example, an unusually expensive fit with one seed can be balanced by a cheaper fit with another seed. This procedure cannot guarantee a fixed deadline for a single call to AutoML. The additional work required to find matching durations is reported separately.

### Results on the prespecified allowance

Each triplet means **wins / ties / losses** for the row method. We retained a dataset for a pair if the larger six-run cost divided by the smaller was at most 1.05. We also required the pooled ratio to be at most 1.02. Every reported comparison below met the pooled criterion. All eligible datasets met the per-dataset criterion except for the integrated version on two tasks. Trial counts in the final column average the six runs across each method's full applicable panel, including both timing misses.

| Method | Against native stack | Against scaled stack | Against accelerated vote | Mean trials |
| --- | ---: | ---: | ---: | ---: |
| Native stack | — | — | — | 15.0 |
| Scaled stack | 18 / 9 / 19 | — | — | 15.5 |
| Original vote | 33 / 12 / 24 | 21 / 8 / 17 | 10 / 40 / 19¹ | 23.1 |
| Accelerated vote | 31 / 15 / 23 | 21 / 11 / 14 | — | 31.7 |
| Ensemble guidance | 30 / 15 / 24 | 23 / 7 / 16 | 16 / 32 / 21 | 26.4 |
| Guidance with diversity | 32 / 12 / 25 | 25 / 5 / 16 | 13 / 32 / 24 | 26.4 |
| Iterative weight correction | 24 / 11 / 11 | 15 / 3 / 5 | 7 / 30 / 9 | 26.3 |
| Bootstrap vote | 28 / 14 / 27 | 17 / 9 / 20 | 11 / 33 / 25 | 13.0 |
| Cost policy | 27 / 13 / 29 | 19 / 7 / 20 | 5 / 34 / 30 | 22.9 |
| Conditional weights | 32 / 13 / 24 | 23 / 8 / 15 | 11 / 50 / 8 | 31.0 |
| Integrated version | 22 / 12 / 33 | 12 / 4 / 28 | 12 / 17 / 38 | 7.3 |

¹ The table reverses the counts for the prespecified accelerated-versus-original contrast. The 1% relative loss threshold for that contrast uses the original vote as the denominator.

The native stack used 237.27 seconds in total on the 69 tasks. The original, accelerated and bootstrap votes used 237.15, 236.91 and 237.35 seconds respectively. The scaled stack used 161.71 seconds across the 46 classification tasks, compared with 161.72 seconds for the native stack on those same tasks. The [resource table](resources.csv) gives the measured durations and distribution of trial counts. A ratio for a single task can be inspected in the [dataset table](datasets.csv).

**How close were individual fits?** Across the 3,864 non-anchor case selections, the median absolute difference from that case's native stack time was 8.3%. The 5th and 95th percentiles of the ratio were 0.64 and 1.26. The comparisons are consequently stronger evidence about aggregate training spend than about an individual deadline.

### Two small datasets reached the minimum of three trials

Even the three prepared starts and subsequent ensemble work exceeded the standard allowance for the integrated version on two tasks. The full primary results retain both observations in the unfiltered time table. Including them gives 23 / 12 / 34 against the native stack, with two unequal budgets. The table above excludes both from the matched comparisons involving that version.

| Task | Native allowance | Integrated fit total | Excess | New common allowance in the separate check |
| --- | ---: | ---: | ---: | ---: |
| Legal cases, b11, 264 rows | 0.802 s | 0.868 s | 8.3% | 1.717 s |
| Cuckoo egg hosts, m20, 120 rows | 0.899 s | 1.138 s | 26.6% | 1.843 s |

We then [specified a supplementary check](../../benchmarks/study69/SUPPLEMENT.md). On those two tasks, all eligible methods received the time of six native stacks with 30 trials each. The other 67 tasks kept their original allocations. **All eligible comparisons on this supplemented panel met the time criteria.** The largest per-dataset discrepancy was 2.71% and the largest pooled discrepancy for a full comparison was 0.26%. The accelerated vote remained at 31 / 15 / 23 against the native stack and 21 / 11 / 14 against the scaled stack. The integrated version scored 23 / 12 / 34 and 13 / 4 / 29 respectively. The bootstrap vote scored 27 / 15 / 27 and 17 / 9 / 20. See the [complete supplemental table](supplement/comparisons.csv) and [126 replacement rows](supplement/replacement.csv). This check was designed after observing the timing misses. It is separate from the primary statistical tests.

## When should an analyst try each approach?

The comparisons below use the original matched-time design. Every cell compares an accelerated vote with a stack, on 23 datasets of the specified type. Higher binary ROC AUC means better separation of positive from negative cases. Lower multiclass log loss means the probabilities assigned to the true classes were better. Lower regression RMSE means smaller errors in the target's units.

| Task type | Against native stack | Against scaled stack | Practical starting point |
| --- | ---: | ---: | --- |
| Binary classification | 8 / 3 / 12 | 6 / 7 / 10 | Include stacking. Compare the scaled version on a separate validation sample if inputs have very different units or fitting warns about convergence. |
| Multiclass classification | 14 / 4 / 5 | 15 / 4 / 4 | Include the accelerated vote. Compare a stack with a properly configured final learner. |
| Regression | 9 / 8 / 6 | Not applicable | Compare accelerated voting and the native stack on the intended error measure. There is little separation on many tasks. |

A large win count against a stack can reflect the strengths of the underlying vote. For example, correction beat the scaled stack on 15 of 23 multiclass tasks. The accelerated vote without correction also won 15. Across its 46 eligible tasks, correction scored 7 / 30 / 9 against accelerated voting. The extra optimization did not establish a general advantage.

The 20-draw bootstrap traded search for stability. Its matched-time median was 11 configurations, compared with 30 for accelerated voting. The standalone bootstrap used all 8,280 requested draws, of which 8,252 also had enough excluded observations to score. Against accelerated voting the counts were 7 / 4 / 12 for binary classification, 3 / 14 / 6 for multiclass classification and 1 / 15 / 7 for regression. That outcome merits testing a smaller number of draws before adopting a 20-draw policy under a short deadline.

**Avoid switching every feature on together.** Only 203 of 414 time-allocated integrated runs reached the guided phase. The cost policy retained the final bootstrap mixture in 19 runs and returned a single model in 255. In the fixed-trial comparison the diversity reward changed 544 trial feedback values and only four of 414 search sequences. Three sets of test predictions changed. The conditional rule was accepted on 100 of 414 fixed-trial fits and 81 of 414 time-allocated fits.

Early label decisions preserved the full vote's class labels throughout. At 15 trials they skipped 217,235 of 467,925 possible model-by-observation evaluations. At matched time they skipped 247,764 of 575,860. This measures operations avoided. Application latency depends on batch size and hardware. See the [stage counts](stages.json).

## Uncertainty and limits

The analysis treats datasets as the units of comparison. The net win rate is the fraction of all datasets won minus the fraction lost, counting ties in the denominator. The 95% intervals below resample datasets within metric groups 10,000 times. They describe the variation in the practical win counts. The paired Wilcoxon tests use the signs and magnitudes of score changes in units of the practical thresholds. They answer a different question. We adjusted across the 18 prespecified comparisons of votes against stacking using Holm's method.

| Matched-time contrast | Eligible pairs used | Net win rate | 95% interval | Holm-adjusted p |
| --- | ---: | ---: | ---: | ---: |
| Accelerated vote vs native stack | 69 / 69 | +11.6% | −7.2% to +31.9% | 1.000 |
| Accelerated vote vs scaled stack | 46 / 46 | +15.2% | −8.7% to +37.0% | 1.000 |
| Bootstrap vs native stack | 69 / 69 | +1.4% | −17.4% to +21.7% | 1.000 |
| Bootstrap vs scaled stack | 46 / 46 | −6.5% | −28.3% to +17.4% | 1.000 |
| Correction vs native stack | 46 / 46 | +28.3% | +4.3% to +50.0% | 0.398 |
| Integrated version vs scaled stack | 44 / 46 | −36.4% | −61.4% to −9.1% | 0.023 |

Only the last of the 18 tests fell below 0.05 after adjustment. It favored the scaled stack. No voting variant demonstrated statistically reliable superiority to either stacking control under that criterion. The correction comparison with the native stack had an unadjusted p-value of 0.023 and an adjusted value of 0.398. The [comparison file](comparisons.csv) includes all results and coverage.

For accelerated voting against native stacking the counts by seed were 35 / 11 / 23, 30 / 15 / 24 and 30 / 13 / 26. Nine datasets changed from a practical win with one seed to a loss with another. Against scaled stacking, 17 datasets changed direction. Each seed result averages two test folds. The time matching applies to all six fits together. The per-seed table is a sensitivity check.

On the nine additional larger datasets, accelerated voting scored 4 / 3 / 2 against native stacking and 2 / 1 / 3 against the scaled stack on the six classification tasks. This is an exploratory subset. It is too small to recommend a method based on table size. Some datasets also contain repeated predictor patterns, and the same datasets informed prior experiments.

## Evidence and reproduction

The main study measured 9,249 complete fits. The two comparisons use 8,556 rows representing 7,260 distinct selected fits. Some 15-trial fits serve both regimes. A further 1,989 measurements were used only to calibrate time. The separate allowance check required 188 additional fits. The research overhead of calibrating the time comparison is excluded from the selected methods' training cost.

- [Individual selected runs](runs.csv), [paired dataset results](datasets.csv), [seed results](seeds.csv) and [exploratory groups](subgroups.csv)
- [Complete measurement archive](probes.jsonl.gz), [time schedules](schedule.jsonl.gz), [audit](audit.json) and [environment](environment.json)
- [Reproduction commands and file definitions](../../benchmarks/study69/README.md) and [implementation plan](../../docs/ensemble-improvements-plan.md)

The strongest case for an upstream change is faster selection with a reference fallback and explicit parity tests. The accuracy comparisons support offering weighted voting as an option with transparent trade-offs. They do not support replacing the standard stack by default.
