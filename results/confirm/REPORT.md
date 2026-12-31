# Independent validation of accelerated Caruana voting and two FLAML stacks

[Interactive results](explore.html) · [All 36 datasets and their scores](DETAILS.md) · [Protocol](../../benchmarks/confirm/PROTOCOL.md) · [Reproduction guide](../../benchmarks/confirm/README.md)

**For a multiclass application with a limited training budget, try accelerated Caruana alongside native FLAML stacking.** On this new panel the vote used about half the fit time at 15 trials. Given the same total fit time, it evaluated more configurations and achieved the lowest average multiclass log loss. The results support offering it as an option. No comparison met all the criteria we set in advance for recommending it as a generally superior replacement.

The panel contains **27 multiclass and nine binary datasets** that were outside our earlier experiments. Three seeds and two test partitions gave six paired cases per dataset. All three methods completed both comparisons on every dataset. We kept the earlier implementation unchanged and specified the primary tests before training. No dataset was dropped after training began.

## Multiclass classification was the primary question

Log loss measures the quality of predicted probabilities. It penalizes a model heavily if it gives the true class a probability close to zero. A lower value is better. A reduction in log loss does not translate directly into the percentage of records classified correctly.

We averaged six test scores per method on each dataset, then averaged the 27 dataset means with equal weight. For a practical win the vote had to reduce a stack's loss by **more than 1%** of that stack's own loss. A rise of more than 1% counted as a loss. Everything in between counted as a tie. For instance, starting at 0.500, the vote must score below 0.495 to win. A score of 0.497 is a practical tie.

| Budget | Vote mean loss | Native stack mean loss | Scaled stack mean loss | Vote wins / ties / losses vs native | Vote wins / ties / losses vs scaled |
| --- | ---: | ---: | ---: | ---: | ---: |
| 15 trials per fit | 0.84879 | 0.91751 | 0.93891 | 12 / 7 / 8 | 11 / 9 / 7 |
| Matched total fit time | 0.84023 | 0.91751 | 0.93997 | 14 / 6 / 7 | 14 / 7 / 6 |

The two sets of 14 wins at matched time overlap. The vote beat **both** stacks on 12 datasets, lost to both on six and tied both on four. On four others it beat one and tied the other. On the remaining dataset it tied one and lost to the other. At 15 trials it beat both on ten datasets and lost to both on six.

The [previous 69-dataset study](../study69/REPORT.md) included 23 multiclass tasks. At matched time the vote won 14, tied four and lost five against native stacking on those tasks. Against scaled stacking it won 15, tied four and lost four. On the new 27 the direction remained favorable, with fewer wins as a proportion of the datasets. We kept the two panels separate because the earlier results motivated this validation.

### How large and consistent were the improvements?

Positive differences below mean the vote improved on the stack. Each difference is the stack's mean loss minus the vote's mean loss on one dataset. The median describes the middle dataset after sorting these paired differences. Net wins are wins minus losses divided by all 27 datasets, including ties.

| Budget | Control | Mean difference [95% interval] | Median difference | Net wins [95% interval] | Raw p | Holm-adjusted p |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 15 trials | Native | 0.06872 [0.00388, 0.18207] | 0.00285 | 14.8% [−18.5%, 48.1%] | 0.16981 | 0.18113 |
| 15 trials | Scaled | 0.09013 [0.01818, 0.18613] | 0.00708 | 14.8% [−14.8%, 44.4%] | 0.09056 | 0.18113 |
| Matched time | Native | 0.07728 [0.01027, 0.19236] | 0.00611 | 25.9% [−7.4%, 55.6%] | 0.02623 | 0.07869 |
| Matched time | Scaled | 0.09974 [0.02661, 0.19526] | 0.01395 | 29.6% [0.0%, 59.3%] | 0.01038 | **0.04151** |

The strongest result was against scaled stacking at matched time. Its adjusted p-value was below 0.05. The lower endpoint of the interval for net wins was **exactly zero**. The predeclared rule required a strictly positive lower endpoint as well as a positive mean difference, an adjusted p-value below 0.05, complete coverage and the time checks. Against native stacking, the adjusted p-value was 0.07869 and the interval for net wins included negative values. Neither comparison at 15 trials passed the adjusted test. A lack of confirmation leaves uncertainty about superiority and does not establish equivalence.

The intervals and tests answer different questions. For the intervals we resampled whole datasets 10,000 times with replacement, using seed 2026 and keeping the six cases together. The mean is sensitive to the size of a few large gains. The net win fraction uses only the direction of changes beyond the practical threshold. The two-sided Wilcoxon signed-rank test uses the signs and ranks of the absolute paired loss differences. Holm adjustment controls the family of four tests. The percentile intervals are individual intervals. They reflect variation within this curated collection and cannot account for which tasks were available to sample.

### A few datasets contributed much more than others

| Matched-time example | Vote loss | Native loss | Scaled loss | What happened |
| --- | ---: | ---: | ---: | --- |
| Cardiologist ECG diagnosis | 0.94761 | 2.35046 | 1.81460 | Voting reduced loss by about 60% against native stacking and 48% against scaled stacking. |
| Forensic glass types | 0.66026 | 0.89289 | 1.01122 | The vote improved over both controls. |
| LEGO set theme | 1.02742 | 1.20537 | 1.26093 | The vote improved even though the native stack had no convergence warnings. |
| US stated vehicle choice | 1.50834 | 1.51660 | 1.52228 | Both differences stayed inside the tie threshold. |
| Flavia leaf species | 0.07723 | 0.04442 | 0.00459 | Both stacks performed better. Scaled stacking gave the lowest loss. |

The ECG task alone accounted for about 67% of the sum of the vote's signed matched-time improvements against native stacking. Its advantage appeared on all six ECG fits. Omitting that one task lowers the average improvement from 0.07728 to **0.02629** against native stacking and from 0.09974 to **0.07023** against scaled stacking. The median improvements on the full panel were smaller still. The direction of the mean survived removing any single dataset.

| Paired mean improvement after leaving out one dataset at a time | Smallest | Largest |
| --- | ---: | ---: |
| 15 trials vs native | 0.01742 | 0.07278 |
| 15 trials vs scaled | 0.06062 | 0.09636 |
| Matched time vs native | 0.02629 | 0.08151 |
| Matched time vs scaled | 0.07023 | 0.10637 |

### How much did the random seed matter?

Each cell gives wins / ties / losses over 27 datasets for one seed, after averaging its two test folds. A reversal means a dataset gave a practical win with one seed and a practical loss with another. An intervening tie is possible. The timed allocation was matched over all six cases together. The individual seed columns are descriptive.

| Budget and comparison | Seed 42 | Seed 137 | Seed 2026 | Datasets with a reversal |
| --- | ---: | ---: | ---: | ---: |
| 15 trials vs native | 12 / 9 / 6 | 13 / 8 / 6 | 12 / 7 / 8 | 5 |
| 15 trials vs scaled | 13 / 8 / 6 | 12 / 8 / 7 | 13 / 6 / 8 | 6 |
| Matched time vs native | 15 / 8 / 4 | 13 / 8 / 6 | 15 / 5 / 7 | 4 |
| Matched time vs scaled | 15 / 7 / 5 | 14 / 5 / 8 | 15 / 6 / 6 | 6 |

For every seed there were more wins than losses in each primary comparison. At matched time only 14 of 27 datasets gave the same practical outcome for all three seeds against native stacking. The count was also 14 against scaled stacking. A single split and seed can therefore give a misleading recommendation for a particular application.

## What the time comparison buys

The clock covered preprocessing inside the fit, search, validation, selection and final training. It excluded data loading, test predictions, storage and scoring. The sums below cover the 216 selected fits per method across all 36 datasets. Four processes trained in parallel, each with a single numerical thread. The sums are elapsed fit times added together across jobs.

| Method | Seconds at 15 trials | Seconds at matched budget | Mean trials at matched budget | Median trials | Range | Mean fitted members at matched budget |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Accelerated vote | 79.65 | 160.32 | 33.28 | 35 | 15–56 | 6.34 |
| Native stack | 160.28 | 160.28 | 15.00 | 15 | 15–15 | 2.94 |
| Scaled stack | 162.65 | 160.07 | 15.04 | 15 | 6–27 | 2.94 |

At 15 trials the vote used **50.3% less fit time** than the native stack. It used the remaining capacity in the second comparison to try more configurations. On the 27 multiclass tasks alone the total fit times were 129.71, 129.75 and 129.45 seconds respectively. The vote averaged 34.33 trials there. Its multiclass mean loss fell from 0.84879 at 15 trials to 0.84023. This is a comparison of fitting policies and does not establish a speed advantage at prediction time. The vote usually retained more distinct fitted models.

For each dataset the six native stack fits at 15 trials supplied the reference total. We measured alternative trial counts for the vote and scaled stack and chose complete fits using only stage durations. The [allocation](schedule.json) and [unscored measurement record](probes.jsonl.gz) were committed at `cd3d16d` before scoring. The same 15-trial fit can appear in both comparisons. The native stack always does.

All 108 dataset-level pairs met the 5% time rule. The largest difference was **1.20%**. Across the whole panel the largest difference between any two method totals was **0.16%**, within the 2% rule. Timing differences use the larger duration divided by the smaller, minus one.

**Time matching applies to the whole set of six fits.** Against native stacking, only 61 of 216 voting fits and 131 of 216 scaled stacking fits were within 5% individually. Median individual gaps were 9.60% and 2.93%, respectively. The largest vote-to-native gap corresponded to a factor of 2.56 on Lending Club. The offline schedule can balance slower and faster cases. A production system with a strict per-request deadline would need a separate evaluation.

The experiment measured 1,025 distinct fits, including 648 at 15 trials and 377 additional calibration fits. Across the two comparison tables there are 1,296 rows, representing 882 distinct selected fits. The remaining 143 measurements took 114.31 fit seconds and were used only to calibrate time. The total including all calibration was 694.76 fit seconds. Those extra measurements are an experimental cost. They must be included when planning the cost of repeating this benchmark.

## What happened to the two stacks?

At 15 trials, scaled stacking beat native stacking on seven multiclass tasks, tied on ten and lost on ten. With the matched budget it won five, tied on 12 and lost on ten. The native final model emitted convergence warnings on 60 of 216 fits, including 42 multiclass fits on seven datasets. The scaled pipeline emitted none. Both stacks used original features alongside predictions on 72 of 216 selected fits under each budget.

The absence of a warning says little by itself about the accuracy of probabilities on new records. On the seven multiclass tasks with native warnings, the scaled stack beat the native one twice and lost five times in each budget comparison. At matched time the vote beat native stacking on five of these seven, tied on one and lost on one. On the 20 without native warnings it won nine, tied five and lost six. The mean advantage over native stacking was 0.25091 with warnings and 0.01650 without. Difficult tasks can differ in many ways, so these numbers do not isolate the effect of a convergence warning.

The acquisition routes also show different patterns. The OpenML group includes only four multiclass tasks. A comparison between groups also compares different kinds of data. Do not select an algorithm based on the website where the data were found.

| Multiclass source group | Datasets | 15 trials vs native | 15 trials vs scaled | Matched time vs native | Matched time vs scaled |
| --- | ---: | ---: | ---: | ---: | ---: |
| Rdatasets | 18 | 9 / 4 / 5 | 8 / 6 / 4 | 10 / 4 / 4 | 11 / 4 / 3 |
| OpenML | 4 | 1 / 2 / 1 | 1 / 2 / 1 | 1 / 2 / 1 | 1 / 2 / 1 |
| UCI mirrors | 5 | 2 / 1 / 2 | 2 / 1 / 2 | 3 / 0 / 2 | 2 / 1 / 2 |

## Secondary check on nine binary datasets

ROC AUC measures how well a classifier ranks positive cases above negative ones. Higher is better. A difference greater than 0.001 in either direction is a practical win or loss. This check is descriptive. It contains only nine datasets and does not test the multiclass hypotheses.

| Budget | Vote mean AUC | Native mean AUC | Scaled mean AUC | Vote vs native | Vote vs scaled | Scaled vs native |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 15 trials | 0.79334 | 0.77929 | 0.79548 | 5 / 1 / 3 | 5 / 1 / 3 | 3 / 3 / 3 |
| Matched time | 0.79819 | 0.77929 | 0.79171 | 5 / 1 / 3 | 5 / 1 / 3 | 3 / 3 / 3 |

At 15 trials the vote beat the scaled stack more often than it lost, yet the scaled stack had a higher average AUC. The sizes of the changes explain why counting wins can give a different ranking. At matched time, semiconductor yield contributed a particularly large gain over native stacking (0.74053 vs 0.58851). On the post-ERCP pancreatitis task native stacking performed better (0.60218 vs 0.55956). These are benchmark results on selected records, with no clinical validation.

Across all 36 tasks, counting only practical outcomes, voting recorded 17 / 8 / 11 against native stacking and 16 / 10 / 10 against scaled stacking at 15 trials. With matched time the counts were 19 / 7 / 10 and 19 / 8 / 9. Scaled versus native stacking recorded 10 / 13 / 13 and 8 / 15 / 13. The totals combine decisions made under the two separate metric rules. Raw AUC and log loss are never averaged together.

## What the experiment measures

An analyst who needs a probability for each possible outcome has two decisions to make. One concerns how to combine the models. The other concerns how much time to give the search for better models. These questions can have different answers, so the study compares the same methods under two separate constraints.

All methods used the same FLAML 3.1.0 setup, the same folds and the same three task-specific starting configurations. These were one Random Forest, one Extra Trees and one LightGBM configuration. Each counted as a trial. Cost-Frugal Optimization (CFO) continued the search with the learner families taking turns and a proposed range of 4 to 128 trees. An internal 20% holdout supported model selection. The two stacks followed identical search configurations at 15 trials. We checked the shared starts for the vote. The experiment compares the complete fitting procedures. It does not isolate a change of weights on a single fixed library.

- **Accelerated Caruana** chooses a sequence of models on the internal validation data. It starts with up to five strong individual trials. At each subsequent step it picks the addition that gives the best combined validation score. It retains the best sequence evaluated along the way, since the final addition can make performance worse. A model can be chosen repeatedly. Its share of selections in the retained sequence determines its weight. Distinct configurations of the same learner can both contribute. This study kept the existing limit of 15 selections, capped by the number of trials, from up to 50 candidates and used full class probabilities. Acceleration changes the calculation of the selection criterion. The [earlier study](../study69/REPORT.md) checked agreement with the original implementation.
- **Native stacking** uses FLAML's own stacking procedure with one worker. It combines predictions from the chosen base learners by fitting a logistic regression. For both stacks, FLAML first passes original predictors to the final model along with the predictions. If that fit encounters certain errors, it can retry using the predictions alone. We recorded which inputs it used.
- **Scaled stacking** uses the same stacking procedure with a standardization step before the final logistic regression. The standardizer learns the center and scale of each input to this final stage. We also raised its iteration limit from 100 to 2,000. The comparison measures those two changes together.

#### What goes into the final logistic regression?

Both stacks first train a second model on base predictions generated by cross-validation. A base learner predicts training rows from a fold it did not use for fitting. These predictions are distinct from the internal 20% holdout used to rank the search trials. With `passthrough=True`, FLAML also sends the prepared feature columns to the final model. If the stack fits without passthrough, the final model uses only the base predictions.

For the native stack we used `ensemble={"n_jobs": 1}`. With a local holdout, an internal validation split and `retrain_full=True`, FLAML deferred the fit of the individual winner. It passed `None` to scikit-learn, which used `LogisticRegression()` with the default 100-iteration solver limit. FLAML can use the retained winner as its final estimator in other settings. In the scaled arm we supplied `make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))` explicitly. The scaler subtracts a training-column mean and divides by its standard deviation where nonzero. For example, a probability and a spending amount in thousands can contribute to the same regression while being expressed on comparable scales. The pipeline applies the same transformation at prediction time.

A solver iteration advances the optimization of the final regression. An AutoML trial evaluates a configuration of a base learner. At 15 AutoML trials, we verified that both stacks evaluated the same configurations on every paired case. The scaler and higher solver iteration limit were introduced together, so the benchmark estimates the effect of the combined change.

### Why these datasets count as new

The [input lock](frozen.json) was committed at `fb64398` before training. The [protocol](../../benchmarks/confirm/PROTOCOL.md) was recorded earlier at `f39e484`. We screened against 113 historical input fingerprints covering 15 portfolio-development datasets, 29 early benchmark datasets and the later 69. We also reviewed names, source collections, reserved identifiers and data hashes. A reordered copy of a table can have a new file checksum, so we compared feature distributions independently of row and column order. These checks cannot exclude all partial overlaps or recodings.

| Acquisition route | Multiclass | Binary | Examples |
| --- | ---: | ---: | --- |
| [Rdatasets](https://vincentarelbundock.github.io/Rdatasets/) | 18 | 4 | Household heating system, British election, films at Cannes, Flavia leaves, mortgage applications |
| [OpenML](https://www.openml.org/) | 4 | 2 | FiveThirtyEight Midwest survey, remote work frequency, Hall of Fame election route, ozone exceedance |
| [UCI](https://archive.ics.uci.edu/) via checksum-checked mirrors | 5 | 3 | Forensic glass, ECG diagnosis, thyroid function, diabetes survey, semiconductor yield |

The [dataset register](DETAILS.md) lists all 36 targets, source links, restrictions, support counts and individual results. The sample contains 68,207 observations after filtering. There are 53,055 multiclass records and 15,152 binary records. Tables range from 205 to 10,000 rows. Multiclass tasks cover 3 to 12 classes. Some tasks use only the better represented original classes or a documented subset of predictors. The diabetes survey uses a fixed random sample of 10,000 respondents. These results apply to the stated tasks. They are not scores on full official suites.

We required at least 12 observations per class and all classes on each test fold. Four datasets use published OpenML folds. The other 32 use ten disjoint stratified folds shuffled with seed 701. Over all ten partitions we rejected tasks where more than 10% of test rows matched a training feature vector exactly. Two UCI candidates in the lock failed this check, soybean field disease (78 of 450) and the poll of older adults (116 of 714). We did not remove matching rows to make these tasks eligible.

For each dataset we used outer folds 0 and 5, each with seeds 42, 137 and 2026. All methods saw the same training and test rows for each case. This gives two distinct test partitions per dataset. Repeating a test partition with three seeds measures variability in fitting. The six cases share data, so they contribute **one** dataset-level observation to the tests. Random folds measure predictions within the sampled populations. They cannot establish performance in future periods, new hospitals or other independent locations.

## How to apply the result

If the goal is accurate probabilities across many classes, give accelerated voting and native stacking the same training allowance on your own data. Keep a separate test set for the final decision. Consider the scaled stack too, especially when the native fit reports convergence problems. Compare predictions directly after the change. Standardization and more iterations eliminated the warnings on this panel, yet there were also tasks where loss increased.

For binary applications this small sample supports keeping both strategies available. If individual training deadlines, memory or prediction speed matter, benchmark those limits directly. This validation concentrated on probability quality and the training budget. It did not compare the ensembles with the best single model, evaluate regressions or determine a rule that can identify the winner before fitting.

For a proposed FLAML contribution, the evidence supports an **optional** accelerated vote. An accurate description is that it was cheaper to fit at the same number of trials and often made effective use of the time saved on this panel. The existing default should remain available. Applications still need to validate the choice.

## Audit trail

The [replication guide](../../benchmarks/confirm/README.md) includes the commands for a fresh run and for offline checks. We replayed all timing choices from measured durations, compared the selected probability arrays to their pre-scoring hashes, and recomputed all 882 scores directly from the source targets. An independent calculation from the case table reproduced the practical counts, signed-rank tests and Holm adjustment for all four primary comparisons.

- [Selected fits](runs.csv), [probability arrays](selected.npz) and [distinct scores](scores.json)
- [Dataset comparisons](datasets.csv), [results by seed](seeds.csv) and [aggregate estimates](comparisons.csv)
- [Resource accounting](resources.csv), [source and warning groups](subgroups.csv) and [source metadata](sources.csv)
