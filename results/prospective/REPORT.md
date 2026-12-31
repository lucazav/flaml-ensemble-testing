# Should FLAML spend more time searching or checking promising models again?

**Keep accelerated Caruana as the first weighted vote to try.** On 50 previously unused datasets, the adaptive procedure won 13 times, tied 24 times and lost 13 times against accelerated Caruana when both had the same total training time. With 15 trials each, adaptive validation had more wins than losses, but its advantage remained uncertain and it used 85.5% more training time.

**Adaptive validation did help when the alternative was checking every candidate again.** Under the matched time budget it won on 19 datasets, tied on 26 and lost on five against that approach. It also beat the best individual model under both budgets. The evidence does not establish an overall advantage over either stacking procedure.

[Explore individual datasets](explore.html) · [Compare every method](TABLES.md) · [Find the data sources](SOURCES.md) · [Reproduce the study](../../benchmarks/prospective/README.md)

## Which findings carried over from the earlier study?

The [earlier experiment](../adaptive/REPORT.md) suggested that we could save time by checking only the models that help with different errors. We kept that method unchanged for the new datasets. The table gives **wins / practical ties / losses for adaptive validation**. Each dataset counts once. A practical win requires an AUC increase greater than 0.001 or a reduction in log loss or RMSE greater than 1%. A loss uses the opposite threshold.

| Question | Earlier 105 datasets | New 50 datasets | Interpretation on the new sample |
| --- | --- | --- | --- |
| Does adaptive beat the best single model at 15 trials? | 72 / 25 / 8 | 36 / 12 / 2 | Yes, the evidence supports an improvement. |
| Does adaptive beat the best single model at matched time? | 63 / 26 / 16 | 31 / 14 / 5 | Yes, even when the single model gets more search trials. |
| Does it beat accelerated Caruana at 15 trials? | 34 / 57 / 14 | 14 / 29 / 7 | The favorable direction persisted. The earlier statistical result did not carry over. |
| Does it beat accelerated Caruana at matched time? | 26 / 46 / 33 | 13 / 24 / 13 | The new sample has the same number of wins and losses. |
| Does it beat unrestricted repeated validation at matched time? | 35 / 50 / 20 | 19 / 26 / 5 | Yes under the primary criteria, with some sensitivity to individual datasets. |
| Does it beat native stacking at matched time? | 50 / 25 / 30 | 25 / 11 / 14 | More wins than losses again, with too much uncertainty for a general claim. |

The old and new panels have different compositions. We did not pool them. The primary tests cover five comparators on the new panel under each budget. Standardized logistic stacking enters this study in place of the earlier five-candidate control. The original implementation of Caruana remains a descriptive reference.

## All ten primary comparisons

The net win rate is the percentage of datasets won minus the percentage lost. For example, 19 wins and five losses over 50 datasets give a net win rate of 28 percentage points. The interval describes uncertainty in that difference. It does not measure a percentage improvement in prediction accuracy.

| Budget | Adaptive compared with | Wins | Ties | Losses | Net win rate, 95% interval | Holm-adjusted p | Evidence of improvement |
| --- | --- | ---: | ---: | ---: | --- | ---: | --- |
| 15 trials | Best single model | 36 | 12 | 2 | +68% [52%, 82%] | 2.52 × 10⁻⁹ | Yes |
| 15 trials | Accelerated Caruana | 14 | 29 | 7 | +14% [−4%, 32%] | 0.515 | Inconclusive |
| 15 trials | Repeat every candidate | 3 | 39 | 8 | −10% [−22%, 2%] | 0.294 | Inconclusive |
| 15 trials | Native stacking | 22 | 10 | 18 | +8% [−16%, 32%] | 0.663 | Inconclusive |
| 15 trials | Standardized stacking | 18 | 7 | 13 | +13.2% [−13.2%, 42.1%] | 0.663 | Inconclusive |
| Matched time | Best single model | 31 | 14 | 5 | +52% [32%, 70%] | 0.0000178 | Yes |
| Matched time | Accelerated Caruana | 13 | 24 | 13 | 0% [−20%, 20%] | 0.954 | Inconclusive |
| Matched time | Repeat every candidate | 19 | 26 | 5 | +28% [10%, 44%] | 0.0381 | Yes |
| Matched time | Native stacking | 25 | 11 | 14 | +22% [−2%, 44%] | 0.515 | Inconclusive |
| Matched time | Standardized stacking | 17 | 8 | 13 | +10.5% [−15.8%, 36.8%] | 0.663 | Inconclusive |

The two standardized stacking comparisons cover the 38 classification tasks. The other rows cover 50 datasets. Adaptive versus original Caruana gave 14 / 29 / 7 at 15 trials and 12 / 25 / 13 at matched time.

**How sensitive are those conclusions?** As an additional descriptive check after scoring, we omitted each dataset in turn and recalculated the ten adjusted tests. The adjusted p-value for adaptive versus single stayed below 0.05 in all 50 omissions under both budgets. For adaptive versus unrestricted repeated validation at matched time, it stayed below 0.05 in 25 of 50 omissions, ranging from 0.0125 to 0.0645. The full-panel result meets the planned criteria. A recommendation based on that comparison alone would depend on the dataset mix. This [sensitivity check](sensitivity.csv) does not change the primary tests.

## What the two budgets buy

The 15-trial comparison answers what happens when each method sees the same candidate configurations. The time comparison answers what happens when the training resources are similar and a less expensive procedure can try more configurations. The number of trials includes the three initial configurations. An additional validation fit retrains a known configuration on another partition and consumes time without counting as a new search trial.

| Method | Seconds for 15 trials per fit | Seconds at matched time | Average search trials at matched time | Average final base models at matched time |
| --- | ---: | ---: | ---: | ---: |
| Best single model | 58.11 | 153.31 | 38.08 | 1.00 |
| Original Caruana | 94.45 | 153.36 | 23.62 | 5.83 |
| Accelerated Caruana | 72.80 | 153.52 | 32.59 | 6.35 |
| Adaptive validation | 135.01 | 153.73 | 18.46 | 4.35 |
| Repeat every candidate | 181.85 | 153.63 | 11.97 | 4.74 |
| Native stacking | 153.51 | 153.51 | 15.00 | 2.99 |
| Standardized stacking, classification only | 137.88 | 136.69 | 15.25 | 2.99 |

Seconds are summed over 300 cases for the first six methods and 228 for standardized stacking. On the same 228 classification cases at matched time, the totals range from 136.50 to 136.91 seconds across all seven methods.

At 15 trials, the original and accelerated algorithms produced the same sequence of choices and weights in all 300 cases. Acceleration reduced total training time by 22.9%. The adaptive version rechecked an average of 7.54 candidates, ranging from three to ten. It made 4,522 extra validation fits against 9,000 for checking all candidates and saved 25.8% of the total training time that full rechecking required. In 211 of 300 cases, the final adaptive vote gave positive weight to at least one candidate that had no weight in the preliminary vote.

At matched time, adaptive validation could explore more configurations than checking every trial again, but accelerated Caruana could explore substantially more than either repeated approach. The ordinary accelerated vote won 35 times, tied 13 times and lost twice against the single model. It recorded 24 / 9 / 17 against native stacking and 20 / 6 / 12 against standardized stacking. These comparisons are descriptive. The study does not isolate the effect of the error coverage rule from the other components of adaptive validation.

### What equal time means here

For each dataset, we targeted the sum of the six measured native 15-trial stack fit times. The scheduler used timings alone to choose a whole number of search trials for each case. We replayed actual measured stages, charging every method for the work it used, including full refits and any extra validation. Reused work was charged to each method separately. The measurement excludes downloads, unused timing probes, test prediction and scoring. Training time totals describe the cost each procedure would incur on the selected path. They do not measure how long it took to run the entire benchmark.

All eligible pairs satisfied the 5% dataset tolerance and 2% pooled tolerance. The largest difference across methods on a dataset was 1.57%. Across full eligible panels the largest pooled difference was 0.274%. **An individual fit could take considerably longer.** For adaptive versus native stacking, only 161 of 300 individual cases were within 5%, and the largest individual gap was 89.6%. This experiment does not establish behavior under a strict deadline for each separate fit.

## Where the methods made different errors

Multiclass classification was the most promising setting for adaptive validation against stacking. At matched time, the average log loss was 0.80803 for adaptive, 0.80976 for accelerated Caruana, 0.85629 for native stacking and 0.84027 for standardized stacking. The median relative reduction for adaptive was 1.94% against native stacking and only 0.027% against the accelerated vote. On soccer player position, adaptive reduced log loss from 0.65428 to 0.36461 against native stacking. On the Regensburg management task, the loss rose from 0.27228 to 0.29377. Neither average describes every dataset.

| Matched time, adaptive compared with | Multiclass, 24 | Binary, 14 | Regression, 12 |
| --- | --- | --- | --- |
| Best single model | 14 / 9 / 1 | 11 / 0 / 3 | 6 / 5 / 1 |
| Accelerated Caruana | 6 / 13 / 5 | 4 / 3 / 7 | 3 / 8 / 1 |
| Repeat every candidate | 6 / 16 / 2 | 8 / 4 / 2 | 5 / 6 / 1 |
| Native stacking | 14 / 7 / 3 | 6 / 0 / 8 | 5 / 4 / 3 |
| Standardized stacking | 12 / 7 / 5 | 5 / 1 / 8 | Inapplicable |

For binary classification, the average ROC AUC at matched time was 0.78442 for adaptive, 0.78958 for accelerated Caruana, 0.77961 for native stacking and 0.78975 for standardized stacking. On regression, eight out of twelve comparisons with accelerated Caruana were practical ties. The median RMSE reduction was 0.088%. Averaging RMSE across unrelated units such as dollars and hectares would be hard to interpret.

The native logistic stack produced convergence warnings in 83 of 228 classification cases. Standardized stacking produced none, yet won 13 times, tied ten times and lost 15 times against native stacking at matched time. Keeping the optimizer from hitting its iteration limit can help numerical reliability without yielding a consistent predictive advantage. We retained all affected cases.

### What changed across seeds?

For each search seed we averaged its two outer folds. At matched time, adaptive validation recorded 11 / 21 / 18 against accelerated Caruana with seed 42, 18 / 20 / 12 with seed 137 and 17 / 19 / 14 with seed 2026. On 18 datasets at least one seed favored each method beyond the practical threshold. The six-score result applies the threshold after averaging and therefore need not match a majority of seed outcomes.

The Australian weather station task illustrates a consistent gain across all three seeds. Adaptive validation reduced mean log loss from 0.32509 to 0.28757 against accelerated Caruana. The totals were 2.526 and 2.535 seconds. On the Caracas biopsy task, adaptive validation averaged 9.17 search trials and reached an AUC of 0.67710. Accelerated Caruana averaged 22.83 trials and reached 0.74430. Two seeds favored the accelerated vote and one favored adaptive. These examples illustrate why the choice should be checked on the intended application.

## Practical recommendation for the FLAML proposal

Keep the accelerated weighted vote as a self-contained option. Its lower selection cost lets FLAML evaluate more configurations when the time budget is tight. Keep native stacking available, especially for binary classification, and compare the methods on held-out data before deployment. If a team already plans to validate every candidate repeatedly, adaptive screening offers a way to control that cost. It is also worth evaluating alongside ordinary voting for multiclass problems. The independent evidence does not justify making adaptive screening the default or replacing stacking. The changes here are confined to the benchmark and documentation.

## Why these 50 datasets answer a different question

We used 105 datasets to develop and refine the adaptive procedure. That history helped us choose the algorithm. It also made it hard to tell whether a promising result would carry over to another collection. We therefore froze the method and set aside the old results. Every estimate in this study uses the 50 new problems alone.

There are **24 multiclass problems, 14 binary problems and 12 regression problems**. The tables have 201 to 9,275 observations each, with 82,937 rows in total. We selected them for variety, adequate class support and feasible repeated training on four cores. The [source register](SOURCES.md) identifies every dataset, the outcome we predicted, the input columns we excluded and direct data links. We obtained 27 tables from Rdatasets, ten through OpenML, nine from mirrors of the UCI collection and four from other public sources. Some collections redistribute data originally published elsewhere. The counts refer to the route we used to obtain each file.

We checked for prior use against 149 development and evaluation datasets. We compared identifiers, origin descriptions, available file hashes and distributions of predictor values independently of row and column order. We excluded known aliases and removed identifiers and known outcome proxies. A sample can still share some records with another source. We also screened for identical inputs appearing on both sides of a partition. The largest observed overlap across ten folds was 9.69% on the Brazilian skin lesion dataset. We kept at most one image per patient in that source. Two different patients can still have identical recorded features.

These are random row splits from diverse public sources. They measure performance within the populations represented in each table. For example, the Wi-Fi task predicts a room in the building where the measurements were taken. The comparison cannot tell us whether the same system would work in a different building. Some tables provide no group identifier. Training and test rows can share a site or another related unit. The panel is a deliberately selected sample, with more multiclass problems than either of the other categories. It gives limited evidence about very large datasets.

## What was trained

FLAML 3.1.0 tried configurations of Random Forest, Extra Trees and LightGBM. Every procedure received the same three initial configurations and the same round-robin Cost-Frugal Optimization search. The initial configurations count toward the budget. The search used a 20% internal validation partition and allowed 4 to 128 trees. We verified the configurations that FLAML requested and the ones it actually trained over the common search prefix. This comparison concerns ensemble methods under that controlled search. Changing the learner list, portfolio or search strategy could change the result.

* **Best single model** chooses the trial that did best on the original validation partition. It trains that configuration again using all outer training rows. The comparison never picks a single model with knowledge of its test score.
* **Original and accelerated Caruana** build a weighted vote. At each step they add the candidate that gives the best combined validation score. The same candidate can be chosen several times. If it appears twice in a winning sequence of five picks, its weight is 40%. The algorithm keeps the best sequence encountered. The accelerated implementation performs the same calculation more efficiently.
* **Repeated validation** trains every candidate on two extra splits of the training data. Each split has its own validation rows. The vote uses the average performance over all three validation partitions. These partitions can share observations. We count the extra fits in the training budget.
* **Adaptive validation** first builds an accelerated vote on the original partition. It reserves three places using this vote's ranking. To fill further places it looks for candidates that improve predictions on records where the existing vote made mistakes. It estimates the benefit by mixing 25% of a candidate with 75% of the preliminary vote. Records in the hardest quarter receive extra attention. When two candidates address the same errors, the second gets credit only for additional improvement. More expensive candidates need a larger improvement to justify inclusion. The list stops after covering 90% of the estimated extra opportunity or reaching ten candidates, whichever comes first. The same two extra validation splits are then used for the retained candidates. A fresh vote determines their actual weights. The 25% screening weight does not constrain the final vote.
* **Native stacking** uses FLAML's own ensemble procedure. It selects base learners and trains another model to combine their predictions. The final model was logistic regression for classification and RidgeCV for regression. FLAML also passed the original features to the final learner in 84 of the 228 classification fits. Both stacks used the same feature policy. **Standardized stacking** adds a StandardScaler immediately before that logistic regression and increases the iteration limit from 100 to 2,000. The scaler learns a center and scale for each input to the final learner. This can help the optimizer when those inputs have very different magnitudes. The comparison changes two settings together, so we cannot assign any difference to scaling alone. Logistic regression predicts categories, which limits this comparison to 38 datasets.

We froze the [protocol](../../benchmarks/prospective/PROTOCOL.md) and [input manifest](frozen.json) before fitting. Categorical feature values reached the split as raw strings. Each outer training set supplied its category vocabulary, so a category found only on the test side could not affect the encoding learned during training. We used the normal FLAML preprocessing inside each outer training set and independently fitted preprocessing for each additional training partition.

## How to read the numbers

Two external test partitions, folds 0 and 5, were drawn from a ten-fold partition with random state 701, stratified for classification. Each used search seeds 42, 137 and 2026. A different seed on the same fold tests another search on the same records. We averaged the six test scores before comparing methods. Each dataset contributes one outcome. Large datasets have the same influence on the counts as small ones.

For **binary classification**, a higher ROC AUC indicates better ranking of positive cases above negative ones. A practical win requires an increase greater than 0.001. For **multiclass classification**, lower log loss indicates that a method assigned more probability to the observed categories. Confident errors receive a large penalty. For **regression**, lower root mean squared error (RMSE) means smaller prediction errors in the target's own units. For both loss metrics a practical win requires a reduction greater than 1% relative to the comparison method. A change beyond the same threshold in the opposite direction counts as a loss. Everything in between is a practical tie. A tie can include two slightly different scores.

We specified ten primary comparisons before training. The two-sided Wilcoxon test considers both the direction and rank of each paired difference after expressing it in units of the practical thresholds. The Holm adjustment accounts for looking at ten tests together. We also measured the net win rate, the difference between wins and losses divided by the number of datasets. Its pointwise 95% interval comes from 10,000 bootstrap samples of datasets, preserving the number of problems in each metric. We required full qualifying coverage, a positive lower bound, a positive signed-rank balance and adjusted p below 0.05 to claim an improvement. An inconclusive comparison can still include important gains and losses on individual datasets. The per-metric, seed and resource breakdowns are descriptive.

## Audit trail

We committed the [protocol](../../benchmarks/prospective/PROTOCOL.md) before fitting, froze the data and analysis at `249a6fe`, and sealed the [allocation and prediction hashes](lock.json) at `68cafc4` before scoring. The archive contains 3,762 timing probes and 2,880 distinct prediction arrays. We recomputed all [4,056 case scores](runs.csv) and reproduced all 591 adaptive screening decisions from local validation histories. A separate [statistical implementation](../../benchmarks/prospective/crosscheck.py) reproduced the ten primary results and 396 timing summaries. The [audit](audit.json) records the verified files.

The [comparison summaries](comparisons.csv), [dataset outcomes](datasets.csv), [seed outcomes](seeds.csv), [training costs](resources.csv) and [source metadata](sources.csv) are available as CSV files.
