# Can better weights stop Caruana from losing to one model?

**The most useful change at 15 trials was to repeat validation.** We trained the same candidate configurations on two additional partitions of the training data. We then chose the vote using all three validation results. Compared with original Caruana, this simple change won on 39 datasets, tied on 54 and lost on 12. Allowing much finer weights on just one validation partition produced four wins, 101 ties and no practical losses.

**The answer changes when training time is scarce.** With the same total training time, the repeated vote tried 11.75 configurations per fit on average. Accelerated Caruana could try 32.30. The repeated vote won on 24 datasets, tied on 42 and lost on 39 against the accelerated vote. We would keep accelerated Caruana as the first voting option for a short training window and make repeated validation an option for a fixed list of configurations.

A more elaborate procedure combined repeated validation, continuous weights, a penalty for changing the original weights, a stability check and a final comparison with one model. We specified this **full procedure** as the primary candidate in advance. With 15 trials it met the study's statistical criteria against all three baselines. With equal total time it met them only against the single model. Even with the extra checks, a vote sometimes lost to the single model on new records.

[Compare any two methods interactively](explore.html) · [See the complete tables](TABLES.md) · [Find a dataset and its source](sources.csv) · [Read the protocol](../../benchmarks/study105/PROTOCOL.md) · [Reproduce the study](../../benchmarks/study105/README.md)

## What the two comparisons answer

Imagine an analyst who already has 15 candidate configurations. The first question is how much additional predictive quality can be obtained from those configurations. The fixed-trial comparison answers that question. A trial means one set of model settings proposed to FLAML. Testing the same settings on two extra partitions costs two additional fits. Those fits do not count as new proposals.

A second analyst has a fixed amount of training time. That analyst can spend it looking for more configurations or checking the existing ones more thoroughly. The matched-time comparison gives each procedure the same approximate total allowance across the six cases of each dataset. The number of configurations can change. We included preprocessing, search, validation, weight selection and final training. We excluded downloads, prediction on the outer test set, scoring and writing evidence to disk.

All methods used the same three starting configurations, one each for Random Forest, Extra Trees and LightGBM. FLAML 3.1.0 then used its cost-frugal optimizer, CFO, to propose settings as the search rotated through the three families. This keeps the starting portfolio constant throughout the study. The native stack used the same search settings, ordinary FLAML stacking and one worker per fit. Its classifier used the default logistic regression at the final level. The standardized logistic regression variant from the earlier study was outside this comparison.

## Data and interpretation

The study reuses the [first 69 datasets](../study69/REPORT.md) and [36 subsequent classification datasets](../confirm/REPORT.md). These are familiar tasks, so the results guide development. An independent confirmation would require new data. The [source register](sources.csv) lists all 105 tasks with their target variables, sizes, sources and split fingerprints. They range from 120 to 30,000 records. Sources include the UCI Machine Learning Repository, OpenML and Rdatasets. The same source can be distributed through several collections.

| Prediction task | Datasets | Examples | How to read the score |
| --- | ---: | --- | --- |
| Two possible outcomes | 32 | Ionosphere and semiconductor manufacturing yield | Higher ROC AUC means the model more often ranks a positive case above a negative one. A practical win requires an increase greater than 0.001. |
| More than two possible outcomes | 50 | Wheat Seeds, Lake MacBride Hawks and ECG diagnosis | Lower log loss means the model put more probability on the observed classes. A confident mistake is expensive. A practical win requires a reduction greater than 1%. |
| Numerical outcome | 23 | Car fuel economy, blue jay body mass and weeks worked by mothers | Lower root mean squared error, or RMSE, means smaller errors in the target's own units. A practical win requires a reduction greater than 1%. |

Each dataset contributed two outer test partitions, folds 0 and 5, with seeds 42, 137 and 2026 on each. We averaged the six test scores first. Each dataset then contributed one win, tie or loss. The loss threshold mirrors the win threshold. Smaller differences are practical ties and may contain small numerical changes. Percentage changes use the comparator as the denominator, so reversing a very close comparison can change the tie count. We never average errors measured in different physical units.

## The primary results

Every row compares the full procedure with the named baseline on all 105 datasets. Net wins are the percentage of datasets won minus the percentage lost. For example, 53 wins and 23 losses against stacking at 15 trials give a net advantage of 30 datasets, or 28.6 percentage points. This number describes how often one method won. It does not mean predictions became 28.6% more accurate.

| Budget | Baseline | Full won | Tied | Full lost | 95% interval for net wins, percentage points | Adjusted p | Met improvement criteria |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| 15 trials | Single model | 69 | 27 | 9 | +44.8 to +68.6 | 1.73 × 10⁻¹¹ | Yes |
| 15 trials | Original Caruana | 40 | 52 | 13 | +12.4 to +38.1 | 0.000077 | Yes |
| 15 trials | Native stacking | 53 | 29 | 23 | +13.3 to +42.9 | 0.0071 | Yes |
| Matched time | Single model | 54 | 31 | 20 | +17.1 to +46.7 | 0.00056 | Yes |
| Matched time | Original Caruana | 27 | 43 | 35 | −21.9 to +6.7 | 0.3465 | No |
| Matched time | Native stacking | 48 | 24 | 33 | −1.0 to +29.5 | 0.0592 | No |

We tested these six comparisons together. Each required complete coverage, an interval wholly above zero and an adjusted p-value below 0.05. The matched-time comparisons also had to pass both timing checks. Intervals use 10,000 bootstrap samples of datasets within each metric, retaining the original group sizes. The two-sided paired Wilcoxon test uses the size and direction of changes expressed in units of each practical threshold. Holm adjustment accounts for the six tests. The interval and test measure different aspects of performance. The other comparisons in this report are descriptive.

In the matched-time comparison with stacking, the full procedure won more often. The interval still includes zero and the adjusted p-value exceeds 0.05. The results leave uncertainty about whether that advantage would persist. On 24 of the 105 datasets at least one seed favored the full procedure and another favored stacking. The [seed table](TABLES.md#sensitivity-to-the-random-seed) shows both directions of this sensitivity.

## Which changes actually helped?

The original Caruana procedure in this repository ranks candidates on a validation sample withheld from training. It can start with several close candidates. On each step it adds the candidate whose inclusion produces the best validation result. It can pick a candidate again. If a candidate appears three times among the best ten selections, its weight is 30%. This version retains the best evaluated prefix of up to 15 picks. When the initial group contains several models, the single model may never be evaluated as an entire vote.

Accelerated Caruana implements the same selection rule with less repeated scoring. **All 630 fixed-trial cases gave the same selection paths, weights and test predictions as original Caruana.** It reduced total training cost from 240.45 to 193.73 seconds, a 19.4% reduction. The next table isolates changes at a common 15-trial limit. A win means the procedure in the first column improved on the one in the second.

| Change being tested | Comparison method | Wins | Ties | Losses | Interpretation |
| --- | --- | ---: | ---: | ---: | --- |
| Choose the best single if it scored better on the same holdout | Accelerated vote | 3 | 100 | 2 | This check alone rarely changed the dataset outcome. |
| Learn continuous weights | Accelerated vote | 4 | 101 | 0 | A few useful improvements and fewer final models. |
| Use a ranking objective for binary classification | Continuous weights | 0 | 102 | 3 | Only the 32 binary tasks could change. Three got worse. |
| Penalize changes to the greedy weights | Metric-specific weights | 1 | 103 | 1 | The penalty made little practical difference. |
| Use three validation partitions for greedy selection | Accelerated vote | 39 | 54 | 12 | The clearest contribution at this trial limit. |
| Use regularized continuous weights on three partitions | Repeated greedy vote | 1 | 96 | 8 | More freedom to adjust the weights sometimes hurt. |
| Require consistent gains across partitions | Repeated regularized weights | 5 | 100 | 0 | The check prevented part of the damage. |
| Add the final check against the best single across the three partitions | Stability check | 0 | 104 | 1 | There was no additional practical win. |
| Average accelerated voting and native stacking equally | Accelerated vote | 45 | 35 | 25 | A useful comparison when both predictions are available, with higher training cost. |

**How continuous weights work.** The optimizer can give a model any nonnegative share. All shares add up to one. It considers the 15 best individual trials plus any other members chosen by the greedy vote. It minimizes squared probability error for binary classification, log loss for multiple classes and scaled squared error for regression. The ranking version replaces the binary objective with a smooth penalty for ranking positive examples below negative ones. The regularized version adds a penalty of 0.02 times the squared distance from the greedy weights. A proposed change must improve the actual validation metric. All fixed-trial optimization attempts completed successfully.

**How repeated validation works.** The original search uses an internal 20% holdout. The extra procedure fits each effective configuration twice more using two further 80/20 partitions of the outer training data. The three validation results have equal influence. Only the original holdout guides CFO. The two extra partitions can overlap with it and with one another. The stability check requires an improvement on at least two partitions and a mean gain greater than one estimated standard error of the three gains. This is a practical screening rule. Overlapping partitions make it unsuitable as a formal significance test.

The repeated greedy vote alone recorded **71 wins, 27 ties and 7 losses against the single model**. It matched the full procedure's win, tie and loss counts against stacking. In a direct descriptive comparison, the full procedure beat the repeated vote on one dataset, tied on 99 and lost on five. These results favor keeping the simpler repeated vote available when evaluating a fixed set of trained configurations. Implementing the additional rules as a package would need a stronger justification.

## Why can a vote still be worse than one model?

The strongest individual model in this study is the one FLAML would choose using validation and then refit. The test answers remain hidden when the choice is made. A weight of 100% on one model is possible with continuous weights. It can also be chosen explicitly by the final single-model check. If we knew future outcomes we might choose a different combination. Searching more combinations on one small validation sample can also select a combination that fitted the quirks of that sample.

At 15 trials the original vote lost to the single on seven datasets. Continuous weights turned one of those losses into a win and introduced no new practical loss. The full procedure turned three of the original seven losses into wins, retained four losses and created five new ones. **It won more often overall while also losing more often.** It reduced the number of ties from 41 to 27. The [transition counts](transitions.csv) keep recoveries and newly introduced losses separate.

Two examples illustrate how these changes happen.

* **Lake MacBride Hawks** asks which species a hawk belongs to. Lower log loss is better. The single model averaged 0.07890 and the original vote 0.08115. Continuous weights reduced the loss to 0.04219. Repeated validation reduced it further to 0.01833. The full procedure reached 0.01859 and stacking 0.01784. This is a case where different combinations made a real difference.
* **The lawsuit dataset** illustrates the risk of returning to a single model. In fold 5 with seed 2026, the repeated vote after the stability check obtained a mean internal AUC of 0.99506. One candidate scored 0.99630. The final check switched to it. On the outer test fold, AUC fell from 0.98958 to 0.75000. That candidate was trial 12 when counting from one. The ordinary single-holdout baseline chose trial 5 and scored 0.98958. The two procedures use different evidence to name the best single model.

The [decision log](decisions.csv) shows why a validation improvement alone is insufficient. At 15 trials the continuous optimizer improved validation and changed the predictions in 408 of 630 cases. Of these 408 changes, 210 improved test scores and 198 worsened them above a numerical tolerance of 10⁻¹². Applying the larger practical thresholds left 24 wins, 371 ties and 13 losses. The final single-model check in the full procedure switched in 23 cases. It helped materially once, made little difference in 17 and hurt five times. These counts describe individual cases. The primary comparisons average six cases before counting wins.

## How much did the extra checks cost?

| Procedure | Total seconds at 15 trials | Mean trials with matched time | Matched-time wins / ties / losses vs single | Matched-time wins / ties / losses vs stacking |
| --- | ---: | ---: | ---: | ---: |
| Single model | 148.2 | 37.47 | — | 37 / 20 / 48 |
| Native stacking | 390.9 | 15.00 | 48 / 20 / 37 | — |
| Original Caruana | 240.4 | 23.44 | 57 / 34 / 14 | 50 / 21 / 34 |
| Accelerated Caruana | 193.7 | 32.30 | 55 / 35 / 15 | 51 / 21 / 33 |
| Continuous weights | 183.0 | 33.14 | 58 / 35 / 12 | 49 / 22 / 34 |
| Repeated validation | 475.4 | 11.75 | 53 / 32 / 20 | 49 / 26 / 30 |
| Full procedure | 476.6 | 11.71 | 54 / 31 / 20 | 48 / 24 / 33 |
| Equal blend | 444.9 | 11.89 | 54 / 24 / 27 | 47 / 35 / 23 |

Seconds are summed over the 630 cases for each procedure. In the full procedure, the two additional validation fits per trial accounted for 268.12 of 476.58 seconds. This explains most of the extra time. At 15 trials the full procedure cost 98.2% more than original Caruana and 21.9% more than stacking. The continuous vote needed only 4.09 final models on average, compared with 5.04 for the original and accelerated votes. The smaller number of refits saved more time than optimization consumed. Predicting on future records was outside this timing study.

Under matched time, the continuous vote beat the accelerated vote on seven datasets, tied on 93 and lost on five. Against the slower original implementation it achieved 28 wins, 64 ties and 13 losses. Most of the latter advantage disappears when both methods use the accelerated selector. The more relevant comparison for a change to the weights is against that accelerated control.

The equal blend takes the arithmetic mean of the stack and vote predictions. It was appealing at a fixed trial count, recording 51 wins, 38 ties and 16 losses against stacking. Under matched time it achieved 47 wins, 35 ties and 23 losses against stacking, but only 33 wins, 29 ties and 43 losses against the accelerated vote. Its cost includes one shared search, construction of the stack and the vote's own final refits. It is worth evaluating if both predictions are already needed.

### How closely did training times match?

The reference was the sum of six complete native 15-trial stack fits per dataset. We measured the actual stages on common search histories and replayed the cost of each procedure. This allowed exactly the same candidates at a fixed trial limit. The benchmark also trained unused candidates and probed alternative limits to find a suitable match. That experimental overhead is excluded from the cost of a selected procedure. A fresh standalone fit may have different overhead.

We froze all selected trial counts using the measured times before computing outer test scores. No partial trials, simulated durations or waiting periods were used to fill the budgets. Across all methods the largest spread for a dataset was **1.65%**, below the allowed 5%. Summing across the entire panel gave **390.45 to 391.18 seconds** per method, a spread of **0.19%**, below the 2% limit. Every dataset qualified for every method pair.

Individual fits could take substantially different amounts of time. For the full procedure against original Caruana, only 312 of 630 individual cases were within 5%, even though all 105 dataset totals passed. These figures support a comparison of total training work across repeated experiments. They do not predict whether a single run will meet a specific deadline.

## Guidance by prediction task

| Task | Full vs stack at 15 trials, wins / ties / losses | Full vs stack at matched time | What to try |
| --- | ---: | ---: | --- |
| Binary classification | 14 / 6 / 12 | 11 / 3 / 18 | Include native stacking. At matched time the full procedure lost more often than it won. |
| Multiclass classification | 30 / 13 / 7 | 28 / 11 / 11 | Start with accelerated Caruana alongside stacking. Consider repeated validation when the trial list is fixed. |
| Regression | 9 / 10 / 4 | 9 / 10 / 4 | Compare both on the actual cost of prediction errors. Many differences were too small to matter. |

On the 50 multiclass datasets the average log loss was 0.86643 for stacking, 0.79005 for original Caruana and 0.77547 for the full procedure at 15 trials. Under matched time it was 0.86643, 0.78536 and 0.78250 respectively. The accelerated vote reached 0.78190 under matched time. A few large changes affected the means. On ECG diagnosis at 15 trials, stacking scored 2.35046 and the full procedure 0.92954. Across the 50 tasks the median relative reduction in loss for the full procedure against stacking was 1.85% at 15 trials and 1.59% with matched time.

For binary classification, the full procedure's mean AUC of 0.83728 under matched time exceeded stacking's 0.83396 even though it lost on 18 datasets. Large gains on a few tasks can outweigh many smaller losses. The median paired AUC difference was −0.00134. For regression the median relative RMSE reduction against stacking was only 0.10% at 15 trials and 0.13% at matched time.

The native classifier stack produced convergence warnings in 178 of 492 classification fits at 15 trials. We kept them all. A warning indicates that the solver reached a stopping limit. It does not by itself establish the cause of a prediction error. These comparisons apply to the native stack under the stated settings. The [earlier classification study](../confirm/REPORT.md) also tested standardized inputs to the final learner and a larger iteration limit.

## Evidence and limits

The [timing lock](lock.json) covers 33,529 library trials with final refits, 27,190 additional validation fits and 1,319 native stack fits, including probes used for the blend. The [selected runs](runs.csv) contain 16,380 outcomes across 13 procedures, six cases per dataset and two budgets. A recorded fit can contribute to both budgets. The archive stores 8,119 distinct prediction arrays. An independent scoring pass recovered all 16,380 metrics. Fixed-trial predictions from the accelerated vote and native stack matched their archived counterparts from the two earlier studies in every case. See the [audit](audit.json), [comparisons](comparisons.csv), [resources](resources.csv), [dataset effects](datasets.csv) and [seed effects](seeds.csv).

The 105 datasets are a finite collection of related and unrelated tasks with different origins. Some contain repeated feature patterns. The procedure was designed after examining earlier studies on these datasets. Freezing the protocol and hiding the outer test scores during allocation protects the current comparison from direct test-based selection, while prior familiarity limits generalization. New datasets, larger budgets, different learners or a production implementation with different refit behavior could change the ranking.

**Recommendation for a FLAML contribution.** Keep accelerated voting independently usable. Test an optional repeated-validation setting for users able to spend more time on a fixed list of configurations. Continuous weights are a candidate for reducing the number of final models. The evidence gives little reason to enable the full sequence of weight adjustments and single-model checks by default.
