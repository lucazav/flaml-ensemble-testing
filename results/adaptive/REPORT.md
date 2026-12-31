# Can models that correct different errors make repeated validation more efficient?

**Yes, compared with checking every candidate again under a time limit.** On 105 datasets the adaptive vote won on 35, tied on 50 and lost on 20 against unrestricted repeated validation at matched total training time. It also won on 50, tied on 25 and lost on 30 against native FLAML stacking. Both comparisons met the prespecified statistical criteria. The result against stacking was sensitive to which datasets were included.

**The strongest practical competitor remains ordinary accelerated Caruana.** At the same total training time the adaptive procedure recorded 26 wins, 46 ties and 33 losses against it. At a fixed 15 trials the result changed to 34 wins, 57 ties and 14 losses in favor of adaptive selection. Spending more time on an existing list of configurations and deciding how much of a time budget to spend on search are different decisions.

The main ablation also puts a limit on the interpretation. At 15 trials, keeping exactly as many candidates but choosing them in the first vote's weight order yielded similar outcomes. With the adaptive method as the challenger, there were 15 wins, 73 ties and 17 losses. The evidence supports a useful way to reduce the cost of repeated validation. It does not show that emphasizing difficult records or adjusting for trial cost independently improves predictive quality.

[Compare any two methods](explore.html) · [See the complete tables](TABLES.md) · [Find the datasets and their sources](../study105/sources.csv) · [Read the frozen protocol](../../benchmarks/adaptive/PROTOCOL.md) · [Reproduce the study](../../benchmarks/adaptive/README.md)

## Why try adaptive screening?

The [earlier weight study](../study105/REPORT.md) found that fitting each candidate on two extra training partitions improved many votes when the search length was fixed. Those additional fits consumed time that could otherwise have been spent on new configurations. The [shortlist study](../shortlist/REPORT.md) showed that keeping only the five best individual models often excluded useful members. A model can make relatively large errors overall while being accurate on records the other models find difficult.

Consider an analyst estimating the amount of a claim. Several models might be accurate on ordinary claims and all underestimate a small group of larger claims. A candidate that improves those estimates could help the vote even if its own average error is higher. The new procedure asks which candidates offer an improvement on **different validation records**. It then checks a limited number of them on extra partitions before assigning final weights.

## How the procedure works

1. **Build a preliminary vote.** FLAML evaluates configurations on its usual internal holdout. Accelerated Caruana combines their predictions. The procedure reserves three places for the candidates with the highest preliminary weights. Lower individual validation loss and then earlier trial order break ties.
2. **Locate the difficult records.** For regression, use each record's squared error. For multiclass classification, measure how little probability the vote assigned to the true class using negative log probability. For binary ranking, count the fraction of incorrectly ordered comparisons with records from the opposite class. A tied pair counts as half an error. This gives a record-level measure whose class-balanced average equals one minus ROC AUC.
3. **Test each candidate's potential contribution.** On the same holdout, combine 75% of the preliminary vote with 25% of a candidate's prediction. Record where this reduces error and by how much. Give half of the screening weight to the usual distribution of records and half to the quarter with the largest preliminary errors. For binary ranking, find the hardest quarter within each class. Tied errors at the cutoff share the remaining weight.
4. **Avoid repeatedly rewarding the same correction.** On each record, keep the best improvement offered by a candidate already selected. A new candidate gets credit only for additional improvement. Divide this extra coverage by the square root of the candidate's relative search cost. We estimate that cost from completed search trials. It is an estimate of the additional work a new fit may require.
5. **Decide when to stop.** After reserving three places, measure the additional coverage that all remaining candidates could offer. Stop when the list captures 90% of this additional opportunity, reaches ten candidates or runs out of trials. If no further improvement is available, retain the first three.
6. **Check the selected candidates again.** Refit each retained configuration on two further training partitions and predict on the corresponding withheld records. Rebuild the accelerated vote using all three validation partitions with equal influence. Refit the distinct final members on all outer training rows.

The 75/25 mixture is a screening device. The final vote learns its own weights and uses the same set of weights for every future record. The screen counts positive opportunities and can overlook damage on other records. A candidate can also appear useful on a small, unrepresentative set of difficult cases. The new validation partitions provide a second check on these risks. The partitions can overlap.

## What we compared

All 18 earlier methods remain in the comparison. The following five procedures use the new screening code. Only the first was designated the primary candidate. The remaining four change a decision in the procedure to help explain its results.

| Method | Question |
| --- | --- |
| **Adaptive** | How well does the entire procedure work? |
| Ignore cost | What happens when we pick the largest additional correction without dividing by the estimated cost? |
| Uniform | What happens when difficult records receive only their usual weight? Binary classification still weights both classes equally. |
| Fixed 5 | What happens when we always use five places, or all available trials if fewer, while keeping the cost-adjusted ordering? |
| Same size | What happens when we calculate the adaptive length and fill that many places in preliminary vote order? We charge the cost of computing the length. |

The historical **Vote 5** control keeps the five most important candidates in the preliminary vote. **Fixed 5** reserves three places for that vote and uses complementary errors for the remaining places. **Same size** can choose a different length in every case. Under matched time each method can see a different search prefix. The fixed-trial comparison provides the cleanest test of candidate membership at equal length.

## Data and budgets

The panel contains 32 binary classification tasks, 50 multiclass classification tasks and 23 regressions, ranging from 120 to 30,000 records. The [source register](../study105/sources.csv) lists every name, target, original source, size and test partition fingerprint. It includes UCI, OpenML and Rdatasets problems such as Semiconductor Manufacturing Yield, Wheat Seeds, Bank Job Category and car fuel economy. We reused the same 69 earlier problems and 36 subsequent classification problems. This is a development study on familiar data.

For each dataset we used outer test folds 0 and 5, each with seeds 42, 137 and 2026. FLAML 3.1.0 began with the same three configurations for Random Forest, Extra Trees and LightGBM, followed by its cost-frugal optimizer with the three learners in rotation. The first 20% internal holdout guided the search. Several configurations of the same family could qualify. The single model was chosen by validation. Native stacking used the previous standard FLAML settings with one worker per fit. The standardized logistic regression variant was outside this 23-method study.

* **Fixed trials** gives each method the same 15 completed proposals. Rechecking a proposed configuration on two additional partitions costs two more fits. It does not purchase a new proposal.
* **Matched time** gives each method approximately the same total training time across the six cases of each dataset. A method can use a longer search if it spends less time on validation or final training. The reference is the sum of six native 15-trial stack fit times. This comparison uses complete measured stages from shared trial histories. It does not enforce a separate deadline on every fit.

## Primary results

First average the six outer test scores for each dataset. A win requires an AUC increase greater than 0.001 for binary classification, or a decrease greater than 1% in multiclass log loss or regression root mean squared error (RMSE). The percentage is relative to the method in the baseline column. The reverse changes count as losses. Smaller differences are practical ties. Every task has one vote in the table.

| Budget | Baseline | Adaptive won | Tied | Adaptive lost | 95% interval for net wins, percentage points | Adjusted p | Met improvement criteria |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| 15 trials | Single model | 72 | 25 | 8 | +48.6 to +72.4 | 1.13 × 10⁻¹⁰ | Yes |
| 15 trials | Accelerated Caruana | 34 | 57 | 14 | +6.7 to +31.4 | 0.00278 | Yes |
| 15 trials | Native stacking | 50 | 28 | 27 | +6.7 to +37.1 | 0.0892 | No |
| 15 trials | Unrestricted repeated validation | 12 | 68 | 25 | −22.9 to −1.9 | 0.0892 | No |
| 15 trials | Vote 5 | 19 | 71 | 15 | −6.7 to +14.3 | 0.589 | No |
| Matched time | Single model | 63 | 26 | 16 | +30.5 to +59.0 | 0.00000441 | Yes |
| Matched time | Accelerated Caruana | 26 | 46 | 33 | −21.0 to +7.6 | 0.972 | No |
| Matched time | Native stacking | 50 | 25 | 30 | +3.8 to +34.3 | 0.0445 | Yes |
| Matched time | Unrestricted repeated validation | 35 | 50 | 20 | +1.0 to +27.6 | 0.0392 | Yes |
| Matched time | Vote 5 | 28 | 55 | 22 | −7.6 to +19.0 | 0.918 | No |

The original and accelerated Caruana selectors returned identical predictions in all 630 fixed-trial cases. Against the original implementation, Adaptive therefore also recorded 34 wins, 57 ties and 14 losses at 15 trials. With matched time the original implementation completed fewer trials than its accelerated counterpart. Adaptive recorded 31 wins, 53 ties and 21 losses against the original. This last comparison is descriptive.

Net wins mean the share of datasets won minus the share lost. For example, 50 wins and 30 losses against stacking at matched time give a net advantage of 20 datasets, or 19.0 percentage points. This measures how often the method won. It does not imply a 19% reduction in prediction errors.

The intervals use 10,000 bootstrap samples of datasets within each metric. The two-sided paired Wilcoxon tests rank the sizes of the changes expressed in units of their practical thresholds. We corrected the ten tests together using Holm's method. A claim of improvement required full coverage, timing compliance where applicable, a positive lower bound and adjusted p below 0.05. The interval and test measure different aspects of the result. The 15-trial comparison with stacking illustrates how an interval based on win counts can be positive while the adjusted test on ranked differences misses the threshold.

### How sensitive is the result to particular datasets?

We added an exploratory [influence check](sensitivity.csv) after scoring. We removed one dataset at a time and recalculated all ten signed-rank tests and the Holm adjustment for each group of 104 datasets. This check looks at the p-value threshold alone.

| Comparison favoring Adaptive on the full panel | Times the adjusted p-value stayed below 0.05 out of 105 omissions |
| --- | ---: |
| 15 trials against the single | 105 |
| 15 trials against accelerated Caruana | 105 |
| Matched time against the single | 105 |
| Matched time against unrestricted repeated validation | 81 |
| Matched time against stacking | 53 |

The matched-time stacking result is particularly sensitive. Its adjusted p-value ranged from 0.0267 to 0.0655. We would seek independent confirmation before making a general claim of superiority. The [seed breakdown](TABLES.md#sensitivity-to-random-seeds) also shows that 20 datasets had at least one seed favoring each side of the matched-time stacking comparison. Against accelerated Caruana, that happened on 38 datasets.

## Which parts helped?

Each triplet below gives **wins / ties / losses for Adaptive** against the named variant. These comparisons are descriptive. A change in the timing column can reflect different candidate configurations as well as a different choice of members.

| Variant compared with Adaptive | 15 trials | Matched time | What the comparison suggests |
| --- | ---: | ---: | --- |
| Ignore cost | 4 / 99 / 2 | 15 / 79 / 11 | Adjusting for trial cost rarely changed the dataset outcome at fixed trials. |
| Uniform | 7 / 90 / 8 | 12 / 81 / 12 | Giving the hardest quarter extra influence did not improve the overall balance of wins and losses. |
| Fixed 5 | 18 / 76 / 11 | 24 / 58 / 23 | A variable length helped more often at fixed trials. Under matched time the counts were nearly balanced. |
| Same size | 15 / 73 / 17 | 31 / 59 / 15 | The membership rule alone had no clear advantage at 15 trials. Different training costs allowed different search lengths under matched time. |

All four fixed-trial 95% net win intervals include zero. In particular, the cost-adjusted error rule chose a different set of candidates from the same-size pilot order in 587 of 630 cases. This large number of membership changes translated into 32 practical differences after averaging six scores per dataset. The procedure often finds different models with similar test performance.

### What the algorithm actually retained

At 15 trials, Adaptive selected **6.81 candidates on average**, with a median of seven. In 39 cases the initial three covered all available improvement. In 585 cases the procedure met the coverage target after adding candidates. In six cases it reached the ten-place limit before meeting the target. A list can have ten candidates and also meet the target on its last pick. The final ensemble used 4.32 distinct members on average.

The final vote included at least one candidate with zero preliminary weight in 462 cases. That shows that revisiting candidates can change the decision. It does not show that every change improves future predictions. In 568 cases the shortlist missed a member chosen by unrestricted repeated validation. Those omitted members accounted for an average of 30.7% of the unrestricted vote's weight across all 630 cases. The same-size control missed a member in 407 cases and excluded an average of 18.6% of the unrestricted vote. The adaptive rule favors different potential corrections and can overlook candidates that work well together on the additional splits.

### A model that ranked last helped in combination

On **Bank Job Category**, the task is to predict an employee's job category. Lower log loss is better. Consider outer fold 5 and seed 42, with 15 trials. Both screening methods kept five candidates. The first vote assigned all its weight to configurations of Extra Trees. The same-size control therefore kept five Extra Trees configurations.

The adaptive rule reserved the first three places, then added a LightGBM model and a Random Forest model. The LightGBM candidate was trial 6 when counting from one. Its individual log loss of 0.47449 ranked last among the 15 on the first holdout. The highest-ranked candidate had a loss of 0.25351. After the additional validation rounds, the final vote gave LightGBM 12.5% and trial 14, an Extra Trees model, 87.5%.

On the unseen outer records for that case, the adaptive vote scored **0.41115**, compared with **1.10679** for the same-size control. Across all six cases the averages were 0.44091 and 0.78947. The gain came primarily from fold 5. On **Printing-cylinder banding** the same screening idea hurt. Across its six cases, the adaptive vote averaged 0.83444 ROC AUC, below the same-size control's 0.85495. These examples illustrate why the effect needs to be measured across tasks.

## What did the time budget buy?

The fixed-trial columns sum the training costs of 630 cases. The final column shows how many proposals the method could try per case under the separate matched-time allowance.

| Procedure | Total seconds at 15 trials | Extra validation seconds | Mean final members | Mean trials with matched time |
| --- | ---: | ---: | ---: | ---: |
| Accelerated Caruana | 193.73 | 0.00 | 5.04 | 32.30 |
| Native stacking | 390.90 | 0.00 | 2.91 | 15.00 |
| Unrestricted repeated validation | 475.38 | 268.12 | 5.64 | 11.75 |
| Top 5 by individual score | 308.15 | 114.08 | 4.20 | 21.35 |
| Top 8 by individual score | 368.61 | 168.51 | 4.94 | 16.07 |
| Vote 5 | 314.53 | 113.67 | 4.26 | 20.64 |
| **Adaptive** | **341.97** | **140.98** | **4.32** | **18.55** |
| Ignore cost | 345.27 | 143.36 | 4.31 | 18.38 |
| Uniform | 346.11 | 144.17 | 4.42 | 18.14 |
| Fixed 5 | 292.40 | 99.87 | 3.77 | 22.20 |
| Same size | 365.50 | 157.68 | 4.76 | 17.21 |

Extra validation refers to the two added holdouts. Stacking has its own internal training work, including out-of-fold predictions, in the total. The [complete resource table](resources.csv) separates search, additional validation, selection and final training.

Against repeating all 15 trials, Adaptive reduced additional validation time by **47.4%** and total training cost by **28.1%**. It required 8,578 extra fits across the 630 cases compared with 18,900 for the unrestricted procedure. Under matched time it evaluated about 58% more proposals. Against ordinary accelerated Caruana, however, the extra screening and validation reduced the mean number of proposals from 32.30 to 18.55. This trade-off is important when setting a time limit.

### How comparable were the clocks?

The experiment used the earlier search times for the same prefixes, the same full refit clocks and all 18 earlier control results. We measured fresh screening and selection for the five new methods, including the preliminary vote and two additional validation fits per retained candidate. When probes asked for identical fits, we reused the measured work, charging each method its own full cost. Candidate screening uses the time observed during search to estimate relative expense. Budget matching uses the actual measured cost of the new validation fits.

Across the timing probes, 16,998 of the 17,888 new validation fits could be compared with the earlier validation cache. All corresponding predictions and losses agreed within 10⁻¹². The new measurements took 279.46 seconds for this overlap, compared with 272.12 seconds before, a 2.7% increase. This gives an indication of the variability between measurement sessions.

We sealed the allocation before using the new outer scores. Training time includes preprocessing, search, validation, selection and final training. It excludes downloads, unused timing probes, recording evidence and outer test prediction and scoring. Across all 23 methods the pooled totals ranged from 390.30 to 391.18 seconds, a spread of 0.225%. The largest spread for an individual dataset's six cases together was 1.65%. All 253 method pairs met the limits of 5% per dataset and 2% pooled.

Individual fits varied more. Only 352 of the 630 Adaptive and stacking case pairs were within 5% of each other. The largest case gap was 46.4%. This offline replay is useful for comparing aggregate training work. It cannot guarantee that an individual production fit finishes within a given deadline.

## Recommendations by task

The following counts compare Adaptive against each control under matched total time. The groups are descriptive and were not part of the ten primary tests.

| Task | vs single | vs accelerated Caruana | vs stacking | vs unrestricted repeated validation |
| --- | ---: | ---: | ---: | ---: |
| Binary classification, 32 datasets | 24 / 2 / 6 | 12 / 4 / 16 | 13 / 2 / 17 | 11 / 7 / 14 |
| Multiclass classification, 50 datasets | 29 / 12 / 9 | 10 / 28 / 12 | 29 / 13 / 8 | 18 / 29 / 3 |
| Regression, 23 datasets | 10 / 12 / 1 | 4 / 14 / 5 | 8 / 10 / 5 | 6 / 14 / 3 |

* **Multiclass classification** is the clearest reason to try this option alongside ordinary accelerated Caruana. The matched-time mean log loss was 0.77595 for Adaptive, 0.78190 for accelerated Caruana and 0.86643 for stacking. The median relative reduction against stacking was 1.75%. Against accelerated Caruana it was only 0.035%. A few larger gains affected the means.
* **Binary classification** still merits a direct comparison with native stacking. The matched-time mean AUC was 0.83755 for Adaptive and 0.83396 for stacking. The median paired difference was −0.00124, and stacking won on more binary datasets.
* **Regression** produced 14 practical ties out of 23 against accelerated Caruana. The median relative RMSE reduction against stacking was about 0.20%. Assess each target in its own units.

The classification stack produced convergence warnings in 178 of 492 cases. We retained all of them. On the 29 multiclass tasks without any such warning, Adaptive recorded 14 wins, nine ties and six losses against stacking at matched time. On the 21 multiclass tasks with a warning it recorded 15 wins, four ties and two losses. This retrospective breakdown cannot establish whether a warning caused an error.

## Implications for FLAML

Keep accelerated Caruana available on its own. For a fixed number of trials, consider the adaptive procedure when repeating every configuration costs too much. Under tight time limits, the ordinary accelerated vote remains a strong, simpler choice. The evidence gives little reason to enable the hardest-quarter emphasis or the cost adjustment as separate default features. A new panel should compare the entire adaptive procedure with accelerated voting, unrestricted repeated validation and both stacking configurations before changing the proposed FLAML defaults.

The implementation is confined to the benchmark. The package and upstream pull request are unchanged. The design benefited from earlier studies on these datasets. Freezing the protocol and timing choices limits direct use of outer scores during selection, but an independent confirmation would require new tasks.

## Evidence

The [timing lock](lock.json) covers 6,401 probes. We reproduced every screening decision from the original validation predictions. The [audit](audit.json) covers all 28,980 selected scores, comprising 22,680 unchanged control rows and 6,300 new rows. We recalculated each score from the prediction archives and the original outer test labels. An independent calculation from the [case rows](runs.csv) verified the ten primary comparisons, intervals, adjusted p-values and timing checks.

The [comparison summaries](comparisons.csv), [dataset outcomes](datasets.csv), [seed outcomes](seeds.csv), [candidate counts](lengths.csv), [case decisions](decisions.csv) and [missed members](exclusions.csv) provide the data behind the report.
