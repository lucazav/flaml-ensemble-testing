# Which candidates deserve a second and third validation?

**Checking the five best individual candidates again saved 35.2% of total training time at 15 trials. It also discarded models that helped the unrestricted vote.** Across 105 datasets, this five-candidate procedure beat repeated validation of every candidate on nine datasets, tied on 60 and lost on 36. With the same total training time it could search more broadly and recorded 29 wins, 48 ties and 28 losses against unrestricted repeated validation. Those counts leave substantial uncertainty about the difference between the two procedures.

For a **short training window**, we would keep accelerated Caruana with its original validation sample as the first voting method to try. With the same time allowance, it evaluated 32.30 configurations per fit on average. The five-candidate procedure evaluated 21.35 and lost to the accelerated vote more often than it won. If **the list of 15 configurations is fixed** and the training budget permits it, repeating validation on the entire list remains a useful option. Retaining eight candidates was a less expensive compromise. If there are only five places, the contribution to a preliminary vote is worth testing as the screening criterion.

[Explore all 18 methods](explore.html) · [Read the complete tables](TABLES.md) · [Find the datasets and their sources](../study105/sources.csv) · [Review the frozen protocol](../../benchmarks/shortlist/PROTOCOL.md) · [Reproduce the study](../../benchmarks/shortlist/README.md)

## Why try a shorter list?

In the [earlier study](../study105/REPORT.md), FLAML proposed configurations using its usual internal validation sample. An additional procedure fitted each configuration on two more partitions of the training data. Caruana used all three validation results to choose its final weighted average. This reduced the influence of a single favorable split. With the same 15 trials, it improved on the accelerated vote on 39 datasets, tied on 54 and lost on 12. It also spent more than half of its total training time on those extra fits. Under a common time allowance the balance reversed.

The new study asks whether we can save time by deciding which candidates merit the extra work. A candidate is one combination of an algorithm and its settings. Several candidates can be Random Forest models with different settings, for example. A trial means one proposal by the search. Training that proposal on two more subsets costs two additional fits. It still counts as a single trial.

## How we chose the candidates

We kept the same three starting configurations, search history and outer test partitions as before. FLAML 3.1.0 used its cost-frugal optimizer with Random Forest, Extra Trees and LightGBM in rotation. Search evaluated candidates using a 20% internal holdout. Only after a search prefix was complete did we choose the shortlist. The extra validation results could change which candidates received weight. They could not change which configurations FLAML proposed.

| Method | Who qualifies? | How is the final vote chosen? |
| --- | --- | --- |
| **Top 5** | The five candidates with the best individual scores on the first holdout. This is the primary method chosen in advance. | Refit those five on two additional training partitions. Select a weighted vote using all three validation results. |
| Top 3 | The three highest-ranked individuals. | Same three-partition procedure, with a tighter limit. |
| Top 8 | The eight highest-ranked individuals. | Same three-partition procedure, with a wider choice. |
| Vote 5 | Run accelerated Caruana on the first holdout and keep the five candidates with the highest voting weights. Break ties by individual performance, then earlier trial. | Repeat validation on the retained candidates. Build a fresh vote on all three partitions. Both rounds of selection count toward training time. |
| Screen 5 | The same candidates as Top 5. | Build the vote using the original holdout alone. This comparison separates the effect of screening from that of extra training. |

If a timed search completes fewer trials than there are places, it keeps every candidate. A shortlist defines who is eligible. The final vote can use fewer models. For instance, at 15 trials, Top 5 used 4.20 final members per fit on average. Caruana could still make 15 picks with replacement and give a higher weight to a model picked several times. The three validation partitions contribute equally. They can overlap. The first partition also guided the original search.

## The ten primary comparisons

The study covers 32 binary classification tasks, 50 multiclass tasks and 23 regression tasks. Each task contributes six test scores per method and budget, from folds 0 and 5 with seeds 42, 137 and 2026 on each fold. We average these six scores before counting an outcome. Every dataset contributes one outcome.

A win requires a ROC AUC increase above 0.001 for binary classification, a log loss reduction above 1% for multiclass classification or an RMSE reduction above 1% for regression. The percentage is relative to the method in the baseline column. The reverse changes count as losses. Differences inside those margins count as practical ties.

| Budget | Baseline | Top 5 won | Tied | Top 5 lost | 95% interval for net wins, percentage points | Adjusted p |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 15 trials | Best single model | 61 | 33 | 11 | +34.3 to +60.0 | 2.28 × 10⁻⁹ |
| 15 trials | Original Caruana | 28 | 55 | 22 | −7.6 to +19.0 | 1.000 |
| 15 trials | Accelerated Caruana | 28 | 55 | 22 | −7.6 to +19.0 | 1.000 |
| 15 trials | Native FLAML stacking | 47 | 30 | 28 | +2.9 to +33.3 | 0.760 |
| 15 trials | Repeated validation of all candidates | 9 | 60 | 36 | −37.1 to −14.3 | 0.000154 |
| Matched time | Best single model | 58 | 30 | 17 | +24.8 to +52.4 | 0.0000344 |
| Matched time | Original Caruana | 28 | 50 | 27 | −12.4 to +15.2 | 1.000 |
| Matched time | Accelerated Caruana | 23 | 47 | 35 | −25.7 to +2.9 | 0.979 |
| Matched time | Native FLAML stacking | 46 | 25 | 34 | −3.8 to +27.6 | 0.534 |
| Matched time | Repeated validation of all candidates | 29 | 48 | 28 | −13.3 to +15.2 | 1.000 |

**Top 5 met the improvement criteria against the best single model under both budgets.** At 15 trials the significant difference against unrestricted repeated validation favored the unrestricted method. Top 5 had more wins than losses against native stacking in both comparisons. Neither comparison met both statistical requirements. The single model is selected by validation and refitted. Its identity is never chosen from the outer test answers. Original and accelerated Caruana produced identical predictions in all 630 fixed-trial cases, so those two rows agree.

Net wins mean the share of datasets won minus the share lost. A 20 percentage point difference describes the balance of outcomes across datasets. It does not measure a 20% accuracy gain. We used 10,000 bootstrap samples of datasets within each metric for the interval. We also used two-sided paired Wilcoxon tests on differences expressed in practical margin units and corrected the ten p-values together using Holm's method. A directional improvement required full coverage, timing compliance where applicable, a positive lower interval bound and adjusted p below 0.05. The interval uses the number of wins and losses. The test also takes the sizes of the changes into account. This helps explain why the 15-trial comparison with stacking has a positive interval but fails the statistical test.

## What did the extra fits buy?

The next comparisons examine individual design choices. The numbers are **wins / ties / losses for the first method**. They are descriptive. The fixed-trial column uses the same proposed configurations on both sides. Under matched time, the search can reach different numbers of trials.

| Decision | Methods compared | 15 trials | Matched time |
| --- | --- | ---: | ---: |
| Restrict the ordinary vote to five candidates | Screen 5 vs accelerated Caruana | 8 / 75 / 22 | 19 / 60 / 26 |
| Add two validation partitions to that same rule | Top 5 vs Screen 5 | 32 / 61 / 12 | 29 / 49 / 27 |
| Cut the list from five to three | Top 3 vs Top 5 | 10 / 72 / 23 | 19 / 55 / 31 |
| Widen the list from five to eight | Top 8 vs Top 5 | 34 / 62 / 9 | 25 / 53 / 27 |
| Rank by contribution to an initial vote | Vote 5 vs Top 5 | 17 / 79 / 9 | 25 / 66 / 14 |
| Compare the wider list with checking every candidate | Top 8 vs unrestricted repeated validation | 10 / 73 / 22 | 23 / 58 / 24 |
| Compare the preliminary vote with checking every candidate | Vote 5 vs unrestricted repeated validation | 10 / 65 / 30 | 36 / 46 / 23 |
| Compare the preliminary vote with ordinary accelerated selection | Vote 5 vs accelerated Caruana | 29 / 60 / 16 | 23 / 56 / 26 |

The first two rows separate the effects. Restricting the ordinary vote to the five highest individual scores often removed useful choices. Running the two extra validations helped when holding that restriction constant. This benefit became less clear when those extra fits competed with the search for training time.

**Top 8 was the most promising fixed-trial compromise among the new procedures.** It beat accelerated Caruana on 38 datasets, tied on 53 and lost on 14. It used 22.5% less total time than checking the entire 15-trial list. **Vote 5 was the more promising five-place rule under matched time.** Against accelerated Caruana, its 23 wins and 26 losses leave little basis for making it the default. We chose the primary comparisons before seeing these results. The exploratory observations need a new panel before a general recommendation.

## How often did we screen out a useful model?

For each case with 15 trials, we inspected the final weights of the unrestricted repeated vote. A missed member is a candidate with positive weight there that was absent from the shortlist. The missed weight is the sum of those omitted shares. This is a retrospective check. The shortlist selection has no access to those weights on the additional splits.

| Method | Cases missing at least one member out of 630 | Mean share of the unrestricted vote excluded | Cases retaining at least one highest-weight member |
| --- | ---: | ---: | ---: |
| Top 3 | 602 | 46.3% | 433 |
| Top 5 | 515 | 29.3% | 514 |
| Top 8 | 375 | 14.8% | 573 |
| Vote 5 | 507 | 27.0% | 532 |

In **350 of the 630 cases**, the unrestricted repeated vote used more than five models. No five-place rule could retain all of them. In the other 280, all members could fit. Ranking by individual score still missed at least one in 165 cases. In total, Top 5 omitted a useful member in 515 cases. Within these 515 cases it recorded 106 practical wins, 237 ties and 172 losses against unrestricted repeated validation. Omitting a model did not always hurt. Rebuilding the vote can change the weights on the retained candidates.

In the 115 cases that retained every final member, Top 5 returned byte-identical predictions in 114. In the remaining case the shorter candidate list changed the later greedy picks and produced a different best prefix. The [case-level evidence](exclusions.csv) records these individual decisions. These case counts answer a different question from the primary results, where we first average six cases per dataset.

### An example from Wheat Seeds

The task is to predict a wheat variety. Lower log loss is better. In test fold 0 with seed 42, Top 5 and Vote 5 agreed on four candidates. Using trial numbers starting at one, the individual ranking retained trial 2 and the preliminary vote retained trial 12 in its place. The other four were trials 1, 5, 8 and 11.

After repeated validation, Top 5 put the entire weight on trial 2. Its test log loss was **1.85596**. Vote 5 used trials 8, 11 and 12 with weights of approximately 40%, 26.7% and 33.3%. Its loss was **0.18337**. Across the six cases, the two methods averaged 0.44127 and 0.16250 respectively. In the other five cases their test scores were the same. This example shows how an individually lower-ranked candidate can change the combination and how one difficult case can affect the average on a small dataset.

## How much search did the time savings buy?

At a fixed limit of 15 proposals, checking every candidate involves 30 additional fits per case. The five-candidate procedure requires ten. Across all 630 cases it reduced the extra validation cost from 268.12 to 114.08 seconds, a 57.5% saving on that stage. Total training cost fell from 475.38 to 308.15 seconds. The cost of fitting different candidates varies, and preparing the extra splits is required at any shortlist size.

| Method | Summed training seconds at 15 trials | Mean final models at 15 trials | Mean trials with matched time | Matched-time wins / ties / losses vs accelerated Caruana |
| --- | ---: | ---: | ---: | ---: |
| Accelerated Caruana | 193.73 | 5.04 | 32.30 | — |
| Repeated validation of all candidates | 475.38 | 5.64 | 11.75 | 24 / 42 / 39 |
| Top 3 | 257.37 | 2.77 | 25.79 | 23 / 44 / 38 |
| Top 5 | 308.15 | 4.20 | 21.35 | 23 / 47 / 35 |
| Top 8 | 368.61 | 4.94 | 16.07 | 24 / 45 / 36 |
| Vote 5 | 314.53 | 4.26 | 20.64 | 23 / 56 / 26 |
| Screen 5 | 184.45 | 4.14 | 33.92 | 19 / 60 / 26 |

At matched time, Top 5 evaluated **81.7% more configurations than checking every candidate again**. This additional search largely closed the gap in the counts of wins and losses. It still left fewer opportunities to discover useful configurations than the ordinary accelerated vote. Top 5 and unrestricted repeated validation had opposite winners for different seeds on 33 datasets. The [seed table](TABLES.md#sensitivity-to-random-seeds) shows how the counts changed with the seed.

### What equal time means here

We used the measured stages from the [previous 105-task benchmark](../study105/REPORT.md) for all 13 controls and for exactly shared search prefixes and final model fits. We ran fresh screening, selection and extra validation for the five new methods. When several probes required the same candidate and split, the experiment reused the fit. Each method paid its entire measured cost in its own budget. We compared the 15,120 fresh fits that overlapped earlier validation measurements. Their predictions and losses agreed within 10⁻¹². Their measured time was 240.14 seconds compared with 234.74 seconds before, a 2.3% increase. This is a useful indication of ordinary measurement variability.

These are offline comparisons of measured training stages. The reference for each dataset was the sum of its six native stacking fits at 15 trials. We used timing and complete trial counts to select the allocations before scoring the new methods. Data downloads, unused probes, recording evidence and predicting or scoring on the outer test rows were outside the budget. The maximum difference between any two methods' six-case totals was 1.65% on a dataset. Pooled totals ranged from 390.30 to 391.18 seconds, a spread of about 0.225%. All 153 method pairs passed the 5% dataset and 2% pooled limits on the complete panel.

A single fit could take longer or finish sooner. Only 383 of 630 individual Top 5 fits were within 5% of the corresponding stacking time. These results cannot guarantee a deadline on an individual fit, or the same trial counts in a different deployment.

## How results varied by task

The following counts compare Top 5 with three controls at matched time. A higher ROC AUC is better. Lower log loss and RMSE are better.

| Task | vs accelerated Caruana | vs unrestricted repeated validation | vs native stacking |
| --- | ---: | ---: | ---: |
| Binary classification, 32 datasets | 9 / 8 / 15 | 8 / 11 / 13 | 11 / 4 / 17 |
| Multiclass classification, 50 datasets | 8 / 26 / 16 | 14 / 23 / 13 | 26 / 12 / 12 |
| Regression, 23 datasets | 6 / 13 / 4 | 7 / 14 / 2 | 9 / 9 / 5 |

On the 50 multiclass datasets, the mean matched-time log loss was 0.79142 for Top 5, 0.78158 for Vote 5, 0.78190 for accelerated Caruana, 0.78017 for unrestricted repeated validation and 0.86643 for stacking. On the 32 binary tasks, the corresponding mean AUC values were 0.83800, 0.83924, 0.83582, 0.83734 and 0.83396. A small number of large changes can move a mean even when a method loses more often. For example, Top 5 obtained the higher mean AUC against native stacking while losing on 17 of 32 datasets. We report regression outcomes by dataset because target units differ.

## What we would change in FLAML

* **Keep accelerated Caruana as the first voting option for short time budgets.** None of the selective procedures won more often than it lost against that control at matched time.
* **For a fixed list and sufficient time, consider repeated validation on the full list.** If the extra cost is too high, testing eight of the 15 candidates captured more of the benefit than testing three or five.
* **For a five-place constraint, consider ranking by the first vote.** A useful next test would reserve places for models that improve the vote on validation cases where its strongest members still make mistakes. The current experiment tested weighting by the preliminary vote and simple individual rankings. It did not test a new adaptive rule.

The panel reuses 69 earlier problems and 36 subsequent classification problems. It includes data from UCI, OpenML, Rdatasets and other public sources. The earlier results helped motivate these hypotheses. Freezing the new protocol and timing choices limits direct use of test answers, but the panel remains familiar. An independent experiment would be needed to confirm a new default. The five new methods are implemented in research code only. The FLAML pull request and distributed estimators are unchanged.

## Evidence

The [timing lock](lock.json) covers 6,591 probes and 16,286 fresh validation fits. The [audit](audit.json) covers 22,680 scores, including 16,380 unchanged control rows and 6,300 new rows. We recalculated every score from archived predictions and the original outer test labels. All ten primary comparisons were also recomputed independently from the [selected cases](runs.csv). The [comparison table](comparisons.csv), [dataset outcomes](datasets.csv), [seed outcomes](seeds.csv), [training costs](resources.csv) and [shortlist exclusions](exclusion_summary.csv) make the intermediate results available for review.
