# Does Caruana voting transfer to new OpenML tasks?

**At the prespecified 2× budget, weighted voting ranked first on five of nine datasets, including all three regressions.** FLAML's single winner led on three and native stacking led on one. The total training times differed by 0.03% across the three procedures. At 4× the same method won on each dataset. At 1× the single model won on seven datasets.

The direct comparison between voting and the single model met the timing criterion on all nine tasks at every planned budget. At 1× stacking exceeded the tolerance on seven tasks. Treat the three-way ranking at that level as a short-budget stress test.

![Best score and method per dataset at the three planned levels. A dagger marks a training time spread above 5%.](overview.svg)

[Explore by seed offline](explore.html) · [All scores, timings and sensitivity checks](TABLES.md) · [Paired cases](paired.csv) · [Design](../../benchmarks/VALIDATION_PROTOCOL.md)

## Main results

The three planned budgets produced **2,430 completed fits and 87,731 search trials**. Each row below covers the same nine new tasks. Head-to-head cells count wins by the first method. There were no ties in the task means. Mean rank gives each dataset equal weight, with 1 the best possible result.

| Budget | Vote beats FLAML | Vote beats Stack | Stack beats FLAML | Mean rank FLAML | Stack | Vote | Tasks within 5% for all three |
|---|---:|---:|---:|---:|---:|---:|---:|
| [1×](1x/TABLES.md) | 2/9 | 5/9 | 0/9 | **1.22** | 2.56 | 2.22 | 2/9 |
| [2×, primary](2x/TABLES.md) | 6/9 | 5/9 | 2/9 | 1.89 | 2.33 | **1.78** | 9/9 |
| [4×](4x/TABLES.md) | 6/9 | 7/9 | 3/9 | 2.00 | 2.44 | **1.56** | 9/9 |

At 2×, voting beat FLAML on six tasks and led the three-way ranking on five. The difference is **eucalyptus**, where stacking achieved a lower log loss than either alternative. At 4×, one of the seven wins over stacking was just 0.000012 AUC on PhishingWebsites. Counting wins alone can overstate the practical difference.

### Where each procedure helped

- **Regression.** At 2× the vote reduced RMSE relative to FLAML by 5.99% on Moneyball, 1.42% on elevators and 3.46% on diamonds. At 4× the reductions were 4.10%, 6.22% and 4.58%. Even at 1× the vote led on Moneyball and diamonds.
- **Binary classification.** FLAML led on phoneme and PhishingWebsites at every level. On bank-marketing the lead moved from FLAML at 1× to voting at 2× and 4×. The AUC advantage of voting over FLAML was 0.002602 at 2× and 0.000969 at 4×.
- **Multiclass classification.** The three methods each led one task at both 2× and 4×. At 2× stacking scored 0.769164 log loss on eucalyptus, voting 1.079375 on Gesture Phase and FLAML 0.297687 on Jungle Chess. The vote's loss on Jungle Chess fell from 0.397501 at 2× to 0.271411 at 4×, still behind FLAML's 0.253097.
- **More than 40,000 rows.** On the three largest tasks, voting led on bank-marketing and diamonds at both 2× and 4×. FLAML won on Jungle Chess. The panel gives no clear rule for choosing a method from row count alone.

All three methods improved their task means on all nine datasets when moving from 1× to 2×. Going from 2× to 4× improved voting and stacking on every task. FLAML improved on eight, with log loss on eucalyptus increasing from 0.826945 to 0.903881. Each level was a fresh search.

### Robustness

The vote's earlier [18 wins in 20 tasks against FLAML](../multiseed/REPORT.md) became six of nine at both 2× and 4× on this disjoint panel. The panels differ in tasks and resource settings. We keep their results separate.

- At 2× the vote beat FLAML on **6, 3 and 6** tasks at seeds 42, 137 and 2026 respectively. Its wins on Moneyball, diamonds and eucalyptus held for all three seeds. Against stacking it won on **6, 6 and 8** tasks. At 4× the corresponding counts were **6, 5 and 6** against FLAML and **6, 7 and 7** against stacking.
- Averaging seeds per fold at 2× gave voting 52 wins and 38 losses against FLAML over the 90 folds. Across 270 individual cases the record was 139 wins, 4 ties and 127 losses. Using each dataset's median of the 30 paired differences gave voting five wins against FLAML and six against stacking. These views use the same test observations.
- Excluding PhishingWebsites, where 68.4% of test rows have an exact predictor match in the training partition, left voting ahead of FLAML on six of eight datasets at both 2× and 4×. It beat stacking on five of eight at 2× and six of eight at 4×.
- The validation-only Auto rule chose voting on 233 of 270 cases at 2×. Its task means beat FLAML on six datasets and stacking on six. The independent ranking uses the raw vote throughout.

## What the time budget buys

| Budget | Target per method | FLAML fit s | Stack fit s | Vote fit s | Spread | Median individual spread | 90th percentile |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1× | 321 s | 321.77 | 386.06 | 321.60 | **20.04%** | 24.70% | 50.82% |
| 2× | 642 s | 642.09 | 642.28 | 642.10 | 0.03% | 13.94% | 35.06% |
| 4× | 1,284 s | 1,285.35 | 1,281.90 | 1,286.41 | 0.35% | 11.75% | 29.04% |

Spread is the largest time divided by the smallest minus one. The two rightmost columns compare three fits for the same dataset, fold and seed. The time target applies to the **sum of 30 fits** per method and dataset. The largest three-way task spread was 0.77% at 2× and 1.10% at 4×. Both levels met the 2% overall target.

**At 1×, stacking reached the nine-trial minimum on 240 of 270 fits.** It spent 76% of its measured training time after search. On seven tasks the three-way spread ranged from 7.59% to 39.15%, with stacking always slowest. Only phoneme and elevators met the 5% threshold. On those two tasks FLAML won twice and the two ensembles split their head-to-head comparison. An exploratory check comparing only FLAML and voting found a maximum task spread of 0.69% at 1×. Their seven-to-two result therefore holds under pairwise time matching.

**Search and combination compete for time.** At 2× FLAML completed 43.94 trials per fit on average, voting 32.28 and stacking 22.90. The single model from the voting search trailed the independent FLAML search on all nine tasks. The vote improved on its own single winner on eight, enough to beat independent FLAML on six. At 1× combining configurations improved on the underlying single winner on seven datasets but beat independent FLAML on only two. This explains why testing the vote against only its own base model would give an incomplete picture.

**Prediction has a separate cost.** At 2× a complete test fold took an average of 13.03 ms for FLAML, 17.75 ms for stacking and 24.33 ms for voting. The vote used 4.92 distinct configurations on average, rising to 6.52 at 4×, when prediction took 36.01 ms. These are batch times across different fold sizes. They do not estimate single-request latency.

## Exploratory midpoint after the timing check

We added a [separate 1.5× run](../../benchmarks/VALIDATION_SUPPLEMENT.md) after observing the 1× overruns. All nine datasets met the three-way 5% timing threshold at this level. The overall spread was **0.22%**, with a maximum of 1.06% on any one dataset. The total training times were 482.07 s for FLAML, 483.13 s for stacking and 482.58 s for voting. The additional 810 fits completed 20,840 trials, bringing the totals across all four levels to **3,240 fits and 108,571 trials**.

FLAML and voting each ranked first on four datasets with the same mean rank of 1.78. Stacking ranked first on eucalyptus and averaged 2.44. The vote led on all three regressions and on bank-marketing, where the AUC advantage over FLAML was only 0.000082. On Gesture Phase the winner changed from FLAML at 1.5× to voting at 2×.

The vote beat FLAML on five task means and stacking on six. Against FLAML it won 36 of the 90 fold means and four of the nine median paired comparisons. The task-mean result at 1.5× is sensitive to aggregation. This extra measurement uses the same tasks and was added after the main study. It cannot establish a universal time threshold.

[Midpoint scores and timing](1.5x/TABLES.md) · [Paired cases](1.5x/paired.csv) · [Raw fits](1.5x/runs.json) · [Summary](1.5x/summary.json)

## Implications for FLAML

The results support **offering weighted voting as an option**. Regression is the clearest use case in this sample. For tight training or serving budgets the single winner remains a good starting point. The practical choice depends on the cost of the search and final refits, the task and the importance of inference latency. This small panel and the changes across seeds give insufficient grounds to replace the current default.

### Method selection rules

Apply the training and serving constraints first. Use the task-specific rows to choose which methods to evaluate within those constraints.

| Situation | Recommendation | Evidence from the validation |
|---|---|---|
| Tight training budget | Start with **FLAML single**. Measure total fit time and reserve time for the final refit. | At 1× it beat voting on seven of nine tasks at comparable times. Stacking exceeded the three-way timing tolerance on seven tasks. |
| Low inference latency is a priority | Start with **FLAML single**. Benchmark the candidates at the expected batch size and concurrency. | At 2×, prediction averaged 13.03 ms per test fold for the single model, 17.75 ms for stacking and 24.33 ms for voting. |
| Regression with room for ensemble refits | Try **Caruana voting** first alongside the independent single-model baseline. | Voting had the lowest mean RMSE on all three regression tasks at 1.5×, 2× and 4×. Its RMSE reductions versus the single model at 2× ranged from 1.42% to 5.99%. |
| Binary classification evaluated by ROC AUC | Start with **FLAML single** and compare it with voting if the budget allows. | The single model led on two of three tasks at every budget. Voting led on bank-marketing from 1.5× onward. |
| Multiclass classification evaluated by log loss | Compare **all three** if the budget allows. Use **stacking** when it delivers a repeatable, practically meaningful gain within the measured constraints. | At 2× and 4×, each method led on one task. Stacking led on eucalyptus at both budgets. |
| Dataset size is the only information available | Use **FLAML single** as the baseline and compare candidates on representative validation splits. | At 2× and 4×, voting led on two of the three tasks above 40,000 rows and the single model led on the third. |

Set the minimum worthwhile improvement in the task metric before comparing methods. Compare the candidates on the same validation splits and several search seeds, charging the full measured fit time, including ensemble construction. Choose the simplest candidate that meets deployment constraints when the measured gains are too small or vary across seeds. Reserve the final test set for evaluating the selected procedure. The 1× to 4× multipliers describe the study's task-specific allowances. Calibrate time in seconds on the target hardware.

[Results by task and budget](TABLES.md) · [Exploratory midpoint](1.5x/TABLES.md)

## How to read the experiment

We selected nine new tasks from the [OpenML AutoML Benchmark classification suite](https://www.openml.org/s/271) and [regression suite](https://www.openml.org/s/269). None shares a task ID, dataset ID, name or data file checksum with the [earlier twenty tasks](../multiseed/REPORT.md). Six exceed the previous maximum of 7,063 rows. The [protocol](../../benchmarks/VALIDATION_PROTOCOL.md) and [panel](../../benchmarks/validation_panel.json) fixed the design and the primary budget before scoring. The nine tasks are a deliberate sample with three tasks per metric. Each task counts once.

For every budget, each procedure fit a new model on every official training fold with each of three FLAML search seeds (42, 137 and 2026). We kept all rows of the ten official partitions, repeat 0 and sample 0. No method reused fitted models across budgets. Each score is the mean over seeds within each test fold, then over folds. We maximize ROC AUC for binary classification, minimize log loss for multiclass classification and minimize RMSE for regression. The absolute tie tolerance is 1e-10. Ranks use the three independent procedures, with averaged ranks for ties. Raw scores from different tasks have different units.

- **FLAML** selects one configuration and refits it on the full outer training partition.
- **Stack** uses FLAML 3.1.0's native stacking with one worker. We recorded the fitted learners and meta-learner.
- **Vote** uses [CaruanaAutoML](../../flaml_ensemble/automl.py). Selection tries 15 positions with replacement from up to 50 configurations. The best retained prefix determines weights by frequency. The final model averages class probabilities or numeric predictions. A validation-only choice between the vote and its own single winner appears as Auto in the detailed tables. Both predictions share one search.

All procedures use Random Forest, Extra Trees and LightGBM in round-robin order. They share the 4–128 tree range, one model thread and a 20% internal holdout for tuning. Voting uses that holdout for selection too. The benchmark controls the search space and stopping rule. Results apply to these settings.

### Time accounting

The training-only pilot ran 18 trials with seed 701 on the training side of fold 0 for each task and method. The base allowance was 70% of the slowest pilot time rounded up to 0.1 s, with a 0.4 s floor. This yielded nominal per-fit ranges of 0.4–2.9 s, 0.8–5.8 s and 1.6–11.6 s at 1×, 2× and 4×. The runner scheduled the longest jobs first across four workers.

Each method has its own total allowance for all 30 fits of a dataset at one level. The [controller](../../benchmarks/timed.py) uses elapsed times to adjust later allowances, stops between trials and charges preprocessing, tuning, validation, selection, full refits and stack construction. It includes all overshoots. Data loading, copies, imports, writing records and test prediction are outside the training clock. The 9–300 trial limits and the cost of the final model can prevent exact time matching. A single fit or seed may receive a different share of the total. New measurements on another machine can yield different trial counts and winners.

### External validity and data sources

The effective sample for comparing methods is nine datasets at each budget. The 810 planned cases and the 270 extra cases share observations across folds, seeds and time levels. They are dependent. These are descriptive results. The 2× comparison was chosen in advance. The other budgets measure sensitivity, and the large-task subset has only one example per metric.

The [input audit](data_checks.csv) verified checksums, disjoint row indices and complete test coverage in all 90 official partitions. Equal predictor values still occur across the split on PhishingWebsites (7,564 test rows), diamonds (623) and phoneme (14). Identical predictors can have different labels. The official folds also leave several deployment questions open.

- [Bank Marketing](https://www.openml.org/d/1461) includes the duration of the last contact, unavailable before making a call. See S. Moro, R. Laureano and P. Cortez, *Using Data Mining for Bank Direct Marketing*, ESM 2011.
- [Gesture Phase Segmentation](https://www.openml.org/d/4538) contains observations from a small set of videos. These folds do not measure performance on new videos or speakers. See P. K. Wagner, S. M. Peres, R. C. B. Madeo, C. A. M. Lima and F. A. Freitas, *Gesture Unit Segmentation Using Spatial-Temporal Information and Machine Learning*, FLAIRS 2014, pp. 101–106.
- [Moneyball](https://www.openml.org/d/41021) predicts runs scored from team statistics including information from the same season. The official folds do not test forecasting future seasons.
- The other tasks are [phoneme](https://www.openml.org/d/1489), [PhishingWebsites](https://www.openml.org/d/4534) by R. M. A. Mohammad, L. McCluskey and F. Thabtah, [eucalyptus](https://www.openml.org/d/188), [Jungle Chess](https://www.openml.org/d/41027), [elevators](https://www.openml.org/d/216) and [diamonds](https://www.openml.org/d/42225).

## Reproduction and records

A preliminary launch was stopped to correct error reporting before inspecting scores. The measured run started from scratch under a new source digest. No incomplete records entered the analysis. Rebuilding the results from checkpoints reproduced the recorded files byte for byte. An independent calculation from the paired CSVs and raw records verified all 1,080 cases against the 90 official partition sizes, including task means, ranks, aggregate timings, trial counts and win counts.

[Commands](../../README.md#reproduce-the-external-validation) · [Paired cases](paired.csv) · [Input checks](data_checks.csv) · [Reporting code](../../benchmarks/validation_report.py)

| Budget | Raw fits | Audited summary | Detailed tables |
|---|---|---|---|
| 1× | [JSON](1x/runs.json) | [JSON](1x/summary.json) | [Scores and timings](1x/TABLES.md) |
| 2× | [JSON](2x/runs.json) | [JSON](2x/summary.json) | [Scores and timings](2x/TABLES.md) |
| 4× | [JSON](4x/runs.json) | [JSON](4x/summary.json) | [Scores and timings](4x/TABLES.md) |
