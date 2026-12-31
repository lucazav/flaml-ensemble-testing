# Does an enhanced Caruana vote beat FLAML stacking?

**The enhanced vote looks promising with a portfolio, but the nine new datasets do not establish that it is superior to stacking.** At matched training time and with three predefined starting configurations, it beat native stacking on four new datasets, tied on five and lost on none. With six starts it won on five, tied on three and lost on one. Neither result passed the statistical test specified before validation.

**The original vote is still a strong choice when time is limited.** With six starts on the 60 development tasks, the enhanced version beat the original vote on 23 tasks and lost on 11 when both received 15 trials. Under the same training time it won on 14 and lost on 25. On the nine new tasks at matched time it won on one, tied on six and lost on two. The extra computation can consume time that the original vote uses to evaluate more models.

[Explore the paired results offline](explore.html) · [Read all comparisons](TABLES.md) · [Inspect the frozen protocol](../../benchmarks/specialists/PROTOCOL.md) · [Reproduce the study](../../benchmarks/specialists/README.md)

## Independent validation on nine larger datasets

Stacking trains one more model to combine predictions. The Caruana vote gives more weight to models that are selected repeatedly because they help the group predict well. The term *portfolio* means a list of model settings that FLAML must try first. Standard CFO uses FLAML’s usual starts for this search space. Each trial evaluates one configuration. The [method descriptions](#what-we-changed-one-step-at-a-time) explain the individual changes.

We tested the same two budget rules, three initializations, three seeds and two outer test folds used in development. All 162 external cases completed. We verified identical configuration sequences through trial 15 for native stacking and the original holdout vote in every case. The combined method uses three-fold feedback and shares the same specified starts. Its recipe was fixed before any external model training.

Every cell below gives the number of datasets where the candidate **won / tied / lost** against the reference. A win needs an increase of more than 0.001 in binary ROC AUC or a reduction of more than 1% in multiclass log loss or regression RMSE. The opposite changes are losses. Smaller differences are ties. Both sides of each comparison use the same starting conditions. “Original” refers to holdout Caruana voting. “Combined” uses three-fold validation, adding probability calibration for multiclass classification and a fixed mixture of regional specialists for regression.

| Candidate and reference | Budget | Standard CFO | Three starts | Six starts |
| --- | --- | ---: | ---: | ---: |
| Original vs stacking | 15 trials | 2 / 3 / 4 | 4 / 3 / 2 | 4 / 4 / 1 |
| Combined vs stacking | 15 trials | 4 / 4 / 1 | 5 / 4 / 0 | 5 / 4 / 0 |
| Combined vs original | 15 trials | 4 / 5 / 0 | 4 / 5 / 0 | 2 / 6 / 1 |
| Original vs stacking | Matched time | 3 / 5 / 1 | 4 / 3 / 2 | 4 / 4 / 1 |
| Combined vs stacking | Matched time | 3 / 4 / 2 | 4 / 5 / 0 | 5 / 3 / 1 |
| Combined vs original | Matched time | 1 / 5 / 3 | 2 / 6 / 1 | 1 / 6 / 2 |

At 15 trials the combined method used 104.2%, 109.9% and 99.7% of the total stacking cost with standard, three and six starts respectively. The original vote used 40.0%, 46.7% and 42.7%. Equal trial counts can therefore hide substantial cost differences.

The three primary questions compare the combined vote with stacking at matched time. The largest time difference across any dataset and initialization was below 0.46% after summing the six cases. The largest difference across an entire panel was below 0.081%. Costs were matched using measured training stages offline. Individual cases can exceed or underspend their own allowance.

| Start | Wins minus losses, divided by nine | 95% bootstrap interval | Two-sided p | Holm-adjusted p | Superiority established? |
| --- | ---: | ---: | ---: | ---: | --- |
| Standard CFO | +11.1% | −33.3% to +55.6% | 0.8203 | 0.8203 | No |
| Three starts | +44.4% | +33.3% to +66.7% | 0.0195 | 0.0586 | No |
| Six starts | +44.4% | 0.0% to +66.7% | 0.0391 | 0.0781 | No |

The intervals summarize how often one method wins after subtracting losses. They use 10,000 resamples of datasets within each task type. The paired Wilcoxon tests instead use the signed **size** of each score change in units of the practical threshold. Holm correction accounts for examining three initializations. We required full time matching, a positive lower interval bound and an adjusted p below 0.05. None satisfied all three requirements. With only three datasets per task type, the uncertainty estimates are coarse. A result of zero losses after averaging does not guarantee zero losses for any one seed.

### Where did the gains come from?

- **Multiclass classification contributed three of the five six-start wins.** At matched time the combined method reduced log loss relative to stacking by 55.35% on pen digits, 3.20% on the health survey and 10.37% on comics. On pen digits the stack scored 0.205489 and the combined method 0.091745. The original vote did even better at 0.046032. A gain against stacking does not establish that a new voting component is responsible.
- **Binary classification was sensitive to the initialization.** With six starts at matched time the combined vote improved AUC by 0.00126 on smoking and 0.00507 on taxi tips. Its one practical loss was simulated credit default, where AUC fell from 0.937070 to 0.935916. With three starts the ranking reversed on that task.
- **All three regression tasks were practical ties between the combined method and stacking at matched time under every initialization.** Static specialists and regional routing also tied the original vote on all three regression tasks at 15 trials. More training rows did not translate into a consistent gain from local weights.
- **An input split occasionally helped.** With 15 trials, Chicago taxi tips was the only external dataset where the static mixture improved the original vote under each of the three starts. With six starts, four of six cases found a useful split on the hour of the ride. AUC rose from 0.64479 to 0.64668. With six starts at matched time, routing lost to the original vote on four tasks and tied on five, despite using positive regional weights in 29 of 54 cases.

Across the four tasks with fewer repeated inputs, the combined method versus stacking at matched time scored 0 / 2 / 2 for CFO, 2 / 2 / 0 for three starts and 2 / 1 / 1 for six. With the alternative check that retains only individual cases within 5% of the paired allowance and requires every seed, six starts retained 43 of 54 cases and all nine tasks. The result was 5 / 4 / 0. These are exploratory checks. [All individual scores](TABLES.md#individual-external-scores) include losses as well as improvements.

### What should a FLAML user do?

| Situation | What to try | Reason |
| --- | --- | --- |
| Training time is the binding constraint | Compare original Caruana voting with native stacking on the same initial configurations. | In the external six-start comparison the original vote could evaluate 36.8 trials on average, the combined method 15.2 and stacking 15. The combined method rarely improved on the original at this budget. |
| The number of configurations is capped and training can take longer | Try three-fold validation, particularly with a portfolio. Evaluate calibration separately for multiclass log loss. | At 15 trials with three starts the combination won four times and tied five times against the original on new tasks. It used 2.35 times the training cost of the original vote. |
| A business segment appears to need its own model | Require repeated out-of-sample improvements over a global vote before selecting regional weights. | Most fixed-trial comparisons tied. The development improvement in regression came from one dataset and did not recur on the three new regression tasks. |
| Prediction response time matters | Measure the deployed alternatives on the serving hardware. | With six starts at matched training time the external median for one warm row was 6.09 ms for stacking. The component-based estimates were 10.35 ms for the original vote and 9.45 ms for the combination. |
| Choosing what to propose upstream | Keep voting optional and expose its costs. Keep regional routing and the combined recipe experimental. | An optional vote offers a useful trade-off. This study does not justify replacing stacking or changing FLAML defaults. |

### Where the nine tasks come from

The new panel contains three tasks of each type. It has a median of 12,579 rows per dataset, compared with 487 in development. Four development tasks already had at least 10,000 rows. The larger median therefore describes the panels as a whole. It does not mean every new dataset exceeds the previous maximum of 28,155 rows. The new panel is a selected set of public tasks, including one simulation. It is not a representative sample of production problems or a single official benchmark suite.

| Task and source | Outcome to predict | Rows | Predictors | Repeated inputs |
| --- | --- | ---: | ---: | ---: |
| [AER workplace smoking survey](https://vincentarelbundock.github.io/Rdatasets/doc/AER/SmokeBan.html) | Whether a worker smokes | 10,000 | 6 | 92.6% |
| [ISLR simulated credit defaults](https://vincentarelbundock.github.io/Rdatasets/doc/ISLR/Default.html) | Whether an account defaults | 10,000 | 3 | 0.0% |
| [modeldata Chicago taxis](https://vincentarelbundock.github.io/Rdatasets/doc/modeldata/taxi.html) | Tip category | 10,000 | 6 | 4.3% |
| [UCI pen digits on OpenML, dataset 32](https://www.openml.org/d/32) | Which digit was written | 10,992 | 16 | 0.0% |
| [National Health Interview Survey](https://vincentarelbundock.github.io/Rdatasets/doc/stevedata/mm_nhis.html) | Health rating | 18,790 | 8 | 56.5% |
| [OpenIntro comics](https://vincentarelbundock.github.io/Rdatasets/doc/openintro/comics.html) | Good, bad or neutral alignment | 18,727 | 8 | 63.7% |
| [General Social Survey vocabulary](https://vincentarelbundock.github.io/Rdatasets/doc/carData/GSSvocab.html) | Vocabulary score | 27,519 | 5 | 59.5% |
| [OpenIntro youth survey](https://vincentarelbundock.github.io/Rdatasets/doc/openintro/yrbss.html) | Body weight | 12,579 | 12 | 0.5% |
| [AER Fertility2](https://vincentarelbundock.github.io/Rdatasets/doc/AER/Fertility2.html) | Weeks worked by a mother | 30,000 | 7 | 99.8% |

Eight tables come from the Rdatasets archive. Pen digits comes from OpenML. All nine use locally shuffled partitions with seed 701, stratified for classification, using folds 0 and 5 of ten. Rows with missing targets were removed. Comics retains only the three named classes and omits the character name and first appearance. Its identity field distinguishes categories such as public and secret identities. We excluded survey weights from the health task. We also excluded the precomputed age and education groups from the vocabulary task. The [source definitions](../../benchmarks/specialists/sources.json) and [input manifest](large.json) document files, checksums, exclusions, targets, feature order and split identities.

We screened task and dataset identifiers, origins, raw hashes and predictor fingerprints against the 60 development tasks and 44 earlier benchmark and portfolio inputs. The screen cannot rule out partial overlap or a re-encoded version from a related source. The repeated-input column measures a separate issue within each task. Across the ten defined folds it is the fraction of test rows with at least one identical predictor vector on the training side. Two respondents can have identical recorded characteristics and different outcomes. These random splits measure prediction for another row from the same population. They cannot establish accuracy for new groups, future periods or unseen predictor combinations.

## How to read the comparison

An ensemble combines several models. FLAML stacking fits a final model to learn how to combine their predictions. Caruana voting repeatedly adds the model that improves the combined prediction most on internal validation data. A model can be chosen more than once. Its share of the retained selections determines its weight. This allows two different configurations of the same model family to contribute. For example, trees with shallow and deep branches can make useful predictions on different records.

**A trial is one configuration.** A trial under three-fold validation trains three models, each time holding out a different third of the internal training data. The two comparisons therefore answer different business questions.

- **With 15 trials**, what happens if every method has exactly 15 opportunities to try settings, regardless of training time?
- **With matched time**, what can each method achieve at the measured training cost of the corresponding 15-trial stack? A cheaper method can spend the difference on additional trials. A more expensive method has to stop sooner.

In the following tables **wins / ties / losses** always refer to the first method named. For each dataset we average the scores of the same two held-out folds and three random seeds, then count that dataset once. A binary classification win requires an increase of more than 0.001 in ROC AUC, which measures how well the model ranks positive examples above negative ones. A multiclass win requires more than a 1% relative reduction in log loss, which penalizes confident incorrect probabilities. A regression win requires more than a 1% relative reduction in root mean squared error (RMSE), which gives larger errors more influence. Changes beyond these thresholds in the opposite direction are losses. Everything in between is a practical tie. A tie does not prove that the methods are equivalent.

## What we changed one step at a time

| Code | Method | What changes compared with the original vote |
| --- | --- | --- |
| A | Native FLAML stacking | FLAML builds its own stack with the default final estimator and passthrough behavior. Only its worker count is specified. |
| B | Original Caruana vote | The reference vote uses predictions from a 20% internal holdout. It keeps the best prefix of up to 15 selections from the best 50 available configurations. |
| C | Three-fold validation | Every training row receives a prediction from a model fitted without that row. These predictions guide both FLAML's search and voting. This change can alter the configurations that CFO tries next. |
| D | Static specialists | Find two regions of the input data where different models may help. Combine the two regional votes in proportion to region size, then average this mixture equally with the global vote. Every new row receives the same weights. |
| E | Regional routing | Use the region of each new row to select local weights. Estimate the contribution of the local vote on held-out internal predictions and reduce it for regions with less data. Both regions can revert to the global vote. |
| F | Probability calibration | Let the selector choose original predictions or adjusted probabilities. Temperature scaling changes confidence. Calibration is learned on separate internal folds. Only classification tasks have this arm. |
| G | Continuous weights | Adjust the exact weights of the models already selected, keeping them nonnegative and summing to one. Retain the adjustment only if the original validation metric improves. |
| H | Frozen combination | Select components by problem type using only the 60 development tasks and the rule set in the protocol, then keep the choice fixed on all nine new tasks. |

A, B and the holdout variants use the same search settings. We checked the actual learner and parameter sequence through trial 15. With each starting condition the stack and original vote agreed on all 1,080 development cases. C and H use three-fold feedback and can diverge after the specified starts. Consequently C measures the effect of replacing validation throughout the search. It cannot isolate the effect of giving the selector more validation predictions while leaving subsequent trials unchanged.

## Development on the original 60 datasets

The [source inventory](../independent/SOURCES.md) identifies every target, source and split. There are 20 binary, 20 multiclass and 20 regression tasks. The panel was used in earlier studies, so its role here is to develop the method. We used the original training and test indices for folds 0 and 5. We repeated each with seeds 42, 137 and 2026. A seed changes training randomness while the outer test rows stay fixed. These six cases are dependent. Two folds test about one fifth of the rows, which is less coverage than the previous ten-fold study.

Each method starts in three ways. Standard CFO uses the ordinary FLAML initialization for the chosen search space. CFO stands for Cost-Frugal Optimization, the search algorithm that proposes additional configurations. The other starts give CFO three or six predefined configurations of Random Forest, Extra Trees and LightGBM. With six starts each family appears twice with different settings. The starts count toward the budget for every method, including stacking.

### Did the portfolio help stacking too?

Yes. At 15 trials, stacking with three starts beat stacking with standard CFO on 29 datasets, tied on 21 and lost on 10. Six starts gave 33 wins, 16 ties and 11 losses. The extra initial training was substantial. Three starts increased total stacking time by 48.6% and six by 54.5% over standard CFO. Moving from three to six gave 18 wins, 28 ties and 14 losses. These are exploratory comparisons at the same trial count. The time experiment gives each portfolio its own stack allowance, so it cannot tell us which portfolio would win under a single shared deadline across portfolios.

### What changes the result against stacking?

| Candidate versus the stack with the same starts | Standard CFO | Three starts | Six starts |
| --- | ---: | ---: | ---: |
| Original vote, 15 trials | 24 / 6 / 30 | 29 / 8 / 23 | 26 / 12 / 22 |
| Frozen combination, 15 trials | 26 / 9 / 25 | 32 / 12 / 16 | 33 / 10 / 17 |
| Original vote, matched time | 35 / 6 / 19 | 29 / 10 / 21 | 31 / 8 / 21 |
| Frozen combination, matched time | 23 / 8 / 29 | 28 / 9 / 23 | 31 / 11 / 18 |

With standard CFO at 15 trials, stacking beats the original vote more often than it loses. At the stack's training cost the direction reverses. The original vote can try 32.6 configurations on average, while the combined method can try only 12.3 because three-fold validation costs more. With six starts the corresponding averages are 32.1 and 12.2. At 15 trials with six starts the original vote consumes 51.0% of the total stacking time and the combination consumes 119.6%.

The direct comparison between H and B is essential. With six starts and 15 trials, H wins on 23 tasks, ties on 26 and loses on 11. When time is matched H wins on 14, ties on 21 and loses on 25. Two candidates can both win frequently against stacking while differing substantially from one another.

### Which changes helped the original vote?

| One change versus B, with 15 trials | Standard CFO | Three starts | Six starts |
| --- | ---: | ---: | ---: |
| C · Three-fold validation | 24 / 25 / 11 | 19 / 26 / 15 | 22 / 24 / 14 |
| D · Static specialists | 1 / 59 / 0 | 1 / 59 / 0 | 1 / 59 / 0 |
| E · Regional routing | 2 / 58 / 0 | 1 / 57 / 2 | 1 / 58 / 1 |
| F · Calibration, 40 classification tasks | 14 / 17 / 9 | 12 / 17 / 11 | 12 / 18 / 10 |
| G · Continuous weights | 3 / 54 / 3 | 1 / 57 / 2 | 3 / 54 / 3 |

Three-fold validation yielded the most consistent improvement at a fixed trial count. Under the time constraint C lost to B on 37, 26 and 25 datasets, while winning on 8, 18 and 14. Calibration helped on multiclass tasks at 15 trials, with 9 / 10 / 1, 8 / 10 / 2 and 7 / 9 / 4. On binary tasks evaluated by ranking, the corresponding results were 5 / 7 / 8, 4 / 7 / 9 and 5 / 9 / 6. Changing confidence can affect probability error without substantially improving the ranking. Continuous weights usually made little practical difference.

The predeclared rule kept an improvement if wins exceeded losses under at least two starting conditions and in total for that task type. It picked the better net count of D and E if both passed. The [frozen decision](recipe.json) uses **three-fold validation for binary classification, three-fold validation plus calibration for multiclass classification, and three-fold validation plus static specialists for regression**. This rule deliberately uses fixed-trial results. It does not optimize the time comparison.

### Did the percentile idea work?

We used quartiles of numeric inputs available when making a prediction. A model cannot choose a region using the true sales value or the true class of a new row. The screen looked for lower squared error in regression, lower squared probability error in binary classification and lower log loss in multiclass classification. It required at least 60 internal validation rows per side and, for classification, at least five examples of every class on both sides. It tested the 25th, 50th and 75th percentiles and retained at most one split. With six starts and 15 trials, E found a split in 87 of 360 development cases. It assigned some local weight in 79. In all other cases it used the global vote.

The one regression task where D consistently helped was [Forbes 2000 company sales](https://vincentarelbundock.github.io/Rdatasets/doc/HSAUR/Forbes2000.html). Across the 18 cases for this task, 12 passed the screen. Seven used the 75th percentile of market value, four the 75th percentile of assets and one the 25th percentile of assets. With six starts and 15 trials the original vote had an RMSE of 11.788. Static specialists reduced it to 11.363, about 3.6% lower. Routing reduced it to 11.556. Three-fold validation alone reached 9.752, and adding static specialists to that validation method gave 9.945, about 2.0% worse.

This example explains a weakness of the combination rule. Three positive results across portfolios can come from the same dataset. Also, two changes that help separately can interfere with each other. The experiment covers one split at a time. More complex regions and methods that learn many interacting splits remain untested.

## How we protected the comparison

The [protocol](../../benchmarks/specialists/PROTOCOL.md) was committed as `b2e7972`. The external inputs and initial implementation were committed as `9f849a0`. We checked the accelerated selector against the previous study before training on the new tasks. The first implementation produced 51 different scores in 1,440 checks. Mathematically equivalent score calculations could break a tie differently and select different members. The order of adding their probabilities could also affect tied predictions. We corrected the arithmetic in `65fcada` and repeated the full selection and timing step on the same recorded training libraries. The correction reproduced all **1,440 reference scores exactly** and left the selected components unchanged. The counts in this report use the corrected run only. The final development observations and combination were committed as `2eb7036` before training on the external panel.

We used FLAML 3.1.0, single-threaded learners, four worker processes, round-robin scheduling, full training partitions and a range of 4 to 128 trees. We verified FLAML's actual dispatch against each requested portfolio start before early stopping could change effective tree counts. The stack was fitted through the native FLAML path with `ensemble={"n_jobs": 1}`. All procedures used the same outer training and test rows. Only inner validation outcomes were available to selection, calibration and region screening.

The fitted final model was logistic regression for classification and RidgeCV for regression. With passthrough enabled, this model receives the original input columns alongside the predictions. [FLAML 3.1.0 retries without those columns after a fitting error](https://github.com/microsoft/FLAML/blob/5f950e814dcd1773e0fe0d4383c32da13586cdcd/flaml/automl/automl.py#L3890-L3945). The fitted stack used this fallback on 29 of 60 development tasks and seven of nine new tasks. The measured stack cost includes the first attempt. In an exploratory breakdown with six starts and matched time, H versus A scored 14 / 4 / 13 on the 31 development tasks retaining the original columns and 17 / 7 / 5 on the other 29. The tasks also differ in their data and outcomes. This split cannot establish what would happen if passthrough were changed on the same task.

**Time matching is an offline reconstruction.** We recorded elapsed preprocessing and search through each trial. We charged the measured selection work and the full training time of every distinct member used by each vote. The stack's timer covers its entire fit. We excluded outer prediction, experiment logging, unused final fits and the work of exploring time allocations. Each time comparison uses the same measured stack as its 15-trial counterpart. Differences from published package timings are expected because this benchmark uses a vectorized selector, shares recorded work and can omit refits of unused individual models.

A time match requires the larger total divided by the smaller total to be at most 1.05 within each dataset and at most 1.02 over the entire eligible panel. The allowance can shift between the six cases on a dataset. It is not a real-time deadline for an individual run. For example, only 289 of 360 six-start development cases for H individually fell within 5% of A. Keeping only those pairs and requiring all three seeds to remain gave 29 wins, 9 ties and 15 losses across 53 datasets. The full planned comparison gave 31 wins, 11 ties and 18 losses across 60. The [tables](TABLES.md) show this check for each start and panel. They also report the measured cost, number of trials, ensemble size and estimated prediction time.

The [reproduction guide](../../benchmarks/specialists/README.md) explains the compressed observations, checks and environment. The [development CSV](dev-datasets.csv) and [external CSV](large-datasets.csv) contain scores for each task, method, seed and initialization. The [development summary](dev-summary.json) and [external summary](large-summary.json) contain the paired results and timing checks. This study changes research code only. It leaves FLAML and the distributed Caruana package unchanged.
