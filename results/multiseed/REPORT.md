# Caruana voting at matched training time

**Voting ranked first on 12 of 20 datasets and had the best average rank, 1.45.** It beat the independent FLAML single winner on 18 datasets and native stacking on 13. The strongest result was in regression, with lower mean RMSE than the single winner on all eight tasks. Stacking retained an advantage over voting on four of the six binary classification tasks.

The three procedures used between 1,152.01 and 1,153.09 seconds of cumulative training time each. The largest difference was **0.094% overall** and **1.59% on any one dataset**. The matched quantity is total training time per dataset. Individual fits can differ substantially.

![Total training time, trial counts, average rank and paired results](overview.svg)

[Scores, seed variation and timings by task](TABLES.md) · [Paired CSV](paired.csv) · [Protocol](../../benchmarks/TIME_PROTOCOL.md)

## Study design

The follow-up retained all 20 tasks and their official ten outer folds. FLAML 3.1.0 used search seeds 42, 137 and 2026 on every fold. Each of the 600 cases had three independent fits. All **1,800 fits completed**, evaluating **94,272 trials**. Scores were averaged across seeds within a fold and then across folds within a task. Each dataset contributed once to mean ranks. The comparison uses natural metric units and absolute tie tolerance 1e-10.

| Training procedure | Task wins against both alternatives | Mean rank ↓ | Total fit seconds | Mean trials per fit | Observed trial range |
|---|---:|---:|---:|---:|---:|
| FLAML single winner | 2 | 2.40 | 1,152.04 | 65.07 | 19–113 |
| Native FLAML stacking | 6 | 2.15 | 1,152.01 | 46.45 | 18–127 |
| Caruana weighted voting | 12 | **1.45** | 1,153.09 | 45.60 | 22–104 |

The independent single winner can spend most of its time searching. Within the voting run, the selected vote beat its **own** single winner on all 20 task means. That underlying single winner trailed the independent FLAML search on 16. The gain from combining models offset the smaller search budget on most tasks.

## Paired results

Counts are wins / ties / losses for the first method. The rightmost column compares individual fold and seed combinations. Those 600 comparisons share data.

| Comparison | Dataset means | Fold means across seeds | Individual pairs |
|---|---:|---:|---:|
| Vote vs FLAML | 18 / 0 / 2 | 132 / 2 / 66 | 370 / 11 / 219 |
| Stack vs FLAML | 10 / 0 / 10 | 80 / 1 / 119 | 255 / 7 / 338 |
| Vote vs Stack | 13 / 0 / 7 | 135 / 2 / 63 | 386 / 9 / 205 |

- **Binary classification.** Voting improved mean ROC AUC against FLAML on five of six tasks and against stacking on two. The mean AUC gain over FLAML was 0.00794. On kr-vs-kp, FLAML scored 0.999449 and voting scored 0.998759.
- **Multiclass classification.** Voting reduced mean log loss on five of six tasks against FLAML and four against stacking. On segment, the score fell from 0.239206 to 0.210781. On vehicle, FLAML led with 0.530359 against 0.540177 for voting.
- **Regression.** Voting reduced mean RMSE on all eight tasks against FLAML and seven against stacking. The median relative reduction against FLAML was 1.57%. On house_prices_nominal the reduction was 1,792.08, from 30,053.45 to 28,261.37. Stacking led on socmob.

The optional validation gate chose voting in 562 of 600 cases. Its task-level win counts matched those of raw voting. It uses the two outputs of the voting fit and is excluded from the three-method ranking.

## Robustness checks

**Search seeds.** Against FLAML, the vote won 15, 11 and 18 task means at seeds 42, 137 and 2026 respectively. It won at all three seeds on eight datasets. Against stacking, the corresponding counts were 15, 15 and 11, with 11 wins consistent across all three seeds. The pooled record of 18 wins against FLAML is sensitive to averaging. No individual seed reproduced every pooled win.

**Extreme log losses on car.** FLAML's average log loss was 0.812761 against 0.190633 for voting. Two LightGBM winners at seed 42 produced losses of 15.077369 and 6.249552 on folds 2 and 3. An independent [fixed-trial replay](../../benchmarks/replay_car.py) using ordinary FLAML reproduced the winning configurations and scores exactly. Respectively, 69 and 26 of 173 test rows received probabilities below 1e-12 for their true class. Run `python -m benchmarks.replay_car` to check. Both observations remain in the primary results. As a sensitivity check, excluding the same two cases from both methods changes the remaining means to 0.109140 for FLAML and 0.191159 for voting.

**Alternative aggregation.** Using the median of the 30 paired score differences per dataset, voting beat FLAML on 16 tasks and lost on four. Against stacking it won 13, tied one and lost six. This exploratory view reduces the influence of extreme values.

**Realized budgets.** Every dataset met the prespecified 5% three-way timing tolerance. The median difference between the slowest and fastest fit within a single matched case was 9.69% relative to the fastest. The 90th percentile was 26.39%. One stack on first-order-theorem-proving took 65.09 seconds against a nominal 10.8 seconds per fit. All 30 stacks on that dataset together used 323.22 seconds against 324 allocated. Restricting the comparison to the 313 cases with individual spreads at most 10% gives 187 / 5 / 121 for Vote vs FLAML and 190 / 6 / 117 for Vote vs Stack. This subset has a different task mix.

**Prediction cost.** Predicting an entire outer fold averaged 12.73 ms for FLAML, 17.65 ms for stacking and 26.89 ms for voting. Voting used 6.20 distinct members on average. Adding one test prediction pass to every fit gives cumulative times of 1,159.68, 1,162.60 and 1,169.23 seconds respectively, a three-way spread of 0.82%. This cost matters for repeated deployment calls.

## Implications for a FLAML contribution

The [earlier 15-trial experiment](../REPORT.md) favored stacking over voting on 13 tasks. Here voting led that comparison on 13. These studies support exposing voting as an opt-in alternative alongside stacking and retaining the single-model path. A proposal to change defaults would need fresh tasks and a wider range of budgets. The current evidence is strongest for regression on this panel. Test serving latency separately before choosing a larger vote.

## What the time comparison covers

All three procedures started from the same raw outer training partitions, used the same learner families (RF, Extra Trees and LightGBM), and ran one model thread. Four worker processes handled independent blocks. The clock covers the entire `fit` call, including FLAML preprocessing, validation, search, full retraining, voting selection, additional refits and stack construction where applicable. Test inference was timed separately. Loading sources, copying inputs, importing packages and writing records were outside the clock.

A separate training-only pilot with 30 trials and seed 701 set task-specific budgets before the main run. Each method received the same target for **all 30 fits of a dataset together**. A controller stopped between trials and used only previous timings and trial cost estimates to compensate for earlier excesses or shortfalls. One completed trial or a large stack can exceed an individual allowance. The controller charged that time in full. No observations were removed to improve timing or performance.

The search continued for 18 to 150 trials instead of the earlier 15. To limit the cost of individual fits after a timing smoke test, all three procedures used a common 4–128 range for `n_estimators`. This restricts the native FLAML search space. Caruana selection kept its 15 positions and up to 50 eligible candidates. A single shared 20% internal holdout serves both hyperparameter tuning and voting selection. The same outer test rows evaluate all strategies. See the [timing protocol](../../benchmarks/TIME_PROTOCOL.md) and [frozen pilot timings](../../benchmarks/time_budgets.json).

## Interpretation limits

- The three seeds change FLAML's hyperparameter proposals. The official outer folds remain fixed. The same test rows recur across seeds, and training sets overlap across folds. The independent unit used for the headline comparison is the dataset. Seed variation describes sensitivity under this timing policy and hardware.
- The 20 tasks are a selected subset from the [OpenML classification](https://www.openml.org/s/271) and [regression](https://www.openml.org/s/269) AutoML Benchmark suites. They were also used in the [original experiment](../REPORT.md). The follow-up measures behavior on that panel and provides no independent evidence on unseen datasets. The original report documents repeated input vectors and related observations in some official splits.
- Search effort, seed coverage, the tree count domain and the stopping rule all changed from the earlier experiment. A reversal between experiments cannot be attributed to trial count alone. Native stacking uses the defaults described in the [earlier investigation](../../comparison.md), including the choice of meta-learner and the passthrough fallback. No additional tuning was done for a particular ensemble method.
- Timing can affect which trials finish. Frozen results include task fingerprints, source digests and software versions. Replaying a saved run should reproduce its tables exactly. Remeasuring on another CPU can change both trial counts and scores.

[Reproduction commands](../../README.md#reproduce-the-matched-time-study) · [Paired CSV](paired.csv) · [Full records](runs.json) · [Summary](summary.json)
