# External validation across training budgets

[Findings](REPORT.md) · [Explore by seed](explore.html) · [Paired records](paired.csv) · [Protocol](../../benchmarks/VALIDATION_PROTOCOL.md)

## Paired results

Each cell counts task wins / ties / losses for the first method. Each task contributes one mean over ten official outer folds and three HPO seeds. The primary level is 2×. Click a level to inspect exact task scores, timing and seed variability.

| Budget | Vote vs FLAML | Vote vs Stack | Stack vs FLAML | Vote vs FLAML on ≥40k rows | Vote vs Stack on ≥40k rows |
|---|---:|---:|---:|---:|---:|
| [1×](1x/TABLES.md) | 2/0/7 | 5/0/4 | 0/0/9 | 1/0/2 | 3/0/0 |
| [2×](2x/TABLES.md) | 6/0/3 | 5/0/4 | 2/0/7 | 2/0/1 | 2/0/1 |
| [4×](4x/TABLES.md) | 6/0/3 | 7/0/2 | 3/0/6 | 2/0/1 | 3/0/0 |

## Sensitivity to realized training time

The prespecified filter requires all three totals on a dataset to agree within 5%. An additional exploratory filter applies the same threshold to just the two methods being compared. The denominator for each cell is the sum of its wins, ties and losses.

| Budget | Filter | Vote vs FLAML | Vote vs Stack | Stack vs FLAML |
|---|---|---:|---:|---:|
| 1× | All three | 0/0/2 | 1/0/1 | 0/0/2 |
| 1× | Pair only | 2/0/7 | 1/0/1 | 0/0/2 |
| 2× | All three | 6/0/3 | 5/0/4 | 2/0/7 |
| 2× | Pair only | 6/0/3 | 5/0/4 | 2/0/7 |
| 4× | All three | 6/0/3 | 7/0/2 | 3/0/6 |
| 4× | Pair only | 6/0/3 | 7/0/2 | 3/0/6 |

## Sensitivity to repeated predictors

PhishingWebsites is the only task with exact training feature matches for over half of its test rows. The following comparison keeps the other eight tasks. [Input checks](data_checks.csv) cover the full panel.

| Budget | Vote vs FLAML | Vote vs Stack | Stack vs FLAML |
|---|---:|---:|---:|
| 1× | 2/0/6 | 5/0/3 | 0/0/8 |
| 2× | 6/0/2 | 5/0/3 | 2/0/6 |
| 4× | 6/0/2 | 6/0/2 | 3/0/5 |

## Rank and compute

Lower mean rank is better. Ties split the corresponding ranks. Times are the sum of 270 full fits per method and level. The target is shared by the three methods at each level. The last column counts tasks where the three totals differ by at most 5%.

| Level | Method | Mean rank | First outright | Fit seconds | Target | Mean trials | Median trials | Matched tasks |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 1× | FLAML | 1.222 | 7 | 321.77 | 321.0 | 24.87 | 24.0 | 2/9 |
| 1× | Stack | 2.556 | 0 | 386.06 | 321.0 | 9.30 | 9.0 | 2/9 |
| 1× | Vote | 2.222 | 2 | 321.60 | 321.0 | 17.27 | 16.0 | 2/9 |
| 2× | FLAML | 1.889 | 3 | 642.09 | 642.0 | 43.94 | 43.0 | 9/9 |
| 2× | Stack | 2.333 | 1 | 642.28 | 642.0 | 22.90 | 23.0 | 9/9 |
| 2× | Vote | 1.778 | 5 | 642.10 | 642.0 | 32.28 | 31.0 | 9/9 |
| 4× | FLAML | 2.000 | 3 | 1285.35 | 1284.0 | 69.87 | 66.0 | 9/9 |
| 4× | Stack | 2.444 | 1 | 1281.90 | 1284.0 | 49.04 | 48.0 | 9/9 |
| 4× | Vote | 1.556 | 5 | 1286.41 | 1284.0 | 55.46 | 52.0 | 9/9 |

## Prediction cost

Each time is the mean in milliseconds for one prediction on a complete outer test fold. The number of rows varies by dataset. The member count includes each distinct configuration once. Prediction time is separate from the training budget.

| Budget | FLAML (ms) | Stack (ms) | Vote (ms) | Mean vote members |
|---|---:|---:|---:|---:|
| 1× | 11.98 | 16.85 | 20.34 | 3.74 |
| 2× | 13.03 | 17.75 | 24.33 | 4.92 |
| 4× | 16.93 | 21.08 | 36.01 | 6.52 |

## Value of additional time

Counts show improved / tied / worsened task means for each method as its budget increases.

| Increase | FLAML | Stack | Vote |
|---|---:|---:|---:|
| 1x → 2x | 9/0/0 | 9/0/0 | 9/0/0 |
| 1x → 4x | 8/0/1 | 9/0/0 | 9/0/0 |
| 2x → 4x | 8/0/1 | 9/0/0 | 9/0/0 |

## Scores at every level

The nominal seconds per fit apply to all three methods. Each dataset and method has a shared account of 30 fits at each level. Bold denotes the best score within 1e-10. Positive deltas favor the vote. The metrics have different units.

| Dataset | Rows | Metric | Level | Seconds | FLAML | Stack | Vote | Δ vs FLAML | Δ vs Stack |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| [phoneme](https://www.openml.org/t/168350) | 5,404 | AUC ↑ | 1× | 0.4 | **0.925807** | 0.892367 | 0.892099 | -0.033708 | -0.000268 |
| [phoneme](https://www.openml.org/t/168350) | 5,404 | AUC ↑ | 2× | 0.8 | **0.940460** | 0.925417 | 0.923528 | -0.016932 | -0.001890 |
| [phoneme](https://www.openml.org/t/168350) | 5,404 | AUC ↑ | 4× | 1.6 | **0.956549** | 0.952669 | 0.949538 | -0.007011 | -0.003131 |
| [PhishingWebsites](https://www.openml.org/t/359971) | 11,055 | AUC ↑ | 1× | 0.7 | **0.985550** | 0.984641 | 0.980558 | -0.004992 | -0.004083 |
| [PhishingWebsites](https://www.openml.org/t/359971) | 11,055 | AUC ↑ | 2× | 1.4 | **0.992032** | 0.989475 | 0.989142 | -0.002889 | -0.000333 |
| [PhishingWebsites](https://www.openml.org/t/359971) | 11,055 | AUC ↑ | 4× | 2.8 | **0.996270** | 0.995069 | 0.995081 | -0.001189 | +0.000012 |
| [bank-marketing](https://www.openml.org/t/359982) | 45,211 | AUC ↑ | 1× | 2.0 | **0.921054** | 0.908985 | 0.915848 | -0.005205 | +0.006863 |
| [bank-marketing](https://www.openml.org/t/359982) | 45,211 | AUC ↑ | 2× | 4.0 | 0.925270 | 0.918541 | **0.927873** | +0.002602 | +0.009331 |
| [bank-marketing](https://www.openml.org/t/359982) | 45,211 | AUC ↑ | 4× | 8.0 | 0.932185 | 0.927686 | **0.933154** | +0.000969 | +0.005468 |
| [eucalyptus](https://www.openml.org/t/359954) | 736 | Log loss ↓ | 1× | 0.4 | **0.844865** | 0.853177 | 0.950455 | -0.105589 | -0.097278 |
| [eucalyptus](https://www.openml.org/t/359954) | 736 | Log loss ↓ | 2× | 0.8 | 0.826945 | **0.769164** | 0.803433 | +0.023512 | -0.034268 |
| [eucalyptus](https://www.openml.org/t/359954) | 736 | Log loss ↓ | 4× | 1.6 | 0.903881 | **0.727752** | 0.744163 | +0.159719 | -0.016410 |
| [GesturePhaseSegmentationProcessed](https://www.openml.org/t/359970) | 9,873 | Log loss ↓ | 1× | 1.5 | **1.140897** | 1.187299 | 1.190365 | -0.049468 | -0.003066 |
| [GesturePhaseSegmentationProcessed](https://www.openml.org/t/359970) | 9,873 | Log loss ↓ | 2× | 3.0 | 1.101935 | 1.133531 | **1.079375** | +0.022560 | +0.054156 |
| [GesturePhaseSegmentationProcessed](https://www.openml.org/t/359970) | 9,873 | Log loss ↓ | 4× | 6.0 | 1.002393 | 1.030804 | **0.968531** | +0.033862 | +0.062274 |
| [jungle_chess_2pcs_raw_endgame_complete](https://www.openml.org/t/359981) | 44,819 | Log loss ↓ | 1× | 1.3 | **0.428263** | 0.590602 | 0.549600 | -0.121337 | +0.041002 |
| [jungle_chess_2pcs_raw_endgame_complete](https://www.openml.org/t/359981) | 44,819 | Log loss ↓ | 2× | 2.6 | **0.297687** | 0.397391 | 0.397501 | -0.099814 | -0.000110 |
| [jungle_chess_2pcs_raw_endgame_complete](https://www.openml.org/t/359981) | 44,819 | Log loss ↓ | 4× | 5.2 | **0.253097** | 0.310201 | 0.271411 | -0.018313 | +0.038790 |
| [Moneyball](https://www.openml.org/t/167210) | 1,232 | RMSE ↓ | 1× | 0.4 | 27.031261 | 28.897833 | **25.830588** | +1.200672 | +3.067245 |
| [Moneyball](https://www.openml.org/t/167210) | 1,232 | RMSE ↓ | 2× | 0.8 | 26.228902 | 25.462624 | **24.656627** | +1.572276 | +0.805997 |
| [Moneyball](https://www.openml.org/t/167210) | 1,232 | RMSE ↓ | 4× | 1.6 | 24.602748 | 24.113184 | **23.594750** | +1.007999 | +0.518435 |
| [elevators](https://www.openml.org/t/359936) | 16,599 | RMSE ↓ | 1× | 1.1 | **0.003482** | 0.004069 | 0.003510 | -0.000028 | +0.000559 |
| [elevators](https://www.openml.org/t/359936) | 16,599 | RMSE ↓ | 2× | 2.2 | 0.003021 | 0.003274 | **0.002978** | +0.000043 | +0.000296 |
| [elevators](https://www.openml.org/t/359936) | 16,599 | RMSE ↓ | 4× | 4.4 | 0.002776 | 0.002771 | **0.002603** | +0.000173 | +0.000168 |
| [diamonds](https://www.openml.org/t/233211) | 53,940 | RMSE ↓ | 1× | 2.9 | 667.065970 | 972.418784 | **657.118582** | +9.947388 | +315.300202 |
| [diamonds](https://www.openml.org/t/233211) | 53,940 | RMSE ↓ | 2× | 5.8 | 586.001945 | 698.896354 | **565.731169** | +20.270776 | +133.165184 |
| [diamonds](https://www.openml.org/t/233211) | 53,940 | RMSE ↓ | 4× | 11.6 | 564.702441 | 584.645560 | **538.819542** | +25.882898 | +45.826018 |

## Sensitivity to the search seed

Each row compares the nine means obtained using only that seed. The time accounts span all seeds on each dataset. A single seed can therefore use a different share of the total.

| Level | Seed | Vote vs FLAML | Vote vs Stack | Stack vs FLAML |
|---|---:|---:|---:|---:|
| 1× | 42 | 2/0/7 | 4/0/5 | 1/0/8 |
| 1× | 137 | 2/0/7 | 6/0/3 | 0/0/9 |
| 1× | 2026 | 3/0/6 | 7/0/2 | 1/0/8 |
| 2× | 42 | 6/0/3 | 6/0/3 | 2/0/7 |
| 2× | 137 | 3/0/6 | 6/0/3 | 1/0/8 |
| 2× | 2026 | 6/0/3 | 8/0/1 | 2/0/7 |
| 4× | 42 | 6/0/3 | 6/0/3 | 4/0/5 |
| 4× | 137 | 5/0/4 | 7/0/2 | 2/0/7 |
| 4× | 2026 | 6/0/3 | 7/0/2 | 4/0/5 |

## Median paired differences

For each dataset take the median of 30 differences between scores from the same fold and seed. These counts use the sign of that median in the direction of improvement. The main analysis above uses task means.

| Budget | Vote vs FLAML | Vote vs Stack | Stack vs FLAML |
|---|---:|---:|---:|
| 1× | 2/0/7 | 5/0/4 | 0/0/9 |
| 2× | 5/0/4 | 6/0/3 | 2/0/7 |
| 4× | 6/0/3 | 7/0/2 | 2/0/7 |
