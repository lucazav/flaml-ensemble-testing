# External validation at 1× budget

[Study findings](../REPORT.md) · [All levels](../TABLES.md) · [Paired records](../paired.csv)

## Outer test scores

Each cell is the mean across ten official folds after averaging the three search seeds per fold. Positive deltas favor the vote against the indicated control. Bold indicates the best of the three independent fits. Auto is a secondary rule within the Vote fit.

| Dataset | Metric | FLAML | Stack | Vote | Auto | Δ vs FLAML | Δ vs Stack | Auto chose vote |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| [phoneme](https://www.openml.org/t/168350) | AUC ↑ | **0.925807** | 0.892367 | 0.892099 | 0.893041 | -0.033708 | -0.000268 | 16/30 |
| [PhishingWebsites](https://www.openml.org/t/359971) | AUC ↑ | **0.985550** | 0.984641 | 0.980558 | 0.980521 | -0.004992 | -0.004083 | 28/30 |
| [bank-marketing](https://www.openml.org/t/359982) | AUC ↑ | **0.921054** | 0.908985 | 0.915848 | 0.915848 | -0.005205 | +0.006863 | 30/30 |
| [eucalyptus](https://www.openml.org/t/359954) | Log loss ↓ | **0.844865** | 0.853177 | 0.950455 | 0.950487 | -0.105589 | -0.097278 | 13/30 |
| [GesturePhaseSegmentationProcessed](https://www.openml.org/t/359970) | Log loss ↓ | **1.140897** | 1.187299 | 1.190365 | 1.188797 | -0.049468 | -0.003066 | 11/30 |
| [jungle_chess_2pcs_raw_endgame_complete](https://www.openml.org/t/359981) | Log loss ↓ | **0.428263** | 0.590602 | 0.549600 | 0.549587 | -0.121337 | +0.041002 | 10/30 |
| [Moneyball](https://www.openml.org/t/167210) | RMSE ↓ | 27.031261 | 28.897833 | **25.830588** | 25.830588 | +1.200672 | +3.067245 | 30/30 |
| [elevators](https://www.openml.org/t/359936) | RMSE ↓ | **0.003482** | 0.004069 | 0.003510 | 0.003510 | -0.000028 | +0.000559 | 23/30 |
| [diamonds](https://www.openml.org/t/233211) | RMSE ↓ | 667.065970 | 972.418784 | **657.118582** | 657.118582 | +9.947388 | +315.300202 | 30/30 |

## Paired comparisons

Counts are wins / ties / losses for the first method. The tolerance is 1e-10. The 5% column keeps datasets where the largest measured total is within 5% of the smallest. The last column counts individual fold and seed combinations.

| Comparison | Tasks | Within 5% | Folds after averaging seeds | Individual pairs |
|---|---:|---:|---:|---:|
| Vote vs FLAML | 2/0/7 | 0/0/2 | 23/0/67 | 77/10/183 |
| Stack vs FLAML | 0/0/9 | 0/0/2 | 6/0/84 | 32/0/238 |
| Vote vs Stack | 5/0/4 | 1/0/1 | 61/0/29 | 168/0/102 |
| Auto vs FLAML | 2/0/7 | 0/0/2 | 23/0/67 | 77/10/183 |
| Auto vs Stack | 6/0/3 | 2/0/0 | 61/0/29 | 169/0/101 |

## Wins / ties / losses across task means

| Subset | Vote vs FLAML | Stack vs FLAML | Vote vs Stack | Auto vs FLAML | Auto vs Stack |
|---|---:|---:|---:|---:|---:|
| Seed 42 | 2/0/7 | 1/0/8 | 4/0/5 | 2/0/7 | 4/0/5 |
| Seed 137 | 2/0/7 | 0/0/9 | 6/0/3 | 2/0/7 | 6/0/3 |
| Seed 2026 | 3/0/6 | 1/0/8 | 7/0/2 | 3/0/6 | 7/0/2 |
| AUC ↑ | 0/0/3 | 0/0/3 | 1/0/2 | 0/0/3 | 2/0/1 |
| Log loss ↓ | 0/0/3 | 0/0/3 | 1/0/2 | 0/0/3 | 1/0/2 |
| RMSE ↓ | 2/0/1 | 0/0/3 | 3/0/0 | 2/0/1 | 3/0/0 |

## Compute and completed trials

Targets and actuals are total elapsed fit seconds for 30 fits of each method. Spread is the slowest divided by the fastest minus one. Trial counts are means per fit.

| Dataset | Target | FLAML | Stack | Vote | Spread | FLAML trials | Stack trials | Vote trials |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| phoneme | 12.00 | 12.04 | 12.13 | 12.01 | 1.01% | 23.0 | 11.0 | 11.3 |
| PhishingWebsites | 21.00 | 21.01 | 24.12 | 21.07 | 14.82% | 21.8 | 9.0 | 11.7 |
| bank-marketing | 60.00 | 60.08 | 82.87 | 60.14 | 37.92% | 25.2 | 9.0 | 14.7 |
| eucalyptus | 12.00 | 12.01 | 16.68 | 11.99 | 39.15% | 26.2 | 9.0 | 13.5 |
| GesturePhaseSegmentationProcessed | 45.00 | 45.19 | 48.29 | 44.88 | 7.59% | 20.9 | 9.2 | 16.2 |
| jungle_chess_2pcs_raw_endgame_complete | 39.00 | 39.03 | 45.04 | 39.07 | 15.39% | 25.7 | 9.0 | 17.2 |
| Moneyball | 12.00 | 12.00 | 15.50 | 12.05 | 29.24% | 29.6 | 9.0 | 25.0 |
| elevators | 33.00 | 33.14 | 34.22 | 33.16 | 3.26% | 22.7 | 9.5 | 20.2 |
| diamonds | 87.00 | 87.28 | 107.21 | 87.23 | 22.90% | 28.9 | 9.0 | 25.6 |
| **All** | 321.00 | 321.77 | 386.06 | 321.60 | 20.04% | 24.9 | 9.3 | 17.3 |

## Time by search seed

Each cell sums the training seconds of one method under that seed. Each time account covers all seeds for one dataset, so the columns can differ within a single row.

| Seed | FLAML | Stack | Vote |
|---|---:|---:|---:|
| 42 | 104.14 | 117.82 | 105.19 |
| 137 | 111.61 | 143.74 | 106.54 |
| 2026 | 106.01 | 124.50 | 109.87 |

## Variability across seeds

Each entry is the sample standard deviation of the three per-seed test means, in the task's metric. The same test folds recur across seeds. This quantity is descriptive.

| Dataset | FLAML | Stack | Vote | Auto |
|---|---:|---:|---:|---:|
| phoneme | 0.012841 | 0.009580 | 0.016040 | 0.015209 |
| PhishingWebsites | 0.003196 | 0.000850 | 0.001685 | 0.001749 |
| bank-marketing | 0.003261 | 0.003683 | 0.003276 | 0.003276 |
| eucalyptus | 0.031606 | 0.021475 | 0.058777 | 0.058431 |
| GesturePhaseSegmentationProcessed | 0.032036 | 0.008788 | 0.029364 | 0.027788 |
| jungle_chess_2pcs_raw_endgame_complete | 0.021608 | 0.016429 | 0.092295 | 0.092315 |
| Moneyball | 0.485307 | 0.062797 | 0.556355 | 0.556355 |
| elevators | 0.000132 | 0.000170 | 0.000179 | 0.000179 |
| diamonds | 58.369291 | 72.130511 | 50.271916 | 50.271916 |

## Effect of combining models within the same search

Shared winner is the single winner from the Vote fit. Its search had to leave time for selection and extra refits. Positive differences favor the first method. This exploratory comparison separates the change from combining models and the change in the underlying search.

| Dataset | Shared winner | Vote vs shared winner | Shared winner vs FLAML |
|---|---:|---:|---:|
| phoneme | 0.892192 | -0.000093 | -0.033615 |
| PhishingWebsites | 0.977089 | +0.003469 | -0.008461 |
| bank-marketing | 0.907476 | +0.008372 | -0.013578 |
| eucalyptus | 0.959111 | +0.008656 | -0.114246 |
| GesturePhaseSegmentationProcessed | 1.188637 | -0.001729 | -0.047740 |
| jungle_chess_2pcs_raw_endgame_complete | 0.552593 | +0.002993 | -0.124330 |
| Moneyball | 26.852463 | +1.021875 | +0.178798 |
| elevators | 0.003519 | +0.000009 | -0.000037 |
| diamonds | 681.048613 | +23.930031 | -13.982643 |
