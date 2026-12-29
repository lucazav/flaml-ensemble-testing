# External validation at 2× budget

[Study findings](../REPORT.md) · [All levels](../TABLES.md) · [Paired records](../paired.csv)

## Outer test scores

Each cell is the mean across ten official folds after averaging the three search seeds per fold. Positive deltas favor the vote against the indicated control. Bold indicates the best of the three independent fits. Auto is a secondary rule within the Vote fit.

| Dataset | Metric | FLAML | Stack | Vote | Auto | Δ vs FLAML | Δ vs Stack | Auto chose vote |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| [phoneme](https://www.openml.org/t/168350) | AUC ↑ | **0.940460** | 0.925417 | 0.923528 | 0.923581 | -0.016932 | -0.001890 | 23/30 |
| [PhishingWebsites](https://www.openml.org/t/359971) | AUC ↑ | **0.992032** | 0.989475 | 0.989142 | 0.989166 | -0.002889 | -0.000333 | 25/30 |
| [bank-marketing](https://www.openml.org/t/359982) | AUC ↑ | 0.925270 | 0.918541 | **0.927873** | 0.927873 | +0.002602 | +0.009331 | 30/30 |
| [eucalyptus](https://www.openml.org/t/359954) | Log loss ↓ | 0.826945 | **0.769164** | 0.803433 | 0.803433 | +0.023512 | -0.034268 | 28/30 |
| [GesturePhaseSegmentationProcessed](https://www.openml.org/t/359970) | Log loss ↓ | 1.101935 | 1.133531 | **1.079375** | 1.079291 | +0.022560 | +0.054156 | 24/30 |
| [jungle_chess_2pcs_raw_endgame_complete](https://www.openml.org/t/359981) | Log loss ↓ | **0.297687** | 0.397391 | 0.397501 | 0.397053 | -0.099814 | -0.000110 | 13/30 |
| [Moneyball](https://www.openml.org/t/167210) | RMSE ↓ | 26.228902 | 25.462624 | **24.656627** | 24.656627 | +1.572276 | +0.805997 | 30/30 |
| [elevators](https://www.openml.org/t/359936) | RMSE ↓ | 0.003021 | 0.003274 | **0.002978** | 0.002978 | +0.000043 | +0.000296 | 30/30 |
| [diamonds](https://www.openml.org/t/233211) | RMSE ↓ | 586.001945 | 698.896354 | **565.731169** | 565.731169 | +20.270776 | +133.165184 | 30/30 |

## Paired comparisons

Counts are wins / ties / losses for the first method. The tolerance is 1e-10. The 5% column keeps datasets where the largest measured total is within 5% of the smallest. The last column counts individual fold and seed combinations.

| Comparison | Tasks | Within 5% | Folds after averaging seeds | Individual pairs |
|---|---:|---:|---:|---:|
| Vote vs FLAML | 6/0/3 | 6/0/3 | 52/0/38 | 139/4/127 |
| Stack vs FLAML | 2/0/7 | 2/0/7 | 20/0/70 | 70/0/200 |
| Vote vs Stack | 5/0/4 | 5/0/4 | 61/0/29 | 184/0/86 |
| Auto vs FLAML | 6/0/3 | 6/0/3 | 52/0/38 | 138/7/125 |
| Auto vs Stack | 6/0/3 | 6/0/3 | 61/0/29 | 183/0/87 |

## Wins / ties / losses across task means

| Subset | Vote vs FLAML | Stack vs FLAML | Vote vs Stack | Auto vs FLAML | Auto vs Stack |
|---|---:|---:|---:|---:|---:|
| Seed 42 | 6/0/3 | 2/0/7 | 6/0/3 | 6/0/3 | 6/0/3 |
| Seed 137 | 3/0/6 | 1/0/8 | 6/0/3 | 3/0/6 | 6/0/3 |
| Seed 2026 | 6/0/3 | 2/0/7 | 8/0/1 | 6/0/3 | 8/0/1 |
| AUC ↑ | 1/0/2 | 0/0/3 | 1/0/2 | 1/0/2 | 1/0/2 |
| Log loss ↓ | 2/0/1 | 1/0/2 | 1/0/2 | 2/0/1 | 2/0/1 |
| RMSE ↓ | 3/0/0 | 1/0/2 | 3/0/0 | 3/0/0 | 3/0/0 |

## Compute and completed trials

Targets and actuals are total elapsed fit seconds for 30 fits of each method. Spread is the slowest divided by the fastest minus one. Trial counts are means per fit.

| Dataset | Target | FLAML | Stack | Vote | Spread | FLAML trials | Stack trials | Vote trials |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| phoneme | 24.00 | 24.03 | 23.98 | 23.99 | 0.20% | 40.5 | 24.4 | 23.1 |
| PhishingWebsites | 42.00 | 42.00 | 41.91 | 42.00 | 0.22% | 39.3 | 23.2 | 25.2 |
| bank-marketing | 120.00 | 120.00 | 119.90 | 120.19 | 0.25% | 43.9 | 17.4 | 28.7 |
| eucalyptus | 24.00 | 24.02 | 23.97 | 23.98 | 0.21% | 52.2 | 22.7 | 29.6 |
| GesturePhaseSegmentationProcessed | 90.00 | 90.10 | 90.73 | 90.26 | 0.70% | 35.5 | 18.7 | 28.8 |
| jungle_chess_2pcs_raw_endgame_complete | 78.00 | 78.04 | 78.10 | 78.04 | 0.08% | 42.4 | 25.0 | 30.8 |
| Moneyball | 24.00 | 23.98 | 24.04 | 24.03 | 0.21% | 57.0 | 30.0 | 47.6 |
| elevators | 66.00 | 66.32 | 66.05 | 66.56 | 0.77% | 37.0 | 23.0 | 34.5 |
| diamonds | 174.00 | 173.59 | 173.60 | 173.05 | 0.32% | 47.9 | 21.6 | 42.1 |
| **All** | 642.00 | 642.09 | 642.28 | 642.10 | 0.03% | 43.9 | 22.9 | 32.3 |

## Time by search seed

Each cell sums the training seconds of one method under that seed. Each time account covers all seeds for one dataset, so the columns can differ within a single row.

| Seed | FLAML | Stack | Vote |
|---|---:|---:|---:|
| 42 | 213.25 | 209.64 | 203.97 |
| 137 | 215.00 | 232.04 | 219.71 |
| 2026 | 213.83 | 200.60 | 218.43 |

## Variability across seeds

Each entry is the sample standard deviation of the three per-seed test means, in the task's metric. The same test folds recur across seeds. This quantity is descriptive.

| Dataset | FLAML | Stack | Vote | Auto |
|---|---:|---:|---:|---:|
| phoneme | 0.004682 | 0.009911 | 0.011135 | 0.010829 |
| PhishingWebsites | 0.002303 | 0.002345 | 0.003749 | 0.003733 |
| bank-marketing | 0.003772 | 0.001845 | 0.000553 | 0.000553 |
| eucalyptus | 0.022701 | 0.008956 | 0.028050 | 0.028050 |
| GesturePhaseSegmentationProcessed | 0.010825 | 0.005584 | 0.017717 | 0.017571 |
| jungle_chess_2pcs_raw_endgame_complete | 0.052306 | 0.005228 | 0.047977 | 0.047246 |
| Moneyball | 0.708758 | 0.282299 | 0.265195 | 0.265195 |
| elevators | 0.000049 | 0.000090 | 0.000068 | 0.000068 |
| diamonds | 20.991368 | 55.981804 | 10.559531 | 10.559531 |

## Effect of combining models within the same search

Shared winner is the single winner from the Vote fit. Its search had to leave time for selection and extra refits. Positive differences favor the first method. This exploratory comparison separates the change from combining models and the change in the underlying search.

| Dataset | Shared winner | Vote vs shared winner | Shared winner vs FLAML |
|---|---:|---:|---:|
| phoneme | 0.924291 | -0.000764 | -0.016169 |
| PhishingWebsites | 0.988587 | +0.000556 | -0.003445 |
| bank-marketing | 0.923175 | +0.004698 | -0.002096 |
| eucalyptus | 0.834073 | +0.030640 | -0.007128 |
| GesturePhaseSegmentationProcessed | 1.102758 | +0.023383 | -0.000823 |
| jungle_chess_2pcs_raw_endgame_complete | 0.398638 | +0.001137 | -0.100951 |
| Moneyball | 26.512492 | +1.855865 | -0.283590 |
| elevators | 0.003128 | +0.000151 | -0.000108 |
| diamonds | 600.349414 | +34.618245 | -14.347469 |
