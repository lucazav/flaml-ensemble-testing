# Exploratory 1.5× budget

[Study findings](../REPORT.md) · [Supplement design](../../../benchmarks/VALIDATION_SUPPLEMENT.md) · [Paired records](paired.csv)

## Outer test scores

Each cell is the mean across ten official folds after averaging the three search seeds per fold. Positive deltas favor the vote against the indicated control. Bold indicates the best of the three independent fits. Auto is a secondary rule within the Vote fit.

| Dataset | Metric | FLAML | Stack | Vote | Auto | Δ vs FLAML | Δ vs Stack | Auto chose vote |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| [phoneme](https://www.openml.org/t/168350) | AUC ↑ | **0.935287** | 0.916228 | 0.910677 | 0.910711 | -0.024610 | -0.005551 | 25/30 |
| [PhishingWebsites](https://www.openml.org/t/359971) | AUC ↑ | **0.990007** | 0.987174 | 0.985617 | 0.985632 | -0.004390 | -0.001557 | 22/30 |
| [bank-marketing](https://www.openml.org/t/359982) | AUC ↑ | 0.923675 | 0.910908 | **0.923757** | 0.923757 | +0.000082 | +0.012848 | 30/30 |
| [eucalyptus](https://www.openml.org/t/359954) | Log loss ↓ | 0.842101 | **0.809872** | 0.839470 | 0.839479 | +0.002631 | -0.029597 | 26/30 |
| [GesturePhaseSegmentationProcessed](https://www.openml.org/t/359970) | Log loss ↓ | **1.106198** | 1.175746 | 1.113698 | 1.113740 | -0.007500 | +0.062049 | 28/30 |
| [jungle_chess_2pcs_raw_endgame_complete](https://www.openml.org/t/359981) | Log loss ↓ | **0.360049** | 0.518442 | 0.431717 | 0.431704 | -0.071668 | +0.086725 | 13/30 |
| [Moneyball](https://www.openml.org/t/167210) | RMSE ↓ | 26.658360 | 26.023223 | **25.175828** | 25.175828 | +1.482532 | +0.847395 | 30/30 |
| [elevators](https://www.openml.org/t/359936) | RMSE ↓ | 0.003323 | 0.003570 | **0.003296** | 0.003296 | +0.000027 | +0.000274 | 29/30 |
| [diamonds](https://www.openml.org/t/233211) | RMSE ↓ | 611.072629 | 891.942313 | **601.404034** | 601.404034 | +9.668596 | +290.538280 | 30/30 |

## Paired comparisons

Counts are wins / ties / losses for the first method. The tolerance is 1e-10. The 5% column keeps datasets where the largest measured total is within 5% of the smallest. The last column counts individual fold and seed combinations.

| Comparison | Tasks | Within 5% | Folds after averaging seeds | Individual pairs |
|---|---:|---:|---:|---:|
| Vote vs FLAML | 5/0/4 | 5/0/4 | 36/0/54 | 115/3/152 |
| Stack vs FLAML | 2/0/7 | 2/0/7 | 14/0/76 | 47/0/223 |
| Vote vs Stack | 6/0/3 | 6/0/3 | 63/0/27 | 188/0/82 |
| Auto vs FLAML | 5/0/4 | 5/0/4 | 36/0/54 | 111/9/150 |
| Auto vs Stack | 6/0/3 | 6/0/3 | 64/0/26 | 189/0/81 |

## Wins / ties / losses across task means

| Subset | Vote vs FLAML | Stack vs FLAML | Vote vs Stack | Auto vs FLAML | Auto vs Stack |
|---|---:|---:|---:|---:|---:|
| Seed 42 | 4/0/5 | 2/0/7 | 6/0/3 | 4/0/5 | 6/0/3 |
| Seed 137 | 3/0/6 | 1/0/8 | 8/0/1 | 3/0/6 | 8/0/1 |
| Seed 2026 | 4/0/5 | 2/0/7 | 6/0/3 | 4/0/5 | 6/0/3 |
| AUC ↑ | 1/0/2 | 0/0/3 | 1/0/2 | 1/0/2 | 1/0/2 |
| Log loss ↓ | 1/0/2 | 1/0/2 | 2/0/1 | 1/0/2 | 2/0/1 |
| RMSE ↓ | 3/0/0 | 1/0/2 | 3/0/0 | 3/0/0 | 3/0/0 |

## Compute and completed trials

Targets and actuals are total elapsed fit seconds for 30 fits of each method. Spread is the slowest divided by the fastest minus one. Trial counts are means per fit.

| Dataset | Target | FLAML | Stack | Vote | Spread | FLAML trials | Stack trials | Vote trials |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| phoneme | 18.00 | 18.05 | 17.97 | 17.98 | 0.43% | 34.0 | 19.6 | 17.9 |
| PhishingWebsites | 31.50 | 31.50 | 31.46 | 31.58 | 0.38% | 32.6 | 16.6 | 20.1 |
| bank-marketing | 90.00 | 90.09 | 90.06 | 90.04 | 0.05% | 34.5 | 10.3 | 21.4 |
| eucalyptus | 18.00 | 18.00 | 18.09 | 18.01 | 0.49% | 43.9 | 16.0 | 22.7 |
| GesturePhaseSegmentationProcessed | 67.50 | 67.62 | 67.55 | 67.94 | 0.58% | 28.9 | 13.6 | 23.7 |
| jungle_chess_2pcs_raw_endgame_complete | 58.50 | 58.51 | 58.50 | 58.57 | 0.12% | 34.4 | 15.0 | 23.9 |
| Moneyball | 18.00 | 18.00 | 18.00 | 17.97 | 0.18% | 48.7 | 20.5 | 38.0 |
| elevators | 49.50 | 49.69 | 49.50 | 49.57 | 0.39% | 31.2 | 15.1 | 27.0 |
| diamonds | 130.50 | 130.61 | 132.00 | 130.92 | 1.06% | 38.9 | 11.5 | 34.7 |
| **All** | 481.50 | 482.07 | 483.13 | 482.58 | 0.22% | 36.4 | 15.3 | 25.5 |

## Time by search seed

Each cell sums the training seconds of one method under that seed. Each time account covers all seeds for one dataset, so the columns can differ within a single row.

| Seed | FLAML | Stack | Vote |
|---|---:|---:|---:|
| 42 | 156.01 | 163.94 | 158.00 |
| 137 | 166.44 | 170.44 | 160.45 |
| 2026 | 159.63 | 148.75 | 164.13 |

## Variability across seeds

Each entry is the sample standard deviation of the three per-seed test means, in the task's metric. The same test folds recur across seeds. This quantity is descriptive.

| Dataset | FLAML | Stack | Vote | Auto |
|---|---:|---:|---:|---:|
| phoneme | 0.008996 | 0.011230 | 0.018017 | 0.017809 |
| PhishingWebsites | 0.003743 | 0.001122 | 0.002262 | 0.002253 |
| bank-marketing | 0.002050 | 0.001691 | 0.003570 | 0.003570 |
| eucalyptus | 0.055385 | 0.033620 | 0.021536 | 0.021520 |
| GesturePhaseSegmentationProcessed | 0.007829 | 0.010096 | 0.012088 | 0.012027 |
| jungle_chess_2pcs_raw_endgame_complete | 0.052905 | 0.039084 | 0.025424 | 0.025407 |
| Moneyball | 0.803647 | 0.038999 | 0.138852 | 0.138852 |
| elevators | 0.000213 | 0.000219 | 0.000236 | 0.000236 |
| diamonds | 27.838283 | 24.583929 | 34.161565 | 34.161565 |

## Effect of combining models within the same search

Shared winner is the single winner from the Vote fit. Its search had to leave time for selection and extra refits. Positive differences favor the first method. This exploratory comparison separates the change from combining models and the change in the underlying search.

| Dataset | Shared winner | Vote vs shared winner | Shared winner vs FLAML |
|---|---:|---:|---:|
| phoneme | 0.910380 | +0.000297 | -0.024907 |
| PhishingWebsites | 0.983859 | +0.001758 | -0.006148 |
| bank-marketing | 0.918543 | +0.005214 | -0.005132 |
| eucalyptus | 0.858927 | +0.019457 | -0.016826 |
| GesturePhaseSegmentationProcessed | 1.124836 | +0.011139 | -0.018638 |
| jungle_chess_2pcs_raw_endgame_complete | 0.434309 | +0.002592 | -0.074260 |
| Moneyball | 26.797836 | +1.622008 | -0.139476 |
| elevators | 0.003366 | +0.000070 | -0.000043 |
| diamonds | 634.695772 | +33.291738 | -23.623143 |
