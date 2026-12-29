# External validation at 4× budget

[Study findings](../REPORT.md) · [All levels](../TABLES.md) · [Paired records](../paired.csv)

## Outer test scores

Each cell is the mean across ten official folds after averaging the three search seeds per fold. Positive deltas favor the vote against the indicated control. Bold indicates the best of the three independent fits. Auto is a secondary rule within the Vote fit.

| Dataset | Metric | FLAML | Stack | Vote | Auto | Δ vs FLAML | Δ vs Stack | Auto chose vote |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| [phoneme](https://www.openml.org/t/168350) | AUC ↑ | **0.956549** | 0.952669 | 0.949538 | 0.949538 | -0.007011 | -0.003131 | 30/30 |
| [PhishingWebsites](https://www.openml.org/t/359971) | AUC ↑ | **0.996270** | 0.995069 | 0.995081 | 0.995151 | -0.001189 | +0.000012 | 25/30 |
| [bank-marketing](https://www.openml.org/t/359982) | AUC ↑ | 0.932185 | 0.927686 | **0.933154** | 0.933154 | +0.000969 | +0.005468 | 30/30 |
| [eucalyptus](https://www.openml.org/t/359954) | Log loss ↓ | 0.903881 | **0.727752** | 0.744163 | 0.744163 | +0.159719 | -0.016410 | 30/30 |
| [GesturePhaseSegmentationProcessed](https://www.openml.org/t/359970) | Log loss ↓ | 1.002393 | 1.030804 | **0.968531** | 0.968531 | +0.033862 | +0.062274 | 30/30 |
| [jungle_chess_2pcs_raw_endgame_complete](https://www.openml.org/t/359981) | Log loss ↓ | **0.253097** | 0.310201 | 0.271411 | 0.271411 | -0.018313 | +0.038790 | 29/30 |
| [Moneyball](https://www.openml.org/t/167210) | RMSE ↓ | 24.602748 | 24.113184 | **23.594750** | 23.594750 | +1.007999 | +0.518435 | 30/30 |
| [elevators](https://www.openml.org/t/359936) | RMSE ↓ | 0.002776 | 0.002771 | **0.002603** | 0.002603 | +0.000173 | +0.000168 | 30/30 |
| [diamonds](https://www.openml.org/t/233211) | RMSE ↓ | 564.702441 | 584.645560 | **538.819542** | 538.819542 | +25.882898 | +45.826018 | 30/30 |

## Paired comparisons

Counts are wins / ties / losses for the first method. The tolerance is 1e-10. The 5% column keeps datasets where the largest measured total is within 5% of the smallest. The last column counts individual fold and seed combinations.

| Comparison | Tasks | Within 5% | Folds after averaging seeds | Individual pairs |
|---|---:|---:|---:|---:|
| Vote vs FLAML | 6/0/3 | 6/0/3 | 57/0/33 | 169/0/101 |
| Stack vs FLAML | 3/0/6 | 3/0/6 | 27/0/63 | 116/0/154 |
| Vote vs Stack | 7/0/2 | 7/0/2 | 72/0/18 | 207/0/63 |
| Auto vs FLAML | 6/0/3 | 6/0/3 | 58/0/32 | 170/0/100 |
| Auto vs Stack | 7/0/2 | 7/0/2 | 73/0/17 | 207/0/63 |

## Wins / ties / losses across task means

| Subset | Vote vs FLAML | Stack vs FLAML | Vote vs Stack | Auto vs FLAML | Auto vs Stack |
|---|---:|---:|---:|---:|---:|
| Seed 42 | 6/0/3 | 4/0/5 | 6/0/3 | 6/0/3 | 6/0/3 |
| Seed 137 | 5/0/4 | 2/0/7 | 7/0/2 | 5/0/4 | 7/0/2 |
| Seed 2026 | 6/0/3 | 4/0/5 | 7/0/2 | 6/0/3 | 7/0/2 |
| AUC ↑ | 1/0/2 | 0/0/3 | 2/0/1 | 1/0/2 | 2/0/1 |
| Log loss ↓ | 2/0/1 | 1/0/2 | 2/0/1 | 2/0/1 | 2/0/1 |
| RMSE ↓ | 3/0/0 | 2/0/1 | 3/0/0 | 3/0/0 | 3/0/0 |

## Compute and completed trials

Targets and actuals are total elapsed fit seconds for 30 fits of each method. Spread is the slowest divided by the fastest minus one. Trial counts are means per fit.

| Dataset | Target | FLAML | Stack | Vote | Spread | FLAML trials | Stack trials | Vote trials |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| phoneme | 48.00 | 48.06 | 48.16 | 48.14 | 0.19% | 65.5 | 52.6 | 42.3 |
| PhishingWebsites | 84.00 | 83.96 | 83.86 | 84.21 | 0.42% | 68.3 | 49.9 | 47.1 |
| bank-marketing | 240.00 | 240.05 | 238.68 | 241.30 | 1.10% | 68.0 | 39.3 | 51.7 |
| eucalyptus | 48.00 | 48.00 | 48.11 | 47.98 | 0.28% | 91.9 | 64.7 | 66.1 |
| GesturePhaseSegmentationProcessed | 180.00 | 180.52 | 180.05 | 180.43 | 0.26% | 57.4 | 42.0 | 47.8 |
| jungle_chess_2pcs_raw_endgame_complete | 156.00 | 155.88 | 155.96 | 155.72 | 0.15% | 62.5 | 46.1 | 50.8 |
| Moneyball | 48.00 | 48.00 | 47.97 | 47.96 | 0.08% | 95.2 | 65.7 | 85.2 |
| elevators | 132.00 | 132.15 | 131.62 | 132.42 | 0.61% | 54.7 | 39.8 | 49.6 |
| diamonds | 348.00 | 348.74 | 347.49 | 348.26 | 0.36% | 65.5 | 41.2 | 58.4 |
| **All** | 1284.00 | 1285.35 | 1281.90 | 1286.41 | 0.35% | 69.9 | 49.0 | 55.5 |

## Time by search seed

Each cell sums the training seconds of one method under that seed. Each time account covers all seeds for one dataset, so the columns can differ within a single row.

| Seed | FLAML | Stack | Vote |
|---|---:|---:|---:|
| 42 | 429.37 | 432.02 | 419.96 |
| 137 | 427.31 | 439.02 | 435.65 |
| 2026 | 428.67 | 410.86 | 430.81 |

## Variability across seeds

Each entry is the sample standard deviation of the three per-seed test means, in the task's metric. The same test folds recur across seeds. This quantity is descriptive.

| Dataset | FLAML | Stack | Vote | Auto |
|---|---:|---:|---:|---:|
| phoneme | 0.001307 | 0.004408 | 0.005080 | 0.005080 |
| PhishingWebsites | 0.000417 | 0.001273 | 0.001741 | 0.001659 |
| bank-marketing | 0.002886 | 0.000468 | 0.001423 | 0.001423 |
| eucalyptus | 0.118386 | 0.001489 | 0.012564 | 0.012564 |
| GesturePhaseSegmentationProcessed | 0.078976 | 0.041674 | 0.012814 | 0.012814 |
| jungle_chess_2pcs_raw_endgame_complete | 0.004878 | 0.014447 | 0.030616 | 0.030616 |
| Moneyball | 0.227437 | 0.623812 | 0.575360 | 0.575360 |
| elevators | 0.000105 | 0.000044 | 0.000095 | 0.000095 |
| diamonds | 5.671491 | 19.008331 | 4.532235 | 4.532235 |

## Effect of combining models within the same search

Shared winner is the single winner from the Vote fit. Its search had to leave time for selection and extra refits. Positive differences favor the first method. This exploratory comparison separates the change from combining models and the change in the underlying search.

| Dataset | Shared winner | Vote vs shared winner | Shared winner vs FLAML |
|---|---:|---:|---:|
| phoneme | 0.943900 | +0.005638 | -0.012649 |
| PhishingWebsites | 0.994275 | +0.000806 | -0.001996 |
| bank-marketing | 0.927009 | +0.006145 | -0.005176 |
| eucalyptus | 0.883346 | +0.139183 | +0.020536 |
| GesturePhaseSegmentationProcessed | 1.070212 | +0.101681 | -0.067819 |
| jungle_chess_2pcs_raw_endgame_complete | 0.278399 | +0.006989 | -0.025302 |
| Moneyball | 24.675324 | +1.080574 | -0.072575 |
| elevators | 0.002844 | +0.000241 | -0.000068 |
| diamonds | 566.475357 | +27.655815 | -1.772916 |
