# Nine FLAML procedures on the independent panel

See the [design](../../benchmarks/INDEPENDENT_PROTOCOL.md), [sources](SOURCES.md), [per-task scores](tasks.csv) and [full statistics](summary.json).

A is the independent single winner and B is native stacking. C through F all use the original Caruana vote, starting from standard CFO, original v1, cost-v1 and cost-six respectively. G is the capped hybrid. H uses E for classification and F for regression. I debits one advisor decision over 36 uses. J charges it in full before search. U keeps the chosen model's full allowance and adds the decision cost as a diagnostic.

A win requires more than 0.001 AUC or 1% relative loss reduction. Larger margins are 0.005 and 5%. W/T/L counts wins, ties and losses for the first method. Scores average seeds within each fold and then folds within each dataset. Every dataset contributes once. Lower mean ranks are better. The first table uses datasets with complete scores for A–I.

## Overall ranks

| Allowance | Tasks | A | B | C | D | E | F | G | H | I | Friedman p |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1× | 29 | 6.86 | 5.90 | 5.97 | 4.03 | 4.79 | 3.81 | 4.83 | 3.64 | 5.17 | 1.12e-05 |
| 2× | 58 | 7.09 | 5.43 | 5.24 | 4.91 | 4.32 | 3.80 | 5.08 | 3.84 | 5.29 | 2.01e-10 |
| 4× | 58 | 7.33 | 5.34 | 4.47 | 4.88 | 4.45 | 3.94 | 5.86 | 3.89 | 4.84 | 1.7e-12 |
| 8× | 58 | 7.41 | 5.03 | 4.16 | 4.97 | 4.58 | 4.32 | 5.86 | 4.22 | 4.45 | 7.94e-12 |
| 15 trials | 58 | 7.81 | 5.21 | 5.81 | 3.95 | 4.23 | 3.94 | 4.83 | 3.71 | 5.52 | 5.4e-19 |
| 30 trials | 58 | 7.71 | 5.34 | 5.62 | 3.81 | 4.54 | 3.63 | 5.09 | 3.86 | 5.40 | 4.76e-18 |
| 60 trials | 58 | 7.55 | 5.40 | 5.19 | 3.74 | 4.59 | 4.04 | 5.38 | 4.15 | 4.97 | 4.98e-14 |

### Time-matched ranks

The subset requires complete A–I scores and at most 5% spread in summed training time on each task. Check the separate 2% pooled target in the final column.

| Allowance | Tasks | A | B | C | D | E | F | G | H | I | Pooled spread |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1× | 23 | 7.00 | 5.91 | 5.96 | 4.26 | 4.63 | 3.91 | 5.09 | 3.46 | 4.78 | 0.31% |
| 2× | 53 | 7.32 | 5.26 | 5.13 | 5.02 | 4.34 | 3.71 | 5.17 | 3.82 | 5.23 | 0.10% |
| 4× | 57 | 7.35 | 5.32 | 4.47 | 4.81 | 4.50 | 3.92 | 5.82 | 3.93 | 4.88 | 0.14% |
| 8× | 58 | 7.41 | 5.03 | 4.16 | 4.97 | 4.58 | 4.32 | 5.86 | 4.22 | 4.45 | 0.15% |

## Prespecified tests at 2×

Intervals resample whole tasks within metric 10,000 times and cover the fraction of wins minus losses. The two-sided Wilcoxon tests use paired changes in practical-margin units. The Holm adjustment covers seven contrasts. A positive conclusion requires complete timing matches, a strictly positive lower confidence bound and adjusted p below 0.05.

| Contrast | Tasks | All W/T/L | Within 5% | 95% CI | Holm p | Time match | Supported |
| --- | --- | --- | --- | --- | --- | --- | --- |
| C vs A | all | 36/17/7 | 36/17/7 | 30.00% to 65.00% | 0.0003175 | Yes | Yes |
| C vs B | all | 27/13/20 | 27/13/20 | -10.00% to 33.33% | 0.4959 | Yes | No |
| E vs C | classification | 16/11/13 | 16/11/13 | -17.50% to 32.50% | 0.4959 | Yes | No |
| F vs E | regression | 6/13/1 | 6/13/1 | 0.00% to 50.00% | 0.2665 | Yes | No |
| H vs C | all | 24/21/15 | 24/21/15 | -5.00% to 35.00% | 0.1494 | Yes | No |
| G vs D | all | 7/34/19 | 7/30/19 | -35.00% to -5.00% | 0.2665 | No | No |
| I vs H | all | 10/25/23 | 10/25/23 | -41.38% to -3.45% | 0.06587 | No | No |

## 1×

Training seconds are sums across all attempts per method. Resource columns are medians of within-task medians on completed tasks. Prediction times use warm calls in milliseconds. The two trial columns include and exclude the advisor debit, respectively. H and U reuse existing observations. J may exhaust the budget during selection. Size covers the serialized estimator core and excludes the outer AutoML preprocessing wrapper.

| Arm | Tasks | Errors | Infeasible | Fit s | Trials | Final | Members | KiB | Peak MiB | 1 | 100 | 1,000 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A | 60 | 0 | 0 | 444.24 | 31.0 | 31.0 | 1.0 | 14.0 | 347.0 | 3.10 | 3.07 | 3.30 |
| B | 60 | 0 | 0 | 483.19 | 7.5 | 7.5 | 3.0 | 29.3 | 347.0 | 5.20 | 5.13 | 5.66 |
| C | 60 | 0 | 0 | 444.55 | 14.0 | 14.0 | 5.0 | 44.7 | 413.6 | 6.71 | 6.80 | 7.14 |
| D | 60 | 0 | 0 | 655.97 | 8.5 | 8.5 | 4.5 | 308.1 | 347.0 | 7.29 | 7.47 | 8.14 |
| E | 60 | 0 | 0 | 447.80 | 11.5 | 11.5 | 5.0 | 149.0 | 347.0 | 7.20 | 7.35 | 7.74 |
| F | 60 | 0 | 0 | 455.42 | 11.8 | 11.8 | 5.0 | 130.6 | 347.0 | 6.96 | 7.07 | 7.73 |
| G | 60 | 0 | 0 | 599.56 | 10.0 | 10.0 | 3.0 | 169.5 | 347.0 | 5.21 | 5.22 | 5.87 |
| H | 60 | 0 | 0 | 447.76 | 11.2 | 11.2 | 5.0 | 125.4 | 347.0 | 6.98 | 7.07 | 7.73 |
| I | 29 | 60 | 351 | 435.58 | 19.0 | 11.0 | 3.0 | 59.6 | 307.8 | 5.84 | 5.93 | 6.36 |
| J | 0 | 60 | 1740 | 8084.63 | — | — | — | — | — | — | — | — |
| U | 58 | 0 | 0 | 8513.72 | 297.8 | 11.5 | 5.0 | 73.7 | 347.0 | 6.40 | 6.50 | 6.95 |

### Timing deviations

Over and under compare successful fits with the adjusted allowance. Excess seconds sum positive deviations only. Floor and ceiling count six and 300 completed final trials. The last column counts tasks more than 5% off their cumulative nominal target, including unsuccessful attempts. Pairwise timing checks compare the arms directly.

| Arm | Over | Under | Excess s | Floor | Over at floor | Excess s at floor | Ceiling | Off target |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A | 978 | 822 | 9.68 | 0 | 0 | 0.00 | 0 | 0 |
| B | 1299 | 501 | 147.73 | 830 | 776 | 138.19 | 0 | 18 |
| C | 1135 | 665 | 20.33 | 18 | 13 | 0.53 | 0 | 0 |
| D | 1306 | 494 | 321.18 | 671 | 614 | 308.79 | 0 | 15 |
| E | 1118 | 682 | 36.12 | 179 | 138 | 15.93 | 0 | 2 |
| F | 1135 | 665 | 59.85 | 151 | 128 | 41.76 | 0 | 4 |
| G | 1193 | 607 | 237.65 | 432 | 400 | 221.93 | 0 | 10 |
| H | 1123 | 677 | 35.54 | 183 | 138 | 15.55 | 0 | 2 |
| I | 1046 | 343 | 85.31 | 701 | 647 | 81.32 | 0 | 2 |
| J | 0 | 0 | 0.00 | 0 | 0 | 0.00 | 0 | 60 |

### Paired results

The time subset requires at most 5% per-task spread. At fixed trial count, all complete pairs qualify except for U, which always pays extra. The spread columns compare cumulative training time. Sensitivity replaces failed fits with a training prior. Infeasible fits remain unavailable.

| Contrast | Scope | Tasks | W/T/L | Larger | Subset | Spread | Subset spread | Sensitivity | Seeds 42, 137, 2026 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| C vs A | all | 60/60 | 26/14/20 | 14/30/16 | 26/14/20 | 0.07% | 0.07% | 26/14/20 | 22/21/17 · 25/13/22 · 28/12/20 |
| C vs B | all | 60/60 | 27/4/29 | 17/25/18 | 17/3/22 | 8.69% | 0.38% | 27/4/29 | 27/7/26 · 24/7/29 · 27/5/28 |
| E vs C | classification | 40/40 | 25/7/8 | 17/17/6 | 23/7/8 | 1.16% | 0.08% | 25/7/8 | 26/4/10 · 25/6/9 · 24/7/9 |
| F vs E | regression | 20/20 | 7/12/1 | 1/19/0 | 7/12/1 | 0.03% | 0.03% | 7/12/1 | 8/12/0 · 8/11/1 · 7/9/4 |
| H vs C | all | 60/60 | 35/15/10 | 24/30/6 | 33/15/10 | 0.72% | 0.00% | 35/15/10 | 35/14/11 · 36/13/11 · 34/15/11 |
| G vs D | all | 60/60 | 5/36/19 | 2/49/9 | 5/25/17 | 9.41% | 0.56% | 5/36/19 | 5/37/18 · 8/35/17 · 10/36/14 |
| I vs H | all | 29/60 | 7/8/14 | 1/25/3 | 7/8/14 | 0.20% | 0.20% | 7/8/16 | 4/10/15 · 7/11/11 · 10/6/13 |
| H vs A | all | 60/60 | 42/12/6 | 30/26/4 | 40/12/6 | 0.79% | 0.08% | 42/12/6 | 43/11/6 · 39/9/12 · 35/13/12 |
| E vs C | all | 60/60 | 34/13/13 | 23/31/6 | 32/13/13 | 0.73% | 0.01% | 34/13/13 | 34/11/15 · 35/12/13 · 32/13/15 |
| F vs C | all | 60/60 | 35/15/10 | 27/27/6 | 31/15/10 | 2.44% | 0.04% | 35/15/10 | 35/14/11 · 34/12/14 · 34/17/9 |
| F vs E | all | 60/60 | 20/29/11 | 8/44/8 | 19/26/10 | 1.70% | 0.02% | 20/29/11 | 21/26/13 · 22/26/12 · 22/21/17 |
| D vs C | all | 60/60 | 31/11/18 | 24/28/8 | 19/8/18 | 47.56% | 0.33% | 31/11/18 | 30/10/20 · 33/10/17 · 31/14/15 |
| E vs D | all | 60/60 | 18/23/19 | 9/40/11 | 18/16/11 | 46.49% | 0.33% | 18/23/19 | 19/15/26 · 18/20/22 · 16/22/22 |
| B vs A | all | 60/60 | 32/4/24 | 20/26/14 | 23/3/16 | 8.77% | 0.49% | 32/4/24 | 29/5/26 · 28/8/24 · 31/3/26 |
| I vs A | all | 29/60 | 19/6/4 | 12/16/1 | 19/6/4 | 0.16% | 0.16% | 19/6/6 | 17/8/4 · 18/6/5 · 18/7/4 |
| J vs H | all | 0/60 | 0/0/0 | 0/0/0 | 0/0/0 | — | — | 0/0/2 | 0/0/0 · 0/0/0 · 0/0/0 |
| U vs H | all | 58/60 | 10/32/16 | 6/46/6 | — | 1853.87% | — | 10/32/16 | 7/34/17 · 8/33/17 · 12/31/15 |
| C_auto vs C | all | 60/60 | 1/52/7 | 0/55/5 | 1/52/7 | 0.00% | 0.00% | 1/52/7 | 1/54/5 · 1/53/6 · 1/55/4 |
| D_auto vs D | all | 60/60 | 3/45/12 | 0/56/4 | 3/45/12 | 0.00% | 0.00% | 3/45/12 | 2/45/13 · 6/48/6 · 5/46/9 |
| E_auto vs E | all | 60/60 | 0/52/8 | 0/54/6 | 0/52/8 | 0.00% | 0.00% | 0/52/8 | 2/52/6 · 0/52/8 · 2/52/6 |
| F_auto vs F | all | 60/60 | 1/48/11 | 0/54/6 | 1/48/11 | 0.00% | 0.00% | 1/48/11 | 1/52/7 · 0/51/9 · 3/47/10 |

### Metrics

| Contrast | Metric | W/T/L | Subset W/T/L |
| --- | --- | --- | --- |
| C vs A | roc_auc | 13/1/6 | 13/1/6 |
| C vs A | log_loss | 5/4/11 | 5/4/11 |
| C vs A | rmse | 8/9/3 | 8/9/3 |
| E vs C | roc_auc | 14/3/3 | 13/3/3 |
| E vs C | log_loss | 11/4/5 | 10/4/5 |
| E vs C | rmse | 9/6/5 | 9/6/5 |
| F vs E | roc_auc | 10/5/5 | 10/3/4 |
| F vs E | log_loss | 3/12/5 | 2/11/5 |
| F vs E | rmse | 7/12/1 | 7/12/1 |
| H vs C | roc_auc | 14/3/3 | 13/3/3 |
| H vs C | log_loss | 11/4/5 | 10/4/5 |
| H vs C | rmse | 10/8/2 | 10/8/2 |
| H vs A | roc_auc | 18/1/1 | 17/1/1 |
| H vs A | log_loss | 11/5/4 | 10/5/4 |
| H vs A | rmse | 13/6/1 | 13/6/1 |
| I vs H | roc_auc | 3/1/4 | 3/1/4 |
| I vs H | log_loss | 2/1/1 | 2/1/1 |
| I vs H | rmse | 2/6/9 | 2/6/9 |

## 2×

Training seconds are sums across all attempts per method. Resource columns are medians of within-task medians on completed tasks. Prediction times use warm calls in milliseconds. The two trial columns include and exclude the advisor debit, respectively. H and U reuse existing observations. J may exhaust the budget during selection. Size covers the serialized estimator core and excludes the outer AutoML preprocessing wrapper.

| Arm | Tasks | Errors | Infeasible | Fit s | Trials | Final | Members | KiB | Peak MiB | 1 | 100 | 1,000 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A | 60 | 0 | 0 | 888.30 | 64.5 | 64.5 | 1.0 | 17.4 | 224.7 | 3.05 | 3.01 | 3.12 |
| B | 60 | 0 | 0 | 887.76 | 39.5 | 39.5 | 3.0 | 48.7 | 225.0 | 5.03 | 5.08 | 5.60 |
| C | 60 | 0 | 0 | 888.38 | 29.5 | 29.5 | 6.0 | 73.5 | 224.7 | 7.79 | 7.61 | 8.24 |
| D | 60 | 0 | 0 | 993.87 | 20.0 | 20.0 | 5.0 | 383.9 | 225.1 | 8.33 | 8.35 | 9.25 |
| E | 60 | 0 | 0 | 888.59 | 25.8 | 25.8 | 6.0 | 211.8 | 224.9 | 8.14 | 8.08 | 8.82 |
| F | 60 | 0 | 0 | 887.70 | 27.0 | 27.0 | 6.0 | 158.6 | 224.9 | 7.61 | 7.65 | 8.33 |
| G | 60 | 0 | 0 | 956.51 | 22.0 | 22.0 | 3.0 | 186.5 | 224.7 | 5.06 | 5.14 | 5.79 |
| H | 60 | 0 | 0 | 888.58 | 25.5 | 25.5 | 6.0 | 188.0 | 224.9 | 7.78 | 7.77 | 8.35 |
| I | 58 | 60 | 0 | 864.51 | 27.8 | 20.5 | 5.0 | 90.3 | 225.1 | 6.72 | 6.64 | 7.42 |
| J | 0 | 60 | 1740 | 8084.63 | — | — | — | — | — | — | — | — |
| U | 58 | 0 | 0 | 8941.30 | 313.0 | 27.8 | 5.0 | 104.3 | 224.9 | 6.40 | 6.53 | 7.95 |

### Timing deviations

Over and under compare successful fits with the adjusted allowance. Excess seconds sum positive deviations only. Floor and ceiling count six and 300 completed final trials. The last column counts tasks more than 5% off their cumulative nominal target, including unsuccessful attempts. Pairwise timing checks compare the arms directly.

| Arm | Over | Under | Excess s | Floor | Over at floor | Excess s at floor | Ceiling | Off target |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A | 991 | 809 | 12.36 | 0 | 0 | 0.00 | 0 | 0 |
| B | 987 | 813 | 38.82 | 12 | 3 | 0.16 | 0 | 0 |
| C | 1070 | 730 | 32.06 | 0 | 0 | 0.00 | 0 | 0 |
| D | 1131 | 669 | 218.32 | 196 | 188 | 188.62 | 0 | 5 |
| E | 1065 | 735 | 34.70 | 1 | 1 | 0.16 | 0 | 0 |
| F | 1061 | 739 | 34.37 | 0 | 0 | 0.00 | 0 | 0 |
| G | 1067 | 733 | 173.89 | 129 | 118 | 135.06 | 0 | 3 |
| H | 1060 | 740 | 34.46 | 1 | 1 | 0.16 | 0 | 0 |
| I | 1003 | 737 | 25.54 | 46 | 39 | 1.87 | 0 | 2 |
| J | 0 | 0 | 0.00 | 0 | 0 | 0.00 | 0 | 60 |

### Paired results

The time subset requires at most 5% per-task spread. At fixed trial count, all complete pairs qualify except for U, which always pays extra. The spread columns compare cumulative training time. Sensitivity replaces failed fits with a training prior. Infeasible fits remain unavailable.

| Contrast | Scope | Tasks | W/T/L | Larger | Subset | Spread | Subset spread | Sensitivity | Seeds 42, 137, 2026 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| C vs A | all | 60/60 | 36/17/7 | 16/37/7 | 36/17/7 | 0.01% | 0.01% | 36/17/7 | 35/13/12 · 30/19/11 · 31/17/12 |
| C vs B | all | 60/60 | 27/13/20 | 13/36/11 | 27/13/20 | 0.07% | 0.07% | 27/13/20 | 24/8/28 · 26/18/16 · 27/10/23 |
| E vs C | classification | 40/40 | 16/11/13 | 8/27/5 | 16/11/13 | 0.05% | 0.05% | 16/11/13 | 23/5/12 · 16/8/16 · 19/10/11 |
| F vs E | regression | 20/20 | 6/13/1 | 1/18/1 | 6/13/1 | 0.00% | 0.00% | 6/13/1 | 7/11/2 · 7/13/0 · 4/14/2 |
| H vs C | all | 60/60 | 24/21/15 | 10/45/5 | 24/21/15 | 0.02% | 0.02% | 24/21/15 | 30/17/13 · 24/17/19 · 24/22/14 |
| G vs D | all | 60/60 | 7/34/19 | 1/50/9 | 7/30/19 | 3.91% | 0.08% | 7/34/19 | 9/36/15 · 4/43/13 · 12/34/14 |
| I vs H | all | 58/60 | 10/25/23 | 6/45/7 | 10/25/23 | 0.03% | 0.03% | 10/25/25 | 12/25/21 · 12/24/22 · 12/24/22 |
| H vs A | all | 60/60 | 40/16/4 | 24/33/3 | 40/16/4 | 0.03% | 0.03% | 40/16/4 | 41/13/6 · 37/14/9 · 35/17/8 |
| E vs C | all | 60/60 | 23/20/17 | 10/45/5 | 23/20/17 | 0.02% | 0.02% | 23/20/17 | 31/13/16 · 24/15/21 · 23/20/17 |
| F vs C | all | 60/60 | 30/17/13 | 14/37/9 | 30/17/13 | 0.08% | 0.08% | 30/17/13 | 27/20/13 · 27/18/15 · 20/22/18 |
| F vs E | all | 60/60 | 21/26/13 | 9/43/8 | 21/26/13 | 0.10% | 0.10% | 21/26/13 | 20/26/14 · 25/25/10 · 15/32/13 |
| D vs C | all | 60/60 | 26/14/20 | 14/36/10 | 22/14/19 | 11.88% | 0.00% | 26/14/20 | 25/11/24 · 28/14/18 · 17/20/23 |
| E vs D | all | 60/60 | 19/29/12 | 12/41/7 | 17/28/10 | 11.85% | 0.03% | 19/29/12 | 24/24/12 · 13/29/18 · 19/26/15 |
| B vs A | all | 60/60 | 34/7/19 | 17/29/14 | 34/7/19 | 0.06% | 0.06% | 34/7/19 | 29/11/20 · 27/12/21 · 30/8/22 |
| I vs A | all | 58/60 | 39/12/7 | 18/35/5 | 39/12/7 | 0.00% | 0.00% | 40/12/8 | 34/15/9 · 37/13/8 · 30/18/10 |
| J vs H | all | 0/60 | 0/0/0 | 0/0/0 | 0/0/0 | — | — | 0/0/2 | 0/0/0 · 0/0/0 · 0/0/0 |
| U vs H | all | 58/60 | 7/38/13 | 5/51/2 | — | 934.19% | — | 7/38/13 | 10/34/14 · 11/33/14 · 12/32/14 |
| C_auto vs C | all | 60/60 | 0/51/9 | 0/56/4 | 0/51/9 | 0.00% | 0.00% | 0/51/9 | 1/51/8 · 1/53/6 · 1/49/10 |
| D_auto vs D | all | 60/60 | 2/50/8 | 0/55/5 | 2/50/8 | 0.00% | 0.00% | 2/50/8 | 3/52/5 · 3/49/8 · 6/46/8 |
| E_auto vs E | all | 60/60 | 3/47/10 | 0/56/4 | 3/47/10 | 0.00% | 0.00% | 3/47/10 | 1/52/7 · 3/47/10 · 3/49/8 |
| F_auto vs F | all | 60/60 | 1/51/8 | 0/55/5 | 1/51/8 | 0.00% | 0.00% | 1/51/8 | 2/48/10 · 1/48/11 · 0/50/10 |

### Metrics

| Contrast | Metric | W/T/L | Subset W/T/L |
| --- | --- | --- | --- |
| C vs A | roc_auc | 13/3/4 | 13/3/4 |
| C vs A | log_loss | 11/6/3 | 11/6/3 |
| C vs A | rmse | 12/8/0 | 12/8/0 |
| E vs C | roc_auc | 7/3/10 | 7/3/10 |
| E vs C | log_loss | 9/8/3 | 9/8/3 |
| E vs C | rmse | 7/9/4 | 7/9/4 |
| F vs E | roc_auc | 10/5/5 | 10/5/5 |
| F vs E | log_loss | 5/8/7 | 5/8/7 |
| F vs E | rmse | 6/13/1 | 6/13/1 |
| H vs C | roc_auc | 7/3/10 | 7/3/10 |
| H vs C | log_loss | 9/8/3 | 9/8/3 |
| H vs C | rmse | 8/10/2 | 8/10/2 |
| H vs A | roc_auc | 17/2/1 | 17/2/1 |
| H vs A | log_loss | 11/6/3 | 11/6/3 |
| H vs A | rmse | 12/8/0 | 12/8/0 |
| I vs H | roc_auc | 5/6/9 | 5/6/9 |
| I vs H | log_loss | 4/6/9 | 4/6/9 |
| I vs H | rmse | 1/13/5 | 1/13/5 |

## 4×

Training seconds are sums across all attempts per method. Resource columns are medians of within-task medians on completed tasks. Prediction times use warm calls in milliseconds. The two trial columns include and exclude the advisor debit, respectively. H and U reuse existing observations. J may exhaust the budget during selection. Size covers the serialized estimator core and excludes the outer AutoML preprocessing wrapper.

| Arm | Tasks | Errors | Infeasible | Fit s | Trials | Final | Members | KiB | Peak MiB | 1 | 100 | 1,000 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A | 60 | 0 | 0 | 1776.36 | 114.0 | 114.0 | 1.0 | 20.6 | 272.2 | 3.16 | 3.13 | 3.43 |
| B | 60 | 0 | 0 | 1775.53 | 87.2 | 87.2 | 3.0 | 73.0 | 295.0 | 5.31 | 5.31 | 6.33 |
| C | 60 | 0 | 0 | 1776.33 | 65.0 | 65.0 | 6.2 | 101.6 | 347.0 | 8.83 | 8.88 | 9.74 |
| D | 60 | 0 | 0 | 1786.30 | 40.0 | 40.0 | 6.0 | 428.4 | 347.0 | 9.23 | 9.22 | 10.65 |
| E | 60 | 0 | 0 | 1775.89 | 50.0 | 50.0 | 6.5 | 232.3 | 275.3 | 8.91 | 9.13 | 10.98 |
| F | 60 | 0 | 0 | 1775.69 | 51.8 | 51.8 | 6.5 | 196.1 | 295.0 | 8.77 | 9.02 | 10.24 |
| G | 60 | 0 | 0 | 1777.51 | 45.8 | 45.8 | 3.0 | 188.3 | 295.5 | 5.38 | 5.38 | 6.34 |
| H | 60 | 0 | 0 | 1776.05 | 50.0 | 50.0 | 6.5 | 230.3 | 272.6 | 8.66 | 9.09 | 10.94 |
| I | 58 | 60 | 0 | 1728.84 | 56.0 | 48.5 | 6.0 | 135.4 | 347.0 | 6.84 | 7.15 | 8.85 |
| J | 0 | 60 | 1740 | 8084.63 | — | — | — | — | — | — | — | — |
| U | 58 | 0 | 0 | 9804.88 | 338.5 | 56.2 | 6.0 | 141.2 | 295.3 | 7.66 | 7.50 | 8.97 |

### Timing deviations

Over and under compare successful fits with the adjusted allowance. Excess seconds sum positive deviations only. Floor and ceiling count six and 300 completed final trials. The last column counts tasks more than 5% off their cumulative nominal target, including unsuccessful attempts. Pairwise timing checks compare the arms directly.

| Arm | Over | Under | Excess s | Floor | Over at floor | Excess s at floor | Ceiling | Off target |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A | 1027 | 773 | 20.08 | 0 | 0 | 0.00 | 0 | 0 |
| B | 968 | 832 | 64.07 | 2 | 0 | 0.00 | 0 | 0 |
| C | 996 | 804 | 53.95 | 0 | 0 | 0.00 | 0 | 0 |
| D | 1060 | 740 | 141.52 | 77 | 64 | 77.43 | 0 | 1 |
| E | 1029 | 771 | 58.13 | 0 | 0 | 0.00 | 0 | 0 |
| F | 1026 | 774 | 64.85 | 0 | 0 | 0.00 | 0 | 0 |
| G | 1020 | 780 | 101.24 | 35 | 22 | 19.67 | 0 | 0 |
| H | 1031 | 769 | 57.59 | 0 | 0 | 0.00 | 0 | 0 |
| I | 1007 | 733 | 54.12 | 0 | 0 | 0.00 | 0 | 2 |
| J | 0 | 0 | 0.00 | 0 | 0 | 0.00 | 0 | 60 |

### Paired results

The time subset requires at most 5% per-task spread. At fixed trial count, all complete pairs qualify except for U, which always pays extra. The spread columns compare cumulative training time. Sensitivity replaces failed fits with a training prior. Infeasible fits remain unavailable.

| Contrast | Scope | Tasks | W/T/L | Larger | Subset | Spread | Subset spread | Sensitivity | Seeds 42, 137, 2026 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| C vs A | all | 60/60 | 41/17/2 | 22/37/1 | 41/17/2 | 0.00% | 0.00% | 41/17/2 | 38/20/2 · 32/21/7 · 43/14/3 |
| C vs B | all | 60/60 | 26/21/13 | 16/34/10 | 26/21/13 | 0.04% | 0.04% | 26/21/13 | 24/19/17 · 30/13/17 · 26/16/18 |
| E vs C | classification | 40/40 | 14/14/12 | 6/26/8 | 14/14/12 | 0.06% | 0.06% | 14/14/12 | 14/12/14 · 13/14/13 · 13/14/13 |
| F vs E | regression | 20/20 | 7/12/1 | 0/20/0 | 7/12/1 | 0.03% | 0.03% | 7/12/1 | 10/9/1 · 9/10/1 · 7/8/5 |
| H vs C | all | 60/60 | 20/26/14 | 7/45/8 | 20/26/14 | 0.02% | 0.02% | 20/26/14 | 21/23/16 · 19/26/15 · 21/23/16 |
| G vs D | all | 60/60 | 9/35/16 | 2/49/9 | 8/35/16 | 0.49% | 0.03% | 9/35/16 | 13/30/17 · 6/38/16 · 14/31/15 |
| I vs H | all | 58/60 | 8/34/16 | 7/46/5 | 8/34/16 | 0.04% | 0.04% | 8/34/18 | 14/26/18 · 14/27/17 · 10/25/23 |
| H vs A | all | 60/60 | 44/11/5 | 24/33/3 | 44/11/5 | 0.02% | 0.02% | 44/11/5 | 40/15/5 · 36/15/9 · 40/14/6 |
| E vs C | all | 60/60 | 17/26/17 | 6/45/9 | 17/26/17 | 0.02% | 0.02% | 17/26/17 | 20/21/19 · 18/20/22 · 21/25/14 |
| F vs C | all | 60/60 | 19/26/15 | 7/45/8 | 19/26/15 | 0.04% | 0.04% | 19/26/15 | 22/24/14 · 22/22/16 · 17/25/18 |
| F vs E | all | 60/60 | 18/30/12 | 6/48/6 | 18/30/12 | 0.01% | 0.01% | 18/30/12 | 21/23/16 · 26/23/11 · 17/27/16 |
| D vs C | all | 60/60 | 17/22/21 | 10/40/10 | 17/22/20 | 0.56% | 0.14% | 17/22/21 | 21/18/21 · 21/18/21 · 18/20/22 |
| E vs D | all | 60/60 | 19/27/14 | 7/45/8 | 18/27/14 | 0.59% | 0.14% | 19/27/14 | 20/26/14 · 20/24/16 · 21/21/18 |
| B vs A | all | 60/60 | 33/10/17 | 18/31/11 | 33/10/17 | 0.05% | 0.05% | 33/10/17 | 34/13/13 · 24/13/23 · 32/9/19 |
| I vs A | all | 58/60 | 37/17/4 | 17/38/3 | 37/17/4 | 0.02% | 0.02% | 38/17/5 | 37/15/6 · 32/18/8 · 39/11/8 |
| J vs H | all | 0/60 | 0/0/0 | 0/0/0 | 0/0/0 | — | — | 0/0/2 | 0/0/0 · 0/0/0 · 0/0/0 |
| U vs H | all | 58/60 | 8/38/12 | 5/50/3 | — | 467.41% | — | 8/38/12 | 10/34/14 · 13/31/14 · 11/32/15 |
| C_auto vs C | all | 60/60 | 1/48/11 | 0/56/4 | 1/48/11 | 0.00% | 0.00% | 1/48/11 | 3/52/5 · 0/54/6 · 1/48/11 |
| D_auto vs D | all | 60/60 | 3/49/8 | 0/56/4 | 3/49/8 | 0.00% | 0.00% | 3/49/8 | 3/49/8 · 3/51/6 · 4/51/5 |
| E_auto vs E | all | 60/60 | 0/50/10 | 0/55/5 | 0/50/10 | 0.00% | 0.00% | 0/50/10 | 1/52/7 · 1/53/6 · 0/50/10 |
| F_auto vs F | all | 60/60 | 2/48/10 | 0/55/5 | 2/48/10 | 0.00% | 0.00% | 2/48/10 | 0/51/9 · 0/54/6 · 2/49/9 |

### Metrics

| Contrast | Metric | W/T/L | Subset W/T/L |
| --- | --- | --- | --- |
| C vs A | roc_auc | 17/2/1 | 17/2/1 |
| C vs A | log_loss | 14/5/1 | 14/5/1 |
| C vs A | rmse | 10/10/0 | 10/10/0 |
| E vs C | roc_auc | 8/5/7 | 8/5/7 |
| E vs C | log_loss | 6/9/5 | 6/9/5 |
| E vs C | rmse | 3/12/5 | 3/12/5 |
| F vs E | roc_auc | 8/5/7 | 8/5/7 |
| F vs E | log_loss | 3/13/4 | 3/13/4 |
| F vs E | rmse | 7/12/1 | 7/12/1 |
| H vs C | roc_auc | 8/5/7 | 8/5/7 |
| H vs C | log_loss | 6/9/5 | 6/9/5 |
| H vs C | rmse | 6/12/2 | 6/12/2 |
| H vs A | roc_auc | 19/0/1 | 19/0/1 |
| H vs A | log_loss | 12/4/4 | 12/4/4 |
| H vs A | rmse | 13/7/0 | 13/7/0 |
| I vs H | roc_auc | 4/8/8 | 4/8/8 |
| I vs H | log_loss | 4/12/3 | 4/12/3 |
| I vs H | rmse | 0/14/5 | 0/14/5 |

## 8×

Training seconds are sums across all attempts per method. Resource columns are medians of within-task medians on completed tasks. Prediction times use warm calls in milliseconds. The two trial columns include and exclude the advisor debit, respectively. H and U reuse existing observations. J may exhaust the budget during selection. Size covers the serialized estimator core and excludes the outer AutoML preprocessing wrapper.

| Arm | Tasks | Errors | Infeasible | Fit s | Trials | Final | Members | KiB | Peak MiB | 1 | 100 | 1,000 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A | 60 | 0 | 0 | 3549.35 | 209.5 | 209.5 | 1.0 | 26.0 | 309.9 | 3.31 | 3.21 | 3.84 |
| B | 60 | 0 | 0 | 3554.46 | 181.2 | 181.2 | 3.0 | 87.0 | 306.5 | 5.55 | 5.57 | 6.57 |
| C | 60 | 0 | 0 | 3551.32 | 162.8 | 162.8 | 7.0 | 132.5 | 320.1 | 9.32 | 9.42 | 11.32 |
| D | 60 | 0 | 0 | 3550.60 | 100.5 | 100.5 | 6.0 | 479.8 | 316.7 | 10.17 | 10.15 | 11.59 |
| E | 60 | 0 | 0 | 3552.83 | 138.8 | 138.8 | 6.8 | 224.5 | 306.5 | 9.42 | 9.29 | 12.32 |
| F | 60 | 0 | 0 | 3553.22 | 142.2 | 142.2 | 6.2 | 216.6 | 306.5 | 9.60 | 9.43 | 11.35 |
| G | 60 | 0 | 0 | 3550.50 | 102.5 | 102.5 | 3.0 | 168.9 | 320.1 | 5.43 | 5.45 | 6.54 |
| H | 60 | 0 | 0 | 3554.22 | 138.8 | 138.8 | 6.0 | 240.4 | 306.5 | 9.43 | 9.31 | 11.45 |
| I | 58 | 60 | 0 | 3458.69 | 147.5 | 140.5 | 6.0 | 147.7 | 320.1 | 7.73 | 7.80 | 10.37 |
| J | 0 | 60 | 1740 | 8084.63 | — | — | — | — | — | — | — | — |
| U | 58 | 0 | 0 | 11531.29 | 407.8 | 152.2 | 6.0 | 149.1 | 290.9 | 7.13 | 7.82 | 10.32 |

### Timing deviations

Over and under compare successful fits with the adjusted allowance. Excess seconds sum positive deviations only. Floor and ceiling count six and 300 completed final trials. The last column counts tasks more than 5% off their cumulative nominal target, including unsuccessful attempts. Pairwise timing checks compare the arms directly.

| Arm | Over | Under | Excess s | Floor | Over at floor | Excess s at floor | Ceiling | Off target |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A | 1044 | 756 | 28.27 | 0 | 0 | 0.00 | 129 | 0 |
| B | 966 | 834 | 112.90 | 1 | 0 | 0.00 | 52 | 0 |
| C | 1001 | 799 | 85.80 | 0 | 0 | 0.00 | 42 | 0 |
| D | 1016 | 784 | 128.03 | 2 | 1 | 0.13 | 8 | 0 |
| E | 1016 | 784 | 85.94 | 0 | 0 | 0.00 | 27 | 0 |
| F | 1012 | 788 | 86.19 | 0 | 0 | 0.00 | 26 | 0 |
| G | 979 | 821 | 115.04 | 1 | 0 | 0.00 | 11 | 0 |
| H | 1007 | 793 | 82.05 | 0 | 0 | 0.00 | 26 | 0 |
| I | 988 | 752 | 79.82 | 0 | 0 | 0.00 | 25 | 2 |
| J | 0 | 0 | 0.00 | 0 | 0 | 0.00 | 0 | 60 |

### Paired results

The time subset requires at most 5% per-task spread. At fixed trial count, all complete pairs qualify except for U, which always pays extra. The spread columns compare cumulative training time. Sensitivity replaces failed fits with a training prior. Infeasible fits remain unavailable.

| Contrast | Scope | Tasks | W/T/L | Larger | Subset | Spread | Subset spread | Sensitivity | Seeds 42, 137, 2026 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| C vs A | all | 60/60 | 41/18/1 | 21/39/0 | 41/18/1 | 0.06% | 0.06% | 41/18/1 | 39/17/4 · 36/19/5 · 40/16/4 |
| C vs B | all | 60/60 | 28/16/16 | 14/33/13 | 28/16/16 | 0.09% | 0.09% | 28/16/16 | 28/16/16 · 25/17/18 · 29/14/17 |
| E vs C | classification | 40/40 | 11/17/12 | 6/26/8 | 11/17/12 | 0.02% | 0.02% | 11/17/12 | 16/14/10 · 7/13/20 · 6/14/20 |
| F vs E | regression | 20/20 | 8/12/0 | 1/19/0 | 8/12/0 | 0.12% | 0.12% | 8/12/0 | 11/7/2 · 7/12/1 · 6/12/2 |
| H vs C | all | 60/60 | 16/31/13 | 6/46/8 | 16/31/13 | 0.08% | 0.08% | 16/31/13 | 20/27/13 · 13/25/22 · 12/25/23 |
| G vs D | all | 60/60 | 9/32/19 | 4/48/8 | 9/32/19 | 0.00% | 0.00% | 9/32/19 | 7/35/18 · 7/31/22 · 9/35/16 |
| I vs H | all | 58/60 | 11/34/13 | 6/50/2 | 11/34/13 | 0.01% | 0.01% | 11/34/15 | 12/33/13 · 12/30/16 · 14/29/15 |
| H vs A | all | 60/60 | 40/17/3 | 23/34/3 | 40/17/3 | 0.14% | 0.14% | 40/17/3 | 39/18/3 · 35/17/8 · 36/17/7 |
| E vs C | all | 60/60 | 13/32/15 | 6/45/9 | 13/32/15 | 0.04% | 0.04% | 13/32/15 | 20/24/16 · 10/27/23 · 9/28/23 |
| F vs C | all | 60/60 | 17/28/15 | 7/44/9 | 17/28/15 | 0.05% | 0.05% | 17/28/15 | 18/28/14 · 15/27/18 · 14/26/20 |
| F vs E | all | 60/60 | 17/31/12 | 7/49/4 | 17/31/12 | 0.01% | 0.01% | 17/31/12 | 18/28/14 · 18/31/11 · 16/34/10 |
| D vs C | all | 60/60 | 12/30/18 | 8/41/11 | 12/30/18 | 0.02% | 0.02% | 12/30/18 | 16/23/21 · 17/22/21 · 16/25/19 |
| E vs D | all | 60/60 | 16/31/13 | 8/43/9 | 16/31/13 | 0.06% | 0.06% | 16/31/13 | 20/25/15 · 16/27/17 · 17/27/16 |
| B vs A | all | 60/60 | 33/12/15 | 19/30/11 | 33/12/15 | 0.14% | 0.14% | 33/12/15 | 32/11/17 · 29/13/18 · 33/10/17 |
| I vs A | all | 58/60 | 37/18/3 | 21/35/2 | 37/18/3 | 0.15% | 0.15% | 38/18/4 | 33/21/4 · 33/19/6 · 37/15/6 |
| J vs H | all | 0/60 | 0/0/0 | 0/0/0 | 0/0/0 | — | — | 0/0/2 | 0/0/0 · 0/0/0 · 0/0/0 |
| U vs H | all | 58/60 | 10/36/12 | 6/50/2 | — | 233.47% | — | 10/36/12 | 12/34/12 · 13/30/15 · 13/32/13 |
| C_auto vs C | all | 60/60 | 1/49/10 | 1/56/3 | 1/49/10 | 0.00% | 0.00% | 1/49/10 | 2/49/9 · 1/52/7 · 3/53/4 |
| D_auto vs D | all | 60/60 | 3/49/8 | 0/56/4 | 3/49/8 | 0.00% | 0.00% | 3/49/8 | 1/49/10 · 2/50/8 · 5/49/6 |
| E_auto vs E | all | 60/60 | 1/52/7 | 0/56/4 | 1/52/7 | 0.00% | 0.00% | 1/52/7 | 1/53/6 · 1/53/6 · 3/50/7 |
| F_auto vs F | all | 60/60 | 1/47/12 | 0/55/5 | 1/47/12 | 0.00% | 0.00% | 1/47/12 | 2/48/10 · 4/50/6 · 1/48/11 |

### Metrics

| Contrast | Metric | W/T/L | Subset W/T/L |
| --- | --- | --- | --- |
| C vs A | roc_auc | 18/1/1 | 18/1/1 |
| C vs A | log_loss | 15/5/0 | 15/5/0 |
| C vs A | rmse | 8/12/0 | 8/12/0 |
| E vs C | roc_auc | 6/7/7 | 6/7/7 |
| E vs C | log_loss | 5/10/5 | 5/10/5 |
| E vs C | rmse | 2/15/3 | 2/15/3 |
| F vs E | roc_auc | 7/6/7 | 7/6/7 |
| F vs E | log_loss | 2/13/5 | 2/13/5 |
| F vs E | rmse | 8/12/0 | 8/12/0 |
| H vs C | roc_auc | 6/7/7 | 6/7/7 |
| H vs C | log_loss | 5/10/5 | 5/10/5 |
| H vs C | rmse | 5/14/1 | 5/14/1 |
| H vs A | roc_auc | 18/2/0 | 18/2/0 |
| H vs A | log_loss | 13/4/3 | 13/4/3 |
| H vs A | rmse | 9/11/0 | 9/11/0 |
| I vs H | roc_auc | 5/10/5 | 5/10/5 |
| I vs H | log_loss | 5/11/3 | 5/11/3 |
| I vs H | rmse | 1/13/5 | 1/13/5 |

## 15 trials

Training seconds are sums across all attempts per method. Resource columns are medians of within-task medians on completed tasks. Prediction times use warm calls in milliseconds. The two trial columns include and exclude the advisor debit, respectively. H and U reuse existing observations. J may exhaust the budget during selection. Size covers the serialized estimator core and excludes the outer AutoML preprocessing wrapper.

| Arm | Tasks | Errors | Infeasible | Fit s | Trials | Final | Members | KiB | Peak MiB | 1 | 100 | 1,000 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A | 60 | 0 | 0 | 234.11 | 15.0 | 15.0 | 1.0 | 11.6 | 247.7 | 3.14 | 3.12 | 3.41 |
| B | 60 | 0 | 0 | 578.58 | 15.0 | 15.0 | 3.0 | 32.5 | 252.8 | 4.97 | 4.99 | 5.38 |
| C | 60 | 0 | 0 | 432.98 | 15.0 | 15.0 | 5.0 | 45.7 | 252.8 | 6.17 | 6.22 | 6.55 |
| D | 60 | 0 | 0 | 1059.18 | 15.0 | 15.0 | 5.0 | 380.0 | 248.4 | 7.44 | 7.69 | 8.26 |
| E | 60 | 0 | 0 | 580.04 | 15.0 | 15.0 | 5.0 | 176.1 | 252.3 | 6.90 | 6.90 | 7.71 |
| F | 60 | 0 | 0 | 608.03 | 15.0 | 15.0 | 5.0 | 143.9 | 247.7 | 6.76 | 6.92 | 7.65 |
| G | 60 | 0 | 0 | 899.16 | 15.0 | 15.0 | 3.0 | 185.7 | 247.7 | 4.99 | 4.94 | 5.61 |
| H | 60 | 0 | 0 | 577.49 | 15.0 | 15.0 | 5.0 | 151.0 | 247.7 | 6.93 | 6.94 | 7.82 |
| I | 58 | 60 | 0 | 495.95 | 15.0 | 7.0 | 3.0 | 62.3 | 252.8 | 5.10 | 5.16 | 5.48 |
| U | 58 | 0 | 0 | 8609.52 | 303.0 | 15.0 | 5.0 | 76.0 | 251.9 | 5.96 | 6.17 | 6.68 |

### Paired results

The time subset requires at most 5% per-task spread. At fixed trial count, all complete pairs qualify except for U, which always pays extra. The spread columns compare cumulative training time. Sensitivity replaces failed fits with a training prior. Infeasible fits remain unavailable.

| Contrast | Scope | Tasks | W/T/L | Larger | Subset | Spread | Subset spread | Sensitivity | Seeds 42, 137, 2026 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| C vs A | all | 60/60 | 40/19/1 | 21/39/0 | 40/19/1 | 84.94% | 84.94% | 40/19/1 | 31/26/3 · 32/24/4 · 39/19/2 |
| C vs B | all | 60/60 | 20/10/30 | 11/31/18 | 20/10/30 | 33.63% | 33.63% | 20/10/30 | 19/9/32 · 21/13/26 · 23/11/26 |
| E vs C | classification | 40/40 | 26/4/10 | 16/19/5 | 26/4/10 | 33.08% | 33.08% | 26/4/10 | 29/2/9 · 23/6/11 · 24/5/11 |
| F vs E | regression | 20/20 | 9/10/1 | 1/18/1 | 9/10/1 | 2.09% | 2.09% | 9/10/1 | 8/11/1 · 5/11/4 · 8/9/3 |
| H vs C | all | 60/60 | 37/11/12 | 24/31/5 | 37/11/12 | 33.38% | 33.38% | 37/11/12 | 42/6/12 · 33/13/14 · 34/13/13 |
| G vs D | all | 60/60 | 0/43/17 | 0/53/7 | 0/43/17 | 17.80% | 17.80% | 0/43/17 | 4/43/13 · 1/43/16 · 4/44/12 |
| I vs H | all | 58/60 | 12/17/29 | 5/38/15 | 12/17/29 | 14.53% | 14.53% | 12/17/31 | 10/18/30 · 9/16/33 · 17/12/29 |
| H vs A | all | 60/60 | 49/7/4 | 37/22/1 | 49/7/4 | 146.67% | 146.67% | 49/7/4 | 47/8/5 · 46/8/6 · 46/9/5 |
| E vs C | all | 60/60 | 35/11/14 | 23/32/5 | 35/11/14 | 33.97% | 33.97% | 35/11/14 | 39/9/12 · 33/12/15 · 33/12/15 |
| F vs C | all | 60/60 | 35/14/11 | 26/26/8 | 35/14/11 | 40.43% | 40.43% | 35/14/11 | 41/7/12 · 33/12/15 · 34/15/11 |
| F vs E | all | 60/60 | 20/25/15 | 6/48/6 | 20/25/15 | 4.83% | 4.83% | 20/25/15 | 21/27/12 · 18/21/21 · 22/28/10 |
| D vs C | all | 60/60 | 35/8/17 | 26/25/9 | 35/8/17 | 144.63% | 144.63% | 35/8/17 | 34/9/17 · 32/10/18 · 35/9/16 |
| E vs D | all | 60/60 | 20/21/19 | 14/38/8 | 20/21/19 | 82.61% | 82.61% | 20/21/19 | 20/22/18 · 15/25/20 · 11/23/26 |
| B vs A | all | 60/60 | 39/8/13 | 31/21/8 | 39/8/13 | 147.14% | 147.14% | 39/8/13 | 38/7/15 · 37/9/14 · 38/9/13 |
| I vs A | all | 58/60 | 43/12/3 | 34/22/2 | 43/12/3 | 115.87% | 115.87% | 43/12/5 | 39/14/5 · 38/11/9 · 44/9/5 |
| U vs H | all | 58/60 | 9/31/18 | 4/50/4 | — | 1416.33% | — | 9/31/18 | 8/31/19 · 12/30/16 · 11/33/14 |
| C_auto vs C | all | 60/60 | 0/52/8 | 0/56/4 | 0/52/8 | 0.00% | 0.00% | 0/52/8 | 1/54/5 · 1/53/6 · 0/54/6 |
| D_auto vs D | all | 60/60 | 3/49/8 | 0/55/5 | 3/49/8 | 0.00% | 0.00% | 3/49/8 | 4/49/7 · 4/49/7 · 5/49/6 |
| E_auto vs E | all | 60/60 | 1/48/11 | 0/54/6 | 1/48/11 | 0.00% | 0.00% | 1/48/11 | 3/52/5 · 3/47/10 · 1/48/11 |
| F_auto vs F | all | 60/60 | 1/49/10 | 0/55/5 | 1/49/10 | 0.00% | 0.00% | 1/49/10 | 2/53/5 · 0/51/9 · 2/48/10 |

### Metrics

| Contrast | Metric | W/T/L | Subset W/T/L |
| --- | --- | --- | --- |
| C vs A | roc_auc | 20/0/0 | 20/0/0 |
| C vs A | log_loss | 12/8/0 | 12/8/0 |
| C vs A | rmse | 8/11/1 | 8/11/1 |
| E vs C | roc_auc | 14/1/5 | 14/1/5 |
| E vs C | log_loss | 12/3/5 | 12/3/5 |
| E vs C | rmse | 9/7/4 | 9/7/4 |
| F vs E | roc_auc | 9/5/6 | 9/5/6 |
| F vs E | log_loss | 2/10/8 | 2/10/8 |
| F vs E | rmse | 9/10/1 | 9/10/1 |
| H vs C | roc_auc | 14/1/5 | 14/1/5 |
| H vs C | log_loss | 12/3/5 | 12/3/5 |
| H vs C | rmse | 11/7/2 | 11/7/2 |
| H vs A | roc_auc | 20/0/0 | 20/0/0 |
| H vs A | log_loss | 14/4/2 | 14/4/2 |
| H vs A | rmse | 15/3/2 | 15/3/2 |
| I vs H | roc_auc | 4/3/13 | 4/3/13 |
| I vs H | log_loss | 5/7/7 | 5/7/7 |
| I vs H | rmse | 3/7/9 | 3/7/9 |

## 30 trials

Training seconds are sums across all attempts per method. Resource columns are medians of within-task medians on completed tasks. Prediction times use warm calls in milliseconds. The two trial columns include and exclude the advisor debit, respectively. H and U reuse existing observations. J may exhaust the budget during selection. Size covers the serialized estimator core and excludes the outer AutoML preprocessing wrapper.

| Arm | Tasks | Errors | Infeasible | Fit s | Trials | Final | Members | KiB | Peak MiB | 1 | 100 | 1,000 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A | 60 | 0 | 0 | 485.25 | 30.0 | 30.0 | 1.0 | 14.1 | 276.8 | 3.01 | 3.02 | 3.18 |
| B | 60 | 0 | 0 | 854.38 | 30.0 | 30.0 | 3.0 | 43.0 | 279.7 | 4.97 | 4.92 | 5.47 |
| C | 60 | 0 | 0 | 846.73 | 30.0 | 30.0 | 5.0 | 66.5 | 276.8 | 7.11 | 6.84 | 7.52 |
| D | 60 | 0 | 0 | 1989.50 | 30.0 | 30.0 | 6.0 | 451.1 | 276.8 | 8.18 | 8.09 | 10.11 |
| E | 60 | 0 | 0 | 1142.27 | 30.0 | 30.0 | 6.0 | 229.5 | 276.8 | 7.80 | 7.77 | 9.20 |
| F | 60 | 0 | 0 | 1206.78 | 30.0 | 30.0 | 6.0 | 178.7 | 276.8 | 7.36 | 7.49 | 9.12 |
| G | 60 | 0 | 0 | 1731.45 | 30.0 | 30.0 | 3.0 | 183.8 | 279.7 | 5.12 | 5.12 | 6.20 |
| H | 60 | 0 | 0 | 1144.41 | 30.0 | 30.0 | 6.0 | 209.1 | 276.8 | 7.44 | 7.70 | 9.12 |
| I | 58 | 60 | 0 | 1027.28 | 30.0 | 22.0 | 5.0 | 85.9 | 276.8 | 6.29 | 6.20 | 7.93 |
| U | 58 | 0 | 0 | 9115.85 | 318.0 | 30.0 | 5.5 | 103.2 | 276.8 | 6.42 | 6.79 | 7.99 |

### Paired results

The time subset requires at most 5% per-task spread. At fixed trial count, all complete pairs qualify except for U, which always pays extra. The spread columns compare cumulative training time. Sensitivity replaces failed fits with a training prior. Infeasible fits remain unavailable.

| Contrast | Scope | Tasks | W/T/L | Larger | Subset | Spread | Subset spread | Sensitivity | Seeds 42, 137, 2026 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| C vs A | all | 60/60 | 45/14/1 | 23/37/0 | 45/14/1 | 74.49% | 74.49% | 45/14/1 | 36/21/3 · 37/21/2 · 41/16/3 |
| C vs B | all | 60/60 | 24/15/21 | 15/33/12 | 24/15/21 | 0.90% | 0.90% | 24/15/21 | 21/14/25 · 23/15/22 · 26/12/22 |
| E vs C | classification | 40/40 | 19/7/14 | 8/23/9 | 19/7/14 | 35.72% | 35.72% | 19/7/14 | 19/9/12 · 20/7/13 · 17/11/12 |
| F vs E | regression | 20/20 | 7/12/1 | 3/17/0 | 7/12/1 | 0.91% | 0.91% | 7/12/1 | 8/12/0 · 6/12/2 · 8/9/3 |
| H vs C | all | 60/60 | 29/15/16 | 15/36/9 | 29/15/16 | 35.16% | 35.16% | 29/15/16 | 29/18/13 · 31/14/15 · 26/20/14 |
| G vs D | all | 60/60 | 1/47/12 | 0/55/5 | 1/47/12 | 14.90% | 14.90% | 1/47/12 | 8/43/9 · 3/43/14 · 4/42/14 |
| I vs H | all | 58/60 | 11/24/23 | 7/44/7 | 11/24/23 | 9.68% | 9.68% | 11/24/25 | 8/30/20 · 11/28/19 · 10/21/27 |
| H vs A | all | 60/60 | 45/10/5 | 31/27/2 | 45/10/5 | 135.84% | 135.84% | 45/10/5 | 39/13/8 · 41/8/11 · 42/11/7 |
| E vs C | all | 60/60 | 29/13/18 | 14/37/9 | 29/13/18 | 34.90% | 34.90% | 29/13/18 | 28/16/16 · 30/13/17 · 24/20/16 |
| F vs C | all | 60/60 | 28/17/15 | 16/36/8 | 28/17/15 | 42.52% | 42.52% | 28/17/15 | 30/18/12 · 34/15/11 · 29/18/13 |
| F vs E | all | 60/60 | 21/31/8 | 10/48/2 | 21/31/8 | 5.65% | 5.65% | 21/31/8 | 22/26/12 · 22/27/11 · 23/25/12 |
| D vs C | all | 60/60 | 30/15/15 | 20/30/10 | 30/15/15 | 134.96% | 134.96% | 30/15/15 | 30/18/12 · 27/16/17 · 28/14/18 |
| E vs D | all | 60/60 | 15/30/15 | 8/44/8 | 15/30/15 | 74.17% | 74.17% | 15/30/15 | 16/27/17 · 15/27/18 · 13/27/20 |
| B vs A | all | 60/60 | 37/8/15 | 23/27/10 | 37/8/15 | 76.07% | 76.07% | 37/8/15 | 38/10/12 · 30/15/15 · 36/9/15 |
| I vs A | all | 58/60 | 40/14/4 | 28/27/3 | 40/14/4 | 115.40% | 115.40% | 40/14/6 | 39/12/7 · 42/13/3 · 36/14/8 |
| U vs H | all | 58/60 | 10/30/18 | 6/45/7 | — | 709.23% | — | 10/30/18 | 8/36/14 · 9/30/19 · 10/29/19 |
| C_auto vs C | all | 60/60 | 2/50/8 | 0/56/4 | 2/50/8 | 0.00% | 0.00% | 2/50/8 | 1/56/3 · 1/55/4 · 3/47/10 |
| D_auto vs D | all | 60/60 | 2/50/8 | 0/58/2 | 2/50/8 | 0.00% | 0.00% | 2/50/8 | 3/52/5 · 2/49/9 · 3/52/5 |
| E_auto vs E | all | 60/60 | 0/49/11 | 0/56/4 | 0/49/11 | 0.00% | 0.00% | 0/49/11 | 0/50/10 · 3/50/7 · 2/50/8 |
| F_auto vs F | all | 60/60 | 0/52/8 | 0/54/6 | 0/52/8 | 0.00% | 0.00% | 0/52/8 | 2/48/10 · 1/51/8 · 0/50/10 |

### Metrics

| Contrast | Metric | W/T/L | Subset W/T/L |
| --- | --- | --- | --- |
| C vs A | roc_auc | 20/0/0 | 20/0/0 |
| C vs A | log_loss | 15/4/1 | 15/4/1 |
| C vs A | rmse | 10/10/0 | 10/10/0 |
| E vs C | roc_auc | 11/2/7 | 11/2/7 |
| E vs C | log_loss | 8/5/7 | 8/5/7 |
| E vs C | rmse | 10/6/4 | 10/6/4 |
| F vs E | roc_auc | 10/6/4 | 10/6/4 |
| F vs E | log_loss | 4/13/3 | 4/13/3 |
| F vs E | rmse | 7/12/1 | 7/12/1 |
| H vs C | roc_auc | 11/2/7 | 11/2/7 |
| H vs C | log_loss | 8/5/7 | 8/5/7 |
| H vs C | rmse | 10/8/2 | 10/8/2 |
| H vs A | roc_auc | 18/1/1 | 18/1/1 |
| H vs A | log_loss | 14/4/2 | 14/4/2 |
| H vs A | rmse | 13/5/2 | 13/5/2 |
| I vs H | roc_auc | 4/7/9 | 4/7/9 |
| I vs H | log_loss | 5/8/6 | 5/8/6 |
| I vs H | rmse | 2/9/8 | 2/9/8 |

## 60 trials

Training seconds are sums across all attempts per method. Resource columns are medians of within-task medians on completed tasks. Prediction times use warm calls in milliseconds. The two trial columns include and exclude the advisor debit, respectively. H and U reuse existing observations. J may exhaust the budget during selection. Size covers the serialized estimator core and excludes the outer AutoML preprocessing wrapper.

| Arm | Tasks | Errors | Infeasible | Fit s | Trials | Final | Members | KiB | Peak MiB | 1 | 100 | 1,000 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A | 60 | 0 | 0 | 1094.60 | 60.0 | 60.0 | 1.0 | 17.4 | 336.8 | 3.07 | 3.00 | 3.16 |
| B | 60 | 0 | 0 | 1608.29 | 60.0 | 60.0 | 3.0 | 62.2 | 338.6 | 5.14 | 5.17 | 6.20 |
| C | 60 | 0 | 0 | 1731.73 | 60.0 | 60.0 | 6.0 | 95.8 | 336.5 | 8.00 | 8.05 | 9.52 |
| D | 60 | 0 | 0 | 3962.64 | 60.0 | 60.0 | 6.8 | 483.8 | 336.8 | 9.61 | 10.21 | 12.22 |
| E | 60 | 0 | 0 | 2370.52 | 60.0 | 60.0 | 6.2 | 225.3 | 341.9 | 9.28 | 9.29 | 11.19 |
| F | 60 | 0 | 0 | 2530.80 | 60.0 | 60.0 | 6.2 | 191.0 | 336.8 | 8.56 | 8.70 | 11.11 |
| G | 60 | 0 | 0 | 3533.58 | 60.0 | 60.0 | 3.0 | 181.5 | 336.8 | 5.16 | 5.45 | 6.87 |
| H | 60 | 0 | 0 | 2381.45 | 60.0 | 60.0 | 6.0 | 217.8 | 336.8 | 9.28 | 9.27 | 11.11 |
| I | 58 | 60 | 0 | 2151.47 | 60.0 | 52.0 | 6.0 | 120.6 | 336.2 | 7.48 | 7.98 | 9.75 |
| U | 58 | 0 | 0 | 10238.50 | 348.0 | 60.0 | 6.0 | 136.3 | 338.6 | 7.06 | 7.75 | 9.81 |

### Paired results

The time subset requires at most 5% per-task spread. At fixed trial count, all complete pairs qualify except for U, which always pays extra. The spread columns compare cumulative training time. Sensitivity replaces failed fits with a training prior. Infeasible fits remain unavailable.

| Contrast | Scope | Tasks | W/T/L | Larger | Subset | Spread | Subset spread | Sensitivity | Seeds 42, 137, 2026 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| C vs A | all | 60/60 | 46/13/1 | 21/38/1 | 46/13/1 | 58.21% | 58.21% | 46/13/1 | 34/20/6 · 43/15/2 · 40/15/5 |
| C vs B | all | 60/60 | 26/19/15 | 16/33/11 | 26/19/15 | 7.68% | 7.68% | 26/19/15 | 27/15/18 · 25/19/16 · 26/16/18 |
| E vs C | classification | 40/40 | 14/13/13 | 7/23/10 | 14/13/13 | 38.38% | 38.38% | 14/13/13 | 17/9/14 · 12/13/15 · 12/15/13 |
| F vs E | regression | 20/20 | 7/12/1 | 0/19/1 | 7/12/1 | 2.04% | 2.04% | 7/12/1 | 6/13/1 · 6/13/1 · 5/13/2 |
| H vs C | all | 60/60 | 22/23/15 | 10/40/10 | 22/23/15 | 37.52% | 37.52% | 22/23/15 | 25/19/16 · 21/22/17 · 17/26/17 |
| G vs D | all | 60/60 | 4/38/18 | 2/52/6 | 4/38/18 | 12.14% | 12.14% | 4/38/18 | 3/37/20 · 3/39/18 · 6/40/14 |
| I vs H | all | 58/60 | 11/35/12 | 6/47/5 | 11/35/12 | 9.05% | 9.05% | 11/35/14 | 15/28/15 · 11/28/19 · 11/25/22 |
| H vs A | all | 60/60 | 42/13/5 | 25/30/5 | 42/13/5 | 117.56% | 117.56% | 42/13/5 | 40/12/8 · 41/12/7 · 37/14/9 |
| E vs C | all | 60/60 | 21/22/17 | 9/41/10 | 21/22/17 | 36.89% | 36.89% | 21/22/17 | 25/17/18 · 21/19/20 · 16/27/17 |
| F vs C | all | 60/60 | 23/22/15 | 9/40/11 | 23/22/15 | 46.14% | 46.14% | 23/22/15 | 24/23/13 · 23/22/15 · 13/28/19 |
| F vs E | all | 60/60 | 17/33/10 | 4/51/5 | 17/33/10 | 6.76% | 6.76% | 17/33/10 | 19/30/11 · 21/31/8 · 13/34/13 |
| D vs C | all | 60/60 | 25/19/16 | 11/39/10 | 25/19/16 | 128.83% | 128.83% | 25/19/16 | 25/19/16 · 23/18/19 · 22/22/16 |
| E vs D | all | 60/60 | 12/31/17 | 5/45/10 | 12/31/17 | 67.16% | 67.16% | 12/31/17 | 13/30/17 · 14/30/16 · 12/32/16 |
| B vs A | all | 60/60 | 35/10/15 | 18/31/11 | 35/10/15 | 46.93% | 46.93% | 35/10/15 | 31/13/16 · 32/12/16 · 28/14/18 |
| I vs A | all | 58/60 | 40/14/4 | 23/31/4 | 40/14/4 | 99.87% | 99.87% | 41/14/5 | 38/14/6 · 36/14/8 · 36/17/5 |
| U vs H | all | 58/60 | 10/38/10 | 6/51/1 | — | 336.44% | — | 10/38/10 | 11/35/12 · 10/36/12 · 9/33/16 |
| C_auto vs C | all | 60/60 | 1/49/10 | 1/56/3 | 1/49/10 | 0.00% | 0.00% | 1/49/10 | 2/52/6 · 0/54/6 · 1/52/7 |
| D_auto vs D | all | 60/60 | 2/50/8 | 1/55/4 | 2/50/8 | 0.00% | 0.00% | 2/50/8 | 2/52/6 · 2/51/7 · 4/50/6 |
| E_auto vs E | all | 60/60 | 0/48/12 | 0/55/5 | 0/48/12 | 0.00% | 0.00% | 0/48/12 | 1/51/8 · 1/51/8 · 0/52/8 |
| F_auto vs F | all | 60/60 | 1/50/9 | 0/55/5 | 1/50/9 | 0.00% | 0.00% | 1/50/9 | 2/49/9 · 0/51/9 · 1/50/9 |

### Metrics

| Contrast | Metric | W/T/L | Subset W/T/L |
| --- | --- | --- | --- |
| C vs A | roc_auc | 19/1/0 | 19/1/0 |
| C vs A | log_loss | 14/5/1 | 14/5/1 |
| C vs A | rmse | 13/7/0 | 13/7/0 |
| E vs C | roc_auc | 8/5/7 | 8/5/7 |
| E vs C | log_loss | 6/8/6 | 6/8/6 |
| E vs C | rmse | 7/9/4 | 7/9/4 |
| F vs E | roc_auc | 8/7/5 | 8/7/5 |
| F vs E | log_loss | 2/14/4 | 2/14/4 |
| F vs E | rmse | 7/12/1 | 7/12/1 |
| H vs C | roc_auc | 8/5/7 | 8/5/7 |
| H vs C | log_loss | 6/8/6 | 6/8/6 |
| H vs C | rmse | 8/10/2 | 8/10/2 |
| H vs A | roc_auc | 18/0/2 | 18/0/2 |
| H vs A | log_loss | 12/5/3 | 12/5/3 |
| H vs A | rmse | 12/8/0 | 12/8/0 |
| I vs H | roc_auc | 5/10/5 | 5/10/5 |
| I vs H | log_loss | 4/13/2 | 4/13/2 |
| I vs H | rmse | 2/12/5 | 2/12/5 |

## Task rule at longer budgets

Practical wins, ties and losses for H against C on the same tasks at both budgets. The restricted set checks the 5% timing condition at both levels.

| Scope | Tasks | 2× | 8× |
| --- | --- | --- | --- |
| Complete | 60 | 24/21/15 | 16/31/13 |
| Within 5% | 60 | 24/21/15 | 16/31/13 |

## Hybrid cost at comparable quality

Median per-task ratios for G divided by D where the scores tie at the practical margin. A value below one means G uses less of that resource. This is a descriptive subset selected by quality.

| Allowance | Ties | Training | 1 row | 100 rows | 1,000 rows | Bytes |
| --- | --- | --- | --- | --- | --- | --- |
| 1× | 36 | 1.00 | 0.72 | 0.73 | 0.71 | 0.61 |
| 2× | 34 | 1.00 | 0.64 | 0.65 | 0.63 | 0.48 |
| 4× | 35 | 1.00 | 0.60 | 0.60 | 0.57 | 0.43 |
| 8× | 32 | 1.00 | 0.57 | 0.55 | 0.53 | 0.38 |
| 15 trials | 43 | 0.87 | 0.69 | 0.68 | 0.66 | 0.56 |
| 30 trials | 47 | 0.88 | 0.62 | 0.62 | 0.59 | 0.44 |
| 60 trials | 38 | 0.90 | 0.58 | 0.57 | 0.57 | 0.44 |

## Cost of repeating a choice

Mean cost per fit if the selected full-budget model is held constant and one selection is shared across the indicated number of uses. Each cell gives seconds / charged trials. These projections assume a stable problem. I instead reduces the final budget in advance.

| Allowance | Cases | 1 | 5 | 10 | 25 | 36 | 50 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1× | 1740 | 4.89 / 279.6 | 1.18 / 69.1 | 0.72 / 42.7 | 0.44 / 27.0 | 0.38 / 23.7 | 0.34 / 21.7 |
| 2× | 1740 | 5.14 / 299.9 | 1.43 / 89.4 | 0.96 / 63.1 | 0.68 / 47.3 | 0.63 / 44.1 | 0.59 / 42.0 |
| 4× | 1740 | 5.63 / 336.0 | 1.92 / 125.4 | 1.46 / 99.1 | 1.18 / 83.3 | 1.12 / 80.1 | 1.09 / 78.0 |
| 8× | 1740 | 6.63 / 418.6 | 2.91 / 208.0 | 2.45 / 181.7 | 2.17 / 165.9 | 2.11 / 162.7 | 2.08 / 160.7 |
| 15 trials | 1740 | 4.95 / 278.2 | 1.23 / 67.6 | 0.77 / 41.3 | 0.49 / 25.5 | 0.44 / 22.3 | 0.40 / 20.3 |
| 30 trials | 1740 | 5.24 / 293.2 | 1.53 / 82.6 | 1.06 / 56.3 | 0.78 / 40.5 | 0.73 / 37.3 | 0.69 / 35.3 |
| 60 trials | 1740 | 5.88 / 323.2 | 2.17 / 112.6 | 1.71 / 86.3 | 1.43 / 70.5 | 1.37 / 67.3 | 1.34 / 65.3 |
