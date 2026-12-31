# Detailed results for all 13 procedures

Each group of three numbers gives **wins / ties / losses** for the method named on the left. A dataset contributes once after the six test scores have been averaged. The practical margin is 0.001 in ROC AUC or 1% of the comparator's loss or error. A dash means the same method is on both sides. The matched-time tables use the pairs that qualified for that comparison. The [main report](REPORT.md) explains the primary hypotheses and timing coverage.

## 15 trials against the three baselines

Seconds are the sum of training costs for the 630 cases. Trials and members are per-fit averages. The last column counts fits that used just one member, including times when the vote itself selected one model.

| Method | vs single | vs original | vs stack | Seconds | Trials | Members | One member |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Best single model | — | 7 / 41 / 57 | 33 / 19 / 53 | 148.2 | 15.00 | 1.00 | 630 |
| Native stacking | 52 / 20 / 33 | 36 / 19 / 50 | — | 390.9 | 15.00 | 2.91 | 0 |
| Original Caruana | 57 / 41 / 7 | — | 50 / 19 / 36 | 240.4 | 15.00 | 5.04 | 34 |
| Accelerated Caruana | 57 / 41 / 7 | 0 / 105 / 0 | 50 / 19 / 36 | 193.7 | 15.00 | 5.04 | 34 |
| Single-model check | 57 / 41 / 7 | 3 / 100 / 2 | 48 / 20 / 37 | 188.8 | 15.00 | 4.67 | 97 |
| Continuous weights | 58 / 41 / 6 | 4 / 101 / 0 | 50 / 20 / 35 | 183.0 | 15.00 | 4.09 | 56 |
| Metric-specific weights | 56 / 42 / 7 | 4 / 98 / 3 | 50 / 20 / 35 | 183.7 | 15.00 | 4.09 | 49 |
| Regularized weights | 59 / 39 / 7 | 3 / 99 / 3 | 50 / 20 / 35 | 193.8 | 15.00 | 4.75 | 37 |
| Repeated validation | 71 / 27 / 7 | 39 / 54 / 12 | 53 / 29 / 23 | 475.4 | 15.00 | 5.64 | 20 |
| Repeated and regularized | 69 / 28 / 8 | 39 / 52 / 14 | 53 / 29 / 23 | 478.7 | 15.00 | 5.53 | 20 |
| Stability check | 70 / 27 / 8 | 41 / 52 / 12 | 53 / 29 / 23 | 478.2 | 15.00 | 5.53 | 20 |
| Full procedure | 69 / 27 / 9 | 40 / 52 / 13 | 53 / 29 / 23 | 476.6 | 15.00 | 5.40 | 43 |
| Equal blend | 61 / 26 / 18 | 45 / 35 / 25 | 51 / 38 / 16 | 444.9 | 15.00 | 7.96 | 0 |

### 15 trials by task type against native stacking

| Method | Binary (32) | Multiclass (50) | Regression (23) |
| --- | --- | --- | --- |
| Best single model | 8 / 1 / 23 | 17 / 11 / 22 | 8 / 7 / 8 |
| Original Caruana | 14 / 2 / 16 | 26 / 11 / 13 | 10 / 6 / 7 |
| Accelerated Caruana | 14 / 2 / 16 | 26 / 11 / 13 | 10 / 6 / 7 |
| Single-model check | 12 / 3 / 17 | 26 / 11 / 13 | 10 / 6 / 7 |
| Continuous weights | 14 / 2 / 16 | 26 / 12 / 12 | 10 / 6 / 7 |
| Metric-specific weights | 14 / 2 / 16 | 26 / 12 / 12 | 10 / 6 / 7 |
| Regularized weights | 14 / 2 / 16 | 26 / 12 / 12 | 10 / 6 / 7 |
| Repeated validation | 14 / 6 / 12 | 30 / 13 / 7 | 9 / 10 / 4 |
| Repeated and regularized | 14 / 6 / 12 | 30 / 13 / 7 | 9 / 10 / 4 |
| Stability check | 14 / 6 / 12 | 30 / 13 / 7 | 9 / 10 / 4 |
| Full procedure | 14 / 6 / 12 | 30 / 13 / 7 | 9 / 10 / 4 |
| Equal blend | 14 / 9 / 9 | 27 / 19 / 4 | 10 / 10 / 3 |

### 15 trials against the immediate comparison method

In the timed comparison the two methods can spend their allowance on different numbers of trials. The 15-trial table is better suited to isolating changes to the selection decision.

| Method | Comparison | All | Binary | Multiclass | Regression |
| --- | --- | --- | --- | --- | --- |
| Accelerated Caruana | Original Caruana | 0 / 105 / 0 | 0 / 32 / 0 | 0 / 50 / 0 | 0 / 23 / 0 |
| Single-model check | Accelerated Caruana | 3 / 100 / 2 | 3 / 27 / 2 | 0 / 50 / 0 | 0 / 23 / 0 |
| Continuous weights | Accelerated Caruana | 4 / 101 / 0 | 0 / 32 / 0 | 3 / 47 / 0 | 1 / 22 / 0 |
| Repeated validation | Accelerated Caruana | 39 / 54 / 12 | 18 / 9 / 5 | 13 / 31 / 6 | 8 / 14 / 1 |
| Metric-specific weights | Continuous weights | 0 / 102 / 3 | 0 / 29 / 3 | 0 / 50 / 0 | 0 / 23 / 0 |
| Regularized weights | Metric-specific weights | 1 / 103 / 1 | 1 / 31 / 0 | 0 / 49 / 1 | 0 / 23 / 0 |
| Repeated and regularized | Regularized weights | 39 / 53 / 13 | 18 / 9 / 5 | 12 / 32 / 6 | 9 / 12 / 2 |
| Repeated and regularized | Repeated validation | 1 / 96 / 8 | 0 / 28 / 4 | 1 / 47 / 2 | 0 / 21 / 2 |
| Stability check | Repeated and regularized | 5 / 100 / 0 | 3 / 29 / 0 | 0 / 50 / 0 | 2 / 21 / 0 |
| Full procedure | Stability check | 0 / 104 / 1 | 0 / 31 / 1 | 0 / 50 / 0 | 0 / 23 / 0 |
| Full procedure | Accelerated Caruana | 40 / 52 / 13 | 17 / 9 / 6 | 14 / 30 / 6 | 9 / 13 / 1 |
| Equal blend | Accelerated Caruana | 45 / 35 / 25 | 19 / 6 / 7 | 18 / 20 / 12 | 8 / 9 / 6 |
| Equal blend | Native stacking | 51 / 38 / 16 | 14 / 9 / 9 | 27 / 19 / 4 | 10 / 10 / 3 |

## Matched time against the three baselines

Seconds are the sum of training costs for the 630 cases. Trials and members are per-fit averages. The last column counts fits that used just one member, including times when the vote itself selected one model.

| Method | vs single | vs original | vs stack | Seconds | Trials | Members | One member |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Best single model | — | 14 / 34 / 57 | 37 / 20 / 48 | 390.6 | 37.47 | 1.00 | 630 |
| Native stacking | 48 / 20 / 37 | 34 / 21 / 50 | — | 390.9 | 15.00 | 2.91 | 0 |
| Original Caruana | 57 / 34 / 14 | — | 50 / 21 / 34 | 391.1 | 23.44 | 5.61 | 30 |
| Accelerated Caruana | 55 / 35 / 15 | 26 / 69 / 10 | 51 / 21 / 33 | 390.6 | 32.30 | 6.13 | 22 |
| Single-model check | 56 / 36 / 13 | 26 / 68 / 11 | 51 / 21 / 33 | 390.7 | 32.39 | 5.94 | 53 |
| Continuous weights | 58 / 35 / 12 | 28 / 64 / 13 | 49 / 22 / 34 | 390.7 | 33.14 | 4.97 | 28 |
| Metric-specific weights | 58 / 35 / 12 | 26 / 65 / 14 | 49 / 22 / 34 | 390.5 | 33.13 | 4.95 | 28 |
| Regularized weights | 56 / 37 / 12 | 24 / 64 / 17 | 52 / 20 / 33 | 390.8 | 32.28 | 5.83 | 24 |
| Repeated validation | 53 / 32 / 20 | 30 / 39 / 36 | 49 / 26 / 30 | 391.0 | 11.75 | 4.83 | 17 |
| Repeated and regularized | 55 / 28 / 22 | 29 / 40 / 36 | 50 / 24 / 31 | 390.6 | 11.65 | 4.79 | 16 |
| Stability check | 53 / 32 / 20 | 27 / 41 / 37 | 48 / 23 / 34 | 391.0 | 11.65 | 4.75 | 17 |
| Full procedure | 54 / 31 / 20 | 27 / 43 / 35 | 48 / 24 / 33 | 390.8 | 11.71 | 4.60 | 44 |
| Equal blend | 54 / 24 / 27 | 34 / 28 / 43 | 47 / 35 / 23 | 391.2 | 11.89 | 7.27 | 0 |

### Matched time by task type against native stacking

| Method | Binary (32) | Multiclass (50) | Regression (23) |
| --- | --- | --- | --- |
| Best single model | 9 / 1 / 22 | 19 / 12 / 19 | 9 / 7 / 7 |
| Original Caruana | 13 / 3 / 16 | 27 / 11 / 12 | 10 / 7 / 6 |
| Accelerated Caruana | 13 / 3 / 16 | 28 / 11 / 11 | 10 / 7 / 6 |
| Single-model check | 14 / 2 / 16 | 28 / 11 / 11 | 9 / 8 / 6 |
| Continuous weights | 13 / 2 / 17 | 27 / 12 / 11 | 9 / 8 / 6 |
| Metric-specific weights | 13 / 2 / 17 | 27 / 12 / 11 | 9 / 8 / 6 |
| Regularized weights | 14 / 2 / 16 | 28 / 11 / 11 | 10 / 7 / 6 |
| Repeated validation | 12 / 5 / 15 | 28 / 11 / 11 | 9 / 10 / 4 |
| Repeated and regularized | 13 / 2 / 17 | 28 / 12 / 10 | 9 / 10 / 4 |
| Stability check | 11 / 2 / 19 | 28 / 11 / 11 | 9 / 10 / 4 |
| Full procedure | 11 / 3 / 18 | 28 / 11 / 11 | 9 / 10 / 4 |
| Equal blend | 11 / 8 / 13 | 26 / 19 / 5 | 10 / 8 / 5 |

### Matched time against the immediate comparison method

In the timed comparison the two methods can spend their allowance on different numbers of trials. The 15-trial table is better suited to isolating changes to the selection decision.

| Method | Comparison | All | Binary | Multiclass | Regression |
| --- | --- | --- | --- | --- | --- |
| Accelerated Caruana | Original Caruana | 26 / 69 / 10 | 12 / 12 / 8 | 12 / 36 / 2 | 2 / 21 / 0 |
| Single-model check | Accelerated Caruana | 6 / 95 / 4 | 4 / 26 / 2 | 2 / 47 / 1 | 0 / 22 / 1 |
| Continuous weights | Accelerated Caruana | 7 / 93 / 5 | 2 / 28 / 2 | 3 / 44 / 3 | 2 / 21 / 0 |
| Repeated validation | Accelerated Caruana | 24 / 42 / 39 | 11 / 5 / 16 | 9 / 25 / 16 | 4 / 12 / 7 |
| Metric-specific weights | Continuous weights | 1 / 99 / 5 | 1 / 26 / 5 | 0 / 50 / 0 | 0 / 23 / 0 |
| Regularized weights | Metric-specific weights | 9 / 89 / 7 | 7 / 23 / 2 | 2 / 45 / 3 | 0 / 21 / 2 |
| Repeated and regularized | Regularized weights | 25 / 46 / 34 | 12 / 10 / 10 | 9 / 23 / 18 | 4 / 13 / 6 |
| Repeated and regularized | Repeated validation | 11 / 81 / 13 | 8 / 18 / 6 | 3 / 42 / 5 | 0 / 21 / 2 |
| Stability check | Repeated and regularized | 6 / 94 / 5 | 2 / 25 / 5 | 2 / 48 / 0 | 2 / 21 / 0 |
| Full procedure | Stability check | 6 / 97 / 2 | 5 / 25 / 2 | 1 / 49 / 0 | 0 / 23 / 0 |
| Full procedure | Accelerated Caruana | 24 / 42 / 39 | 12 / 6 / 14 | 7 / 25 / 18 | 5 / 11 / 7 |
| Equal blend | Accelerated Caruana | 33 / 29 / 43 | 16 / 2 / 14 | 12 / 18 / 20 | 5 / 9 / 9 |
| Equal blend | Native stacking | 47 / 35 / 23 | 11 / 8 / 13 | 26 / 19 / 5 | 10 / 8 / 5 |

## Sensitivity to the random seed

Each seed uses both outer folds. A reversal means that at least one seed recorded a practical win and another recorded a practical loss on the same dataset. Seed-specific time totals were not matched separately.

| Budget | Full procedure vs | Seed 42 | Seed 137 | Seed 2026 | Reversals |
| --- | --- | --- | --- | --- | --- |
| 15 trials | Best single model | 57 / 30 / 18 | 62 / 29 / 14 | 65 / 30 / 10 | 29 |
| 15 trials | Original Caruana | 36 / 44 / 25 | 32 / 55 / 18 | 48 / 46 / 11 | 30 |
| 15 trials | Native stacking | 57 / 23 / 25 | 55 / 24 / 26 | 51 / 22 / 32 | 20 |
| Matched time | Best single model | 48 / 28 / 29 | 53 / 26 / 26 | 56 / 21 / 28 | 36 |
| Matched time | Original Caruana | 34 / 39 / 32 | 34 / 33 / 38 | 31 / 39 / 35 | 35 |
| Matched time | Native stacking | 50 / 25 / 30 | 49 / 24 / 32 | 49 / 24 / 32 | 24 |
