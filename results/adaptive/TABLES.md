# Adaptive validation results

Read the [main report](REPORT.md) for the selection rules, conclusions and limitations. The [interactive explorer](explore.html) compares any pair on individual datasets.

## 15 trials

Each column represents a new method. The row names the method it is tested against. Each cell counts **wins / ties / losses for the column method**. A dash means the same procedure appears on both sides. A practical win requires an AUC gain above 0.001 or a reduction of more than 1% in log loss or RMSE relative to the row method. Changing the denominator can move a close result across the threshold.

### All 105 datasets

| Comparator | Adaptive | Ignore cost | Uniform | Fixed 5 | Same size |
| --- | --- | --- | --- | --- | --- |
| Best single model | 72 / 25 / 8 | 70 / 26 / 9 | 71 / 26 / 8 | 67 / 32 / 6 | 66 / 27 / 12 |
| Native stacking | 50 / 28 / 27 | 51 / 26 / 28 | 50 / 27 / 28 | 49 / 26 / 30 | 49 / 28 / 28 |
| Original Caruana | 34 / 57 / 14 | 37 / 54 / 14 | 32 / 57 / 16 | 31 / 58 / 16 | 31 / 57 / 17 |
| Accelerated Caruana | 34 / 57 / 14 | 37 / 54 / 14 | 32 / 57 / 16 | 31 / 58 / 16 | 31 / 57 / 17 |
| Single-model check | 37 / 54 / 14 | 39 / 52 / 14 | 36 / 52 / 17 | 32 / 56 / 17 | 33 / 54 / 18 |
| Continuous weights | 33 / 57 / 15 | 36 / 54 / 15 | 30 / 58 / 17 | 29 / 57 / 19 | 33 / 51 / 21 |
| Metric-specific weights | 34 / 58 / 13 | 36 / 56 / 13 | 31 / 59 / 15 | 30 / 58 / 17 | 34 / 52 / 19 |
| Regularized weights | 34 / 57 / 14 | 35 / 56 / 14 | 31 / 58 / 16 | 29 / 59 / 17 | 31 / 56 / 18 |
| Repeated validation | 12 / 68 / 25 | 12 / 69 / 24 | 12 / 68 / 25 | 11 / 60 / 34 | 7 / 71 / 27 |
| Repeated and regularized | 14 / 65 / 26 | 14 / 65 / 26 | 16 / 63 / 26 | 12 / 61 / 32 | 9 / 70 / 26 |
| Stability check | 13 / 66 / 26 | 14 / 66 / 25 | 15 / 65 / 25 | 12 / 61 / 32 | 7 / 71 / 27 |
| Full procedure | 14 / 67 / 24 | 15 / 67 / 23 | 16 / 66 / 23 | 14 / 61 / 30 | 8 / 71 / 26 |
| Equal blend | 34 / 36 / 35 | 31 / 40 / 34 | 32 / 38 / 35 | 28 / 40 / 37 | 31 / 43 / 31 |
| Top 3 | 35 / 59 / 11 | 35 / 58 / 12 | 38 / 56 / 11 | 27 / 60 / 18 | 30 / 62 / 13 |
| Top 5 | 26 / 60 / 19 | 24 / 62 / 19 | 27 / 63 / 15 | 21 / 63 / 21 | 21 / 68 / 16 |
| Top 8 | 17 / 66 / 22 | 17 / 67 / 21 | 19 / 63 / 23 | 14 / 63 / 28 | 9 / 72 / 24 |
| Vote 5 | 19 / 71 / 15 | 18 / 70 / 17 | 19 / 72 / 14 | 14 / 69 / 22 | 12 / 76 / 17 |
| Screen 5 | 39 / 52 / 14 | 39 / 51 / 15 | 39 / 54 / 12 | 35 / 55 / 15 | 37 / 50 / 18 |
| Adaptive | — | 2 / 99 / 4 | 8 / 90 / 7 | 11 / 76 / 18 | 17 / 73 / 15 |
| Ignore cost | 4 / 99 / 2 | — | 9 / 89 / 7 | 11 / 77 / 17 | 16 / 75 / 14 |
| Uniform | 7 / 90 / 8 | 7 / 89 / 9 | — | 10 / 73 / 22 | 15 / 75 / 15 |
| Fixed 5 | 18 / 76 / 11 | 17 / 77 / 11 | 21 / 74 / 10 | — | 20 / 71 / 14 |
| Same size | 15 / 73 / 17 | 14 / 75 / 16 | 15 / 75 / 15 | 14 / 71 / 20 | — |

### 32 binary tasks

| Comparator | Adaptive | Ignore cost | Uniform | Fixed 5 | Same size |
| --- | --- | --- | --- | --- | --- |
| Best single model | 25 / 2 / 5 | 24 / 2 / 6 | 25 / 2 / 5 | 26 / 2 / 4 | 24 / 2 / 6 |
| Native stacking | 13 / 4 / 15 | 14 / 3 / 15 | 13 / 4 / 15 | 14 / 2 / 16 | 13 / 3 / 16 |
| Original Caruana | 11 / 12 / 9 | 14 / 9 / 9 | 10 / 11 / 11 | 8 / 13 / 11 | 13 / 9 / 10 |
| Accelerated Caruana | 11 / 12 / 9 | 14 / 9 / 9 | 10 / 11 / 11 | 8 / 13 / 11 | 13 / 9 / 10 |
| Single-model check | 13 / 9 / 10 | 15 / 7 / 10 | 12 / 8 / 12 | 8 / 12 / 12 | 12 / 9 / 11 |
| Continuous weights | 11 / 11 / 10 | 14 / 8 / 10 | 10 / 10 / 12 | 8 / 12 / 12 | 13 / 8 / 11 |
| Metric-specific weights | 12 / 12 / 8 | 14 / 10 / 8 | 11 / 11 / 10 | 9 / 13 / 10 | 14 / 9 / 9 |
| Regularized weights | 11 / 12 / 9 | 13 / 10 / 9 | 10 / 11 / 11 | 8 / 13 / 11 | 13 / 9 / 10 |
| Repeated validation | 7 / 9 / 16 | 7 / 9 / 16 | 8 / 9 / 15 | 4 / 8 / 20 | 6 / 12 / 14 |
| Repeated and regularized | 7 / 9 / 16 | 7 / 9 / 16 | 8 / 9 / 15 | 4 / 8 / 20 | 7 / 12 / 13 |
| Stability check | 7 / 9 / 16 | 7 / 9 / 16 | 8 / 9 / 15 | 4 / 8 / 20 | 6 / 12 / 14 |
| Full procedure | 8 / 10 / 14 | 8 / 10 / 14 | 9 / 10 / 13 | 6 / 8 / 18 | 7 / 12 / 13 |
| Equal blend | 10 / 5 / 17 | 7 / 10 / 15 | 11 / 5 / 16 | 6 / 8 / 18 | 10 / 8 / 14 |
| Top 3 | 14 / 12 / 6 | 14 / 11 / 7 | 15 / 11 / 6 | 13 / 8 / 11 | 15 / 10 / 7 |
| Top 5 | 12 / 8 / 12 | 11 / 10 / 11 | 10 / 14 / 8 | 9 / 10 / 13 | 12 / 10 / 10 |
| Top 8 | 7 / 10 / 15 | 7 / 11 / 14 | 7 / 10 / 15 | 5 / 9 / 18 | 4 / 12 / 16 |
| Vote 5 | 10 / 14 / 8 | 10 / 12 / 10 | 10 / 15 / 7 | 9 / 11 / 12 | 12 / 10 / 10 |
| Screen 5 | 15 / 9 / 8 | 16 / 7 / 9 | 15 / 11 / 6 | 11 / 12 / 9 | 15 / 7 / 10 |
| Adaptive | — | 2 / 26 / 4 | 7 / 20 / 5 | 8 / 11 / 13 | 13 / 11 / 8 |
| Ignore cost | 4 / 26 / 2 | — | 7 / 20 / 5 | 8 / 12 / 12 | 12 / 13 / 7 |
| Uniform | 5 / 20 / 7 | 5 / 20 / 7 | — | 6 / 12 / 14 | 11 / 15 / 6 |
| Fixed 5 | 13 / 11 / 8 | 12 / 12 / 8 | 14 / 12 / 6 | — | 13 / 12 / 7 |
| Same size | 8 / 11 / 13 | 7 / 13 / 12 | 6 / 15 / 11 | 7 / 12 / 13 | — |

### 50 multiclass tasks

| Comparator | Adaptive | Ignore cost | Uniform | Fixed 5 | Same size |
| --- | --- | --- | --- | --- | --- |
| Best single model | 35 / 12 / 3 | 34 / 13 / 3 | 34 / 13 / 3 | 29 / 19 / 2 | 32 / 14 / 4 |
| Native stacking | 28 / 14 / 8 | 27 / 14 / 9 | 27 / 14 / 9 | 26 / 14 / 10 | 27 / 15 / 8 |
| Original Caruana | 14 / 32 / 4 | 14 / 32 / 4 | 15 / 31 / 4 | 14 / 31 / 5 | 12 / 33 / 5 |
| Accelerated Caruana | 14 / 32 / 4 | 14 / 32 / 4 | 15 / 31 / 4 | 14 / 31 / 5 | 12 / 33 / 5 |
| Single-model check | 15 / 31 / 4 | 15 / 31 / 4 | 16 / 30 / 4 | 15 / 30 / 5 | 13 / 32 / 5 |
| Continuous weights | 13 / 32 / 5 | 13 / 32 / 5 | 13 / 32 / 5 | 13 / 30 / 7 | 13 / 30 / 7 |
| Metric-specific weights | 13 / 32 / 5 | 13 / 32 / 5 | 13 / 32 / 5 | 13 / 30 / 7 | 13 / 30 / 7 |
| Regularized weights | 14 / 31 / 5 | 13 / 32 / 5 | 14 / 31 / 5 | 13 / 31 / 6 | 12 / 32 / 6 |
| Repeated validation | 2 / 39 / 9 | 2 / 40 / 8 | 2 / 38 / 10 | 3 / 34 / 13 | 1 / 37 / 12 |
| Repeated and regularized | 3 / 37 / 10 | 3 / 37 / 10 | 6 / 33 / 11 | 4 / 35 / 11 | 1 / 37 / 12 |
| Stability check | 2 / 38 / 10 | 3 / 38 / 9 | 4 / 36 / 10 | 4 / 35 / 11 | 1 / 37 / 12 |
| Full procedure | 2 / 38 / 10 | 3 / 38 / 9 | 4 / 36 / 10 | 4 / 35 / 11 | 1 / 37 / 12 |
| Equal blend | 18 / 20 / 12 | 18 / 19 / 13 | 15 / 22 / 13 | 16 / 21 / 13 | 16 / 23 / 11 |
| Top 3 | 16 / 31 / 3 | 16 / 31 / 3 | 18 / 29 / 3 | 10 / 35 / 5 | 11 / 35 / 4 |
| Top 5 | 9 / 36 / 5 | 8 / 36 / 6 | 12 / 33 / 5 | 7 / 38 / 5 | 5 / 41 / 4 |
| Top 8 | 7 / 37 / 6 | 7 / 37 / 6 | 9 / 34 / 7 | 6 / 35 / 9 | 4 / 38 / 8 |
| Vote 5 | 8 / 35 / 7 | 7 / 36 / 7 | 8 / 35 / 7 | 4 / 38 / 8 | 0 / 45 / 5 |
| Screen 5 | 14 / 31 / 5 | 13 / 32 / 5 | 14 / 31 / 5 | 15 / 30 / 5 | 14 / 30 / 6 |
| Adaptive | — | 0 / 50 / 0 | 1 / 48 / 1 | 3 / 43 / 4 | 3 / 42 / 5 |
| Ignore cost | 0 / 50 / 0 | — | 2 / 47 / 1 | 3 / 43 / 4 | 3 / 42 / 5 |
| Uniform | 1 / 48 / 1 | 1 / 47 / 2 | — | 3 / 40 / 7 | 3 / 40 / 7 |
| Fixed 5 | 4 / 43 / 3 | 4 / 43 / 3 | 6 / 41 / 3 | — | 6 / 40 / 4 |
| Same size | 5 / 42 / 3 | 5 / 42 / 3 | 7 / 40 / 3 | 4 / 40 / 6 | — |

### 23 regression tasks

| Comparator | Adaptive | Ignore cost | Uniform | Fixed 5 | Same size |
| --- | --- | --- | --- | --- | --- |
| Best single model | 12 / 11 / 0 | 12 / 11 / 0 | 12 / 11 / 0 | 12 / 11 / 0 | 10 / 11 / 2 |
| Native stacking | 9 / 10 / 4 | 10 / 9 / 4 | 10 / 9 / 4 | 9 / 10 / 4 | 9 / 10 / 4 |
| Original Caruana | 9 / 13 / 1 | 9 / 13 / 1 | 7 / 15 / 1 | 9 / 14 / 0 | 6 / 15 / 2 |
| Accelerated Caruana | 9 / 13 / 1 | 9 / 13 / 1 | 7 / 15 / 1 | 9 / 14 / 0 | 6 / 15 / 2 |
| Single-model check | 9 / 14 / 0 | 9 / 14 / 0 | 8 / 14 / 1 | 9 / 14 / 0 | 8 / 13 / 2 |
| Continuous weights | 9 / 14 / 0 | 9 / 14 / 0 | 7 / 16 / 0 | 8 / 15 / 0 | 7 / 13 / 3 |
| Metric-specific weights | 9 / 14 / 0 | 9 / 14 / 0 | 7 / 16 / 0 | 8 / 15 / 0 | 7 / 13 / 3 |
| Regularized weights | 9 / 14 / 0 | 9 / 14 / 0 | 7 / 16 / 0 | 8 / 15 / 0 | 6 / 15 / 2 |
| Repeated validation | 3 / 20 / 0 | 3 / 20 / 0 | 2 / 21 / 0 | 4 / 18 / 1 | 0 / 22 / 1 |
| Repeated and regularized | 4 / 19 / 0 | 4 / 19 / 0 | 2 / 21 / 0 | 4 / 18 / 1 | 1 / 21 / 1 |
| Stability check | 4 / 19 / 0 | 4 / 19 / 0 | 3 / 20 / 0 | 4 / 18 / 1 | 0 / 22 / 1 |
| Full procedure | 4 / 19 / 0 | 4 / 19 / 0 | 3 / 20 / 0 | 4 / 18 / 1 | 0 / 22 / 1 |
| Equal blend | 6 / 11 / 6 | 6 / 11 / 6 | 6 / 11 / 6 | 6 / 11 / 6 | 5 / 12 / 6 |
| Top 3 | 5 / 16 / 2 | 5 / 16 / 2 | 5 / 16 / 2 | 4 / 17 / 2 | 4 / 17 / 2 |
| Top 5 | 5 / 16 / 2 | 5 / 16 / 2 | 5 / 16 / 2 | 5 / 15 / 3 | 4 / 17 / 2 |
| Top 8 | 3 / 19 / 1 | 3 / 19 / 1 | 3 / 19 / 1 | 3 / 19 / 1 | 1 / 22 / 0 |
| Vote 5 | 1 / 22 / 0 | 1 / 22 / 0 | 1 / 22 / 0 | 1 / 20 / 2 | 0 / 21 / 2 |
| Screen 5 | 10 / 12 / 1 | 10 / 12 / 1 | 10 / 12 / 1 | 9 / 13 / 1 | 8 / 13 / 2 |
| Adaptive | — | 0 / 23 / 0 | 0 / 22 / 1 | 0 / 22 / 1 | 1 / 20 / 2 |
| Ignore cost | 0 / 23 / 0 | — | 0 / 22 / 1 | 0 / 22 / 1 | 1 / 20 / 2 |
| Uniform | 1 / 22 / 0 | 1 / 22 / 0 | — | 1 / 21 / 1 | 1 / 20 / 2 |
| Fixed 5 | 1 / 22 / 0 | 1 / 22 / 0 | 1 / 21 / 1 | — | 1 / 19 / 3 |
| Same size | 2 / 20 / 1 | 2 / 20 / 1 | 2 / 20 / 1 | 3 / 19 / 1 | — |

### Training costs

Each method has 630 cases. Durations are summed seconds. Trials and final model counts are per-fit means. Selection includes screening. Each column is rounded separately.

| Method | Total | Search | Extra validation | Selection | Final training | Trials | Members |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Best single model | 148.20 | 138.67 | 0.00 | 0.02 | 9.51 | 15.00 | 1.00 |
| Native stacking | 390.90 | 139.46 | 0.00 | 0.00 | 251.44 | 15.00 | 2.91 |
| Original Caruana | 240.45 | 138.67 | 0.00 | 52.83 | 48.95 | 15.00 | 5.04 |
| Accelerated Caruana | 193.73 | 138.67 | 0.00 | 6.11 | 48.95 | 15.00 | 5.04 |
| Single-model check | 188.78 | 138.67 | 0.00 | 6.00 | 44.12 | 15.00 | 4.67 |
| Continuous weights | 183.03 | 138.67 | 0.00 | 7.05 | 37.31 | 15.00 | 4.09 |
| Metric-specific weights | 183.69 | 138.67 | 0.00 | 7.23 | 37.79 | 15.00 | 4.09 |
| Regularized weights | 193.81 | 138.67 | 0.00 | 7.46 | 47.69 | 15.00 | 4.75 |
| Repeated validation | 475.38 | 138.67 | 268.12 | 16.72 | 51.87 | 15.00 | 5.64 |
| Repeated and regularized | 478.74 | 138.67 | 268.12 | 19.35 | 52.60 | 15.00 | 5.53 |
| Stability check | 478.22 | 138.67 | 268.12 | 19.47 | 51.95 | 15.00 | 5.53 |
| Full procedure | 476.58 | 138.67 | 268.12 | 19.27 | 50.52 | 15.00 | 5.40 |
| Equal blend | 444.92 | 138.67 | 0.00 | 5.86 | 300.40 | 15.00 | 7.96 |
| Top 3 | 257.37 | 138.67 | 76.76 | 14.80 | 27.14 | 15.00 | 2.77 |
| Top 5 | 308.15 | 138.67 | 114.08 | 14.34 | 41.07 | 15.00 | 4.20 |
| Top 8 | 368.61 | 138.67 | 168.51 | 15.12 | 46.31 | 15.00 | 4.94 |
| Vote 5 | 314.53 | 138.67 | 113.67 | 20.67 | 41.52 | 15.00 | 4.26 |
| Screen 5 | 184.45 | 138.67 | 0.00 | 5.05 | 40.74 | 15.00 | 4.14 |
| Adaptive | 341.97 | 138.67 | 140.98 | 21.88 | 40.44 | 15.00 | 4.32 |
| Ignore cost | 345.27 | 138.67 | 143.36 | 21.81 | 41.44 | 15.00 | 4.31 |
| Uniform | 346.11 | 138.67 | 144.17 | 21.81 | 41.47 | 15.00 | 4.42 |
| Fixed 5 | 292.40 | 138.67 | 99.87 | 21.23 | 32.64 | 15.00 | 3.77 |
| Same size | 365.50 | 138.67 | 157.68 | 21.84 | 47.31 | 15.00 | 4.76 |

## Matched time

Each column represents a new method. The row names the method it is tested against. Each cell counts **wins / ties / losses for the column method**. A dash means the same procedure appears on both sides. A practical win requires an AUC gain above 0.001 or a reduction of more than 1% in log loss or RMSE relative to the row method. Changing the denominator can move a close result across the threshold.

### All 105 datasets

| Comparator | Adaptive | Ignore cost | Uniform | Fixed 5 | Same size |
| --- | --- | --- | --- | --- | --- |
| Best single model | 63 / 26 / 16 | 65 / 27 / 13 | 62 / 28 / 15 | 61 / 28 / 16 | 59 / 28 / 18 |
| Native stacking | 50 / 25 / 30 | 51 / 24 / 30 | 50 / 26 / 29 | 48 / 25 / 32 | 49 / 26 / 30 |
| Original Caruana | 31 / 53 / 21 | 30 / 51 / 24 | 33 / 48 / 24 | 28 / 56 / 21 | 27 / 53 / 25 |
| Accelerated Caruana | 26 / 46 / 33 | 28 / 45 / 32 | 25 / 47 / 33 | 22 / 56 / 27 | 25 / 45 / 35 |
| Single-model check | 26 / 46 / 33 | 28 / 44 / 33 | 25 / 48 / 32 | 24 / 53 / 28 | 25 / 44 / 36 |
| Continuous weights | 29 / 43 / 33 | 30 / 43 / 32 | 28 / 47 / 30 | 24 / 53 / 28 | 28 / 43 / 34 |
| Metric-specific weights | 30 / 43 / 32 | 29 / 44 / 32 | 28 / 48 / 29 | 25 / 53 / 27 | 28 / 44 / 33 |
| Regularized weights | 29 / 44 / 32 | 28 / 45 / 32 | 29 / 45 / 31 | 23 / 53 / 29 | 27 / 44 / 34 |
| Repeated validation | 35 / 50 / 20 | 32 / 54 / 19 | 38 / 52 / 15 | 35 / 45 / 25 | 28 / 55 / 22 |
| Repeated and regularized | 40 / 48 / 17 | 37 / 50 / 18 | 38 / 52 / 15 | 38 / 46 / 21 | 31 / 54 / 20 |
| Stability check | 39 / 50 / 16 | 35 / 52 / 18 | 40 / 50 / 15 | 37 / 46 / 22 | 32 / 51 / 22 |
| Full procedure | 38 / 50 / 17 | 35 / 51 / 19 | 41 / 50 / 14 | 37 / 47 / 21 | 30 / 53 / 22 |
| Equal blend | 45 / 36 / 24 | 42 / 36 / 27 | 44 / 34 / 27 | 44 / 27 / 34 | 45 / 30 / 30 |
| Top 3 | 37 / 51 / 17 | 35 / 50 / 20 | 38 / 52 / 15 | 32 / 52 / 21 | 33 / 49 / 23 |
| Top 5 | 37 / 46 / 22 | 32 / 47 / 26 | 36 / 49 / 20 | 29 / 59 / 17 | 27 / 53 / 25 |
| Top 8 | 37 / 54 / 14 | 39 / 49 / 17 | 39 / 53 / 13 | 34 / 51 / 20 | 28 / 59 / 18 |
| Vote 5 | 28 / 55 / 22 | 25 / 56 / 24 | 29 / 56 / 20 | 26 / 58 / 21 | 21 / 58 / 26 |
| Screen 5 | 36 / 44 / 25 | 35 / 45 / 25 | 34 / 49 / 22 | 32 / 48 / 25 | 34 / 42 / 29 |
| Adaptive | — | 11 / 79 / 15 | 12 / 81 / 12 | 23 / 58 / 24 | 15 / 59 / 31 |
| Ignore cost | 15 / 79 / 11 | — | 24 / 66 / 15 | 24 / 57 / 24 | 16 / 62 / 27 |
| Uniform | 12 / 81 / 12 | 15 / 66 / 24 | — | 22 / 60 / 23 | 17 / 56 / 32 |
| Fixed 5 | 24 / 58 / 23 | 24 / 57 / 24 | 23 / 60 / 22 | — | 17 / 57 / 31 |
| Same size | 31 / 59 / 15 | 27 / 62 / 16 | 32 / 56 / 17 | 31 / 57 / 17 | — |

### 32 binary tasks

| Comparator | Adaptive | Ignore cost | Uniform | Fixed 5 | Same size |
| --- | --- | --- | --- | --- | --- |
| Best single model | 24 / 2 / 6 | 23 / 5 / 4 | 23 / 3 / 6 | 24 / 2 / 6 | 23 / 3 / 6 |
| Native stacking | 13 / 2 / 17 | 12 / 3 / 17 | 12 / 3 / 17 | 11 / 5 / 16 | 11 / 4 / 17 |
| Original Caruana | 15 / 7 / 10 | 14 / 6 / 12 | 16 / 6 / 10 | 12 / 10 / 10 | 14 / 7 / 11 |
| Accelerated Caruana | 12 / 4 / 16 | 13 / 5 / 14 | 11 / 6 / 15 | 10 / 11 / 11 | 14 / 2 / 16 |
| Single-model check | 12 / 4 / 16 | 13 / 4 / 15 | 11 / 7 / 14 | 11 / 9 / 12 | 14 / 2 / 16 |
| Continuous weights | 13 / 4 / 15 | 14 / 4 / 14 | 12 / 6 / 14 | 11 / 10 / 11 | 14 / 4 / 14 |
| Metric-specific weights | 14 / 4 / 14 | 13 / 5 / 14 | 12 / 7 / 13 | 12 / 10 / 10 | 14 / 5 / 13 |
| Regularized weights | 14 / 4 / 14 | 13 / 5 / 14 | 12 / 6 / 14 | 11 / 9 / 12 | 13 / 4 / 15 |
| Repeated validation | 11 / 7 / 14 | 9 / 11 / 12 | 13 / 8 / 11 | 11 / 10 / 11 | 8 / 10 / 14 |
| Repeated and regularized | 13 / 7 / 12 | 12 / 8 / 12 | 11 / 9 / 12 | 12 / 9 / 11 | 9 / 8 / 15 |
| Stability check | 13 / 9 / 10 | 12 / 10 / 10 | 13 / 8 / 11 | 13 / 9 / 10 | 10 / 8 / 14 |
| Full procedure | 12 / 8 / 12 | 11 / 9 / 12 | 14 / 8 / 10 | 13 / 10 / 9 | 8 / 9 / 15 |
| Equal blend | 14 / 7 / 11 | 12 / 6 / 14 | 14 / 4 / 14 | 15 / 3 / 14 | 13 / 3 / 16 |
| Top 3 | 17 / 9 / 6 | 17 / 7 / 8 | 19 / 6 / 7 | 17 / 6 / 9 | 15 / 8 / 9 |
| Top 5 | 14 / 5 / 13 | 12 / 6 / 14 | 14 / 7 / 11 | 14 / 11 / 7 | 10 / 6 / 16 |
| Top 8 | 14 / 8 / 10 | 16 / 5 / 11 | 16 / 8 / 8 | 14 / 10 / 8 | 13 / 9 / 10 |
| Vote 5 | 11 / 10 / 11 | 12 / 8 / 12 | 11 / 9 / 12 | 13 / 8 / 11 | 9 / 8 / 15 |
| Screen 5 | 15 / 4 / 13 | 15 / 4 / 13 | 12 / 9 / 11 | 14 / 6 / 12 | 14 / 4 / 14 |
| Adaptive | — | 8 / 13 / 11 | 6 / 17 / 9 | 14 / 8 / 10 | 9 / 9 / 14 |
| Ignore cost | 11 / 13 / 8 | — | 12 / 10 / 10 | 16 / 6 / 10 | 9 / 9 / 14 |
| Uniform | 9 / 17 / 6 | 10 / 10 / 12 | — | 14 / 10 / 8 | 10 / 7 / 15 |
| Fixed 5 | 10 / 8 / 14 | 10 / 6 / 16 | 8 / 10 / 14 | — | 7 / 6 / 19 |
| Same size | 14 / 9 / 9 | 14 / 9 / 9 | 15 / 7 / 10 | 19 / 6 / 7 | — |

### 50 multiclass tasks

| Comparator | Adaptive | Ignore cost | Uniform | Fixed 5 | Same size |
| --- | --- | --- | --- | --- | --- |
| Best single model | 29 / 12 / 9 | 31 / 11 / 8 | 29 / 13 / 8 | 27 / 14 / 9 | 28 / 12 / 10 |
| Native stacking | 29 / 13 / 8 | 30 / 12 / 8 | 30 / 12 / 8 | 29 / 11 / 10 | 29 / 12 / 9 |
| Original Caruana | 13 / 30 / 7 | 13 / 30 / 7 | 12 / 30 / 8 | 13 / 31 / 6 | 9 / 33 / 8 |
| Accelerated Caruana | 10 / 28 / 12 | 10 / 28 / 12 | 9 / 29 / 12 | 8 / 31 / 11 | 6 / 31 / 13 |
| Single-model check | 10 / 28 / 12 | 10 / 28 / 12 | 9 / 29 / 12 | 9 / 30 / 11 | 6 / 30 / 14 |
| Continuous weights | 11 / 27 / 12 | 11 / 27 / 12 | 10 / 29 / 11 | 9 / 29 / 12 | 8 / 27 / 15 |
| Metric-specific weights | 11 / 27 / 12 | 11 / 27 / 12 | 10 / 29 / 11 | 9 / 29 / 12 | 8 / 27 / 15 |
| Regularized weights | 10 / 28 / 12 | 10 / 28 / 12 | 10 / 28 / 12 | 8 / 30 / 12 | 7 / 29 / 14 |
| Repeated validation | 18 / 29 / 3 | 17 / 29 / 4 | 19 / 28 / 3 | 18 / 22 / 10 | 14 / 31 / 5 |
| Repeated and regularized | 19 / 28 / 3 | 18 / 28 / 4 | 20 / 28 / 2 | 19 / 24 / 7 | 16 / 29 / 5 |
| Stability check | 19 / 28 / 3 | 18 / 27 / 5 | 21 / 26 / 3 | 18 / 24 / 8 | 16 / 29 / 5 |
| Full procedure | 19 / 29 / 2 | 18 / 28 / 4 | 20 / 27 / 3 | 18 / 24 / 8 | 16 / 29 / 5 |
| Equal blend | 23 / 18 / 9 | 22 / 20 / 8 | 23 / 18 / 9 | 21 / 16 / 13 | 21 / 19 / 10 |
| Top 3 | 17 / 24 / 9 | 16 / 25 / 9 | 16 / 27 / 7 | 11 / 30 / 9 | 12 / 28 / 10 |
| Top 5 | 20 / 24 / 6 | 17 / 26 / 7 | 19 / 24 / 7 | 11 / 33 / 6 | 13 / 32 / 5 |
| Top 8 | 16 / 32 / 2 | 17 / 29 / 4 | 17 / 30 / 3 | 14 / 28 / 8 | 9 / 33 / 8 |
| Vote 5 | 15 / 28 / 7 | 12 / 30 / 8 | 16 / 29 / 5 | 9 / 35 / 6 | 9 / 34 / 7 |
| Screen 5 | 16 / 25 / 9 | 16 / 25 / 9 | 15 / 27 / 8 | 13 / 27 / 10 | 13 / 26 / 11 |
| Adaptive | — | 2 / 44 / 4 | 5 / 43 / 2 | 8 / 31 / 11 | 2 / 36 / 12 |
| Ignore cost | 4 / 44 / 2 | — | 10 / 37 / 3 | 8 / 30 / 12 | 3 / 39 / 8 |
| Uniform | 2 / 43 / 5 | 3 / 37 / 10 | — | 6 / 33 / 11 | 3 / 35 / 12 |
| Fixed 5 | 11 / 31 / 8 | 12 / 30 / 8 | 11 / 33 / 6 | — | 6 / 34 / 10 |
| Same size | 12 / 36 / 2 | 8 / 39 / 3 | 12 / 35 / 3 | 10 / 34 / 6 | — |

### 23 regression tasks

| Comparator | Adaptive | Ignore cost | Uniform | Fixed 5 | Same size |
| --- | --- | --- | --- | --- | --- |
| Best single model | 10 / 12 / 1 | 11 / 11 / 1 | 10 / 12 / 1 | 10 / 12 / 1 | 8 / 13 / 2 |
| Native stacking | 8 / 10 / 5 | 9 / 9 / 5 | 8 / 11 / 4 | 8 / 9 / 6 | 9 / 10 / 4 |
| Original Caruana | 3 / 16 / 4 | 3 / 15 / 5 | 5 / 12 / 6 | 3 / 15 / 5 | 4 / 13 / 6 |
| Accelerated Caruana | 4 / 14 / 5 | 5 / 12 / 6 | 5 / 12 / 6 | 4 / 14 / 5 | 5 / 12 / 6 |
| Single-model check | 4 / 14 / 5 | 5 / 12 / 6 | 5 / 12 / 6 | 4 / 14 / 5 | 5 / 12 / 6 |
| Continuous weights | 5 / 12 / 6 | 5 / 12 / 6 | 6 / 12 / 5 | 4 / 14 / 5 | 6 / 12 / 5 |
| Metric-specific weights | 5 / 12 / 6 | 5 / 12 / 6 | 6 / 12 / 5 | 4 / 14 / 5 | 6 / 12 / 5 |
| Regularized weights | 5 / 12 / 6 | 5 / 12 / 6 | 7 / 11 / 5 | 4 / 14 / 5 | 7 / 11 / 5 |
| Repeated validation | 6 / 14 / 3 | 6 / 14 / 3 | 6 / 16 / 1 | 6 / 13 / 4 | 6 / 14 / 3 |
| Repeated and regularized | 8 / 13 / 2 | 7 / 14 / 2 | 7 / 15 / 1 | 7 / 13 / 3 | 6 / 17 / 0 |
| Stability check | 7 / 13 / 3 | 5 / 15 / 3 | 6 / 16 / 1 | 6 / 13 / 4 | 6 / 14 / 3 |
| Full procedure | 7 / 13 / 3 | 6 / 14 / 3 | 7 / 15 / 1 | 6 / 13 / 4 | 6 / 15 / 2 |
| Equal blend | 8 / 11 / 4 | 8 / 10 / 5 | 7 / 12 / 4 | 8 / 8 / 7 | 11 / 8 / 4 |
| Top 3 | 3 / 18 / 2 | 2 / 18 / 3 | 3 / 19 / 1 | 4 / 16 / 3 | 6 / 13 / 4 |
| Top 5 | 3 / 17 / 3 | 3 / 15 / 5 | 3 / 18 / 2 | 4 / 15 / 4 | 4 / 15 / 4 |
| Top 8 | 7 / 14 / 2 | 6 / 15 / 2 | 6 / 15 / 2 | 6 / 13 / 4 | 6 / 17 / 0 |
| Vote 5 | 2 / 17 / 4 | 1 / 18 / 4 | 2 / 18 / 3 | 4 / 15 / 4 | 3 / 16 / 4 |
| Screen 5 | 5 / 15 / 3 | 4 / 16 / 3 | 7 / 13 / 3 | 5 / 15 / 3 | 7 / 12 / 4 |
| Adaptive | — | 1 / 22 / 0 | 1 / 21 / 1 | 1 / 19 / 3 | 4 / 14 / 5 |
| Ignore cost | 0 / 22 / 1 | — | 2 / 19 / 2 | 0 / 21 / 2 | 4 / 14 / 5 |
| Uniform | 1 / 21 / 1 | 2 / 19 / 2 | — | 2 / 17 / 4 | 4 / 14 / 5 |
| Fixed 5 | 3 / 19 / 1 | 2 / 21 / 0 | 4 / 17 / 2 | — | 4 / 17 / 2 |
| Same size | 5 / 14 / 4 | 5 / 14 / 4 | 5 / 14 / 4 | 2 / 17 / 4 | — |

### Training costs

Each method has 630 cases. Durations are summed seconds. Trials and final model counts are per-fit means. Selection includes screening. Each column is rounded separately.

| Method | Total | Search | Extra validation | Selection | Final training | Trials | Members |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Best single model | 390.59 | 380.29 | 0.00 | 0.02 | 10.28 | 37.47 | 1.00 |
| Native stacking | 390.90 | 139.46 | 0.00 | 0.00 | 251.44 | 15.00 | 2.91 |
| Original Caruana | 391.08 | 255.81 | 0.00 | 73.83 | 61.44 | 23.44 | 5.61 |
| Accelerated Caruana | 390.61 | 317.02 | 0.00 | 7.45 | 66.14 | 32.30 | 6.13 |
| Single-model check | 390.69 | 318.27 | 0.00 | 7.56 | 64.87 | 32.39 | 5.94 |
| Continuous weights | 390.73 | 329.52 | 0.00 | 8.72 | 52.48 | 33.14 | 4.97 |
| Metric-specific weights | 390.45 | 328.88 | 0.00 | 8.76 | 52.82 | 33.13 | 4.95 |
| Regularized weights | 390.76 | 314.15 | 0.00 | 8.83 | 67.78 | 32.28 | 5.83 |
| Repeated validation | 390.96 | 113.20 | 219.70 | 11.70 | 46.35 | 11.75 | 4.83 |
| Repeated and regularized | 390.63 | 112.03 | 217.32 | 13.90 | 47.39 | 11.65 | 4.79 |
| Stability check | 391.01 | 112.20 | 217.80 | 14.09 | 46.92 | 11.65 | 4.75 |
| Full procedure | 390.78 | 112.96 | 219.13 | 13.97 | 44.72 | 11.71 | 4.60 |
| Equal blend | 391.18 | 108.05 | 0.00 | 4.61 | 278.53 | 11.89 | 7.27 |
| Top 3 | 390.30 | 267.04 | 79.95 | 14.90 | 28.41 | 25.79 | 2.77 |
| Top 5 | 390.38 | 216.51 | 117.56 | 13.32 | 42.99 | 21.35 | 4.25 |
| Top 8 | 390.88 | 161.63 | 168.93 | 12.86 | 47.46 | 16.07 | 4.69 |
| Vote 5 | 390.32 | 212.21 | 115.78 | 19.53 | 42.79 | 20.64 | 4.26 |
| Screen 5 | 391.12 | 338.75 | 0.00 | 4.95 | 47.41 | 33.92 | 4.41 |
| Adaptive | 390.57 | 184.20 | 145.75 | 20.00 | 40.62 | 18.55 | 4.30 |
| Ignore cost | 391.00 | 180.42 | 148.90 | 19.86 | 41.81 | 18.38 | 4.29 |
| Uniform | 390.60 | 181.71 | 147.70 | 19.80 | 41.38 | 18.14 | 4.36 |
| Fixed 5 | 390.40 | 234.02 | 102.16 | 20.68 | 33.55 | 22.20 | 3.75 |
| Same size | 390.72 | 163.54 | 160.02 | 19.22 | 47.95 | 17.21 | 4.70 |

## Sensitivity to random seeds

Each triplet counts wins, ties and losses for Adaptive. Each seed uses the two outer test folds. The time constraint applies across the six cases together. A reversal means that at least one seed recorded a practical win and another recorded a practical loss on the same dataset.

| Budget | Adaptive vs | Seed 42 | Seed 137 | Seed 2026 | Reversals |
| --- | --- | --- | --- | --- | --- |
| 15 trials | Best single model | 51 / 32 / 22 | 60 / 32 / 13 | 62 / 32 / 11 | 27 |
| 15 trials | Native stacking | 54 / 23 / 28 | 56 / 21 / 28 | 48 / 25 / 32 | 20 |
| 15 trials | Accelerated Caruana | 29 / 50 / 26 | 33 / 56 / 16 | 40 / 47 / 18 | 32 |
| 15 trials | Repeated validation | 18 / 59 / 28 | 17 / 71 / 17 | 13 / 65 / 27 | 28 |
| 15 trials | Vote 5 | 17 / 69 / 19 | 29 / 63 / 13 | 18 / 69 / 18 | 25 |
| Matched time | Best single model | 54 / 27 / 24 | 52 / 27 / 26 | 59 / 23 / 23 | 39 |
| Matched time | Native stacking | 53 / 25 / 27 | 51 / 20 / 34 | 53 / 18 / 34 | 20 |
| Matched time | Accelerated Caruana | 29 / 42 / 34 | 33 / 39 / 33 | 34 / 41 / 30 | 38 |
| Matched time | Repeated validation | 37 / 42 / 26 | 33 / 54 / 18 | 40 / 44 / 21 | 31 |
| Matched time | Vote 5 | 23 / 56 / 26 | 27 / 55 / 23 | 33 / 45 / 27 | 30 |
