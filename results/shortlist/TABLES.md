# Selective validation results

Read the [main report](REPORT.md) for the selection rules, conclusions and limitations. The [interactive explorer](explore.html) compares any pair on individual datasets.

## 15 trials

Each column represents a new method. The row names the method it is tested against. Each cell counts **wins / ties / losses for the column method**. A dash means the same procedure appears on both sides. A practical win requires an AUC gain above 0.001 or a reduction of more than 1% in log loss or RMSE relative to the row method. Changing the denominator can move a close result across the threshold.

### All 105 datasets

| Comparator | Top 3 | Top 5 | Top 8 | Vote 5 | Screen 5 |
| --- | --- | --- | --- | --- | --- |
| Best single model | 62 / 35 / 8 | 61 / 33 / 11 | 65 / 32 / 8 | 66 / 30 / 9 | 52 / 47 / 6 |
| Native stacking | 46 / 29 / 30 | 47 / 30 / 28 | 51 / 27 / 27 | 48 / 29 / 28 | 46 / 24 / 35 |
| Original Caruana | 26 / 53 / 26 | 28 / 55 / 22 | 38 / 53 / 14 | 29 / 60 / 16 | 8 / 75 / 22 |
| Accelerated Caruana | 26 / 53 / 26 | 28 / 55 / 22 | 38 / 53 / 14 | 29 / 60 / 16 | 8 / 75 / 22 |
| Single-model check | 27 / 52 / 26 | 30 / 54 / 21 | 40 / 51 / 14 | 32 / 60 / 13 | 10 / 74 / 21 |
| Continuous weights | 29 / 49 / 27 | 28 / 52 / 25 | 41 / 45 / 19 | 29 / 58 / 18 | 9 / 70 / 26 |
| Metric-specific weights | 29 / 50 / 26 | 29 / 52 / 24 | 42 / 46 / 17 | 30 / 58 / 17 | 10 / 71 / 24 |
| Regularized weights | 28 / 51 / 26 | 31 / 52 / 22 | 40 / 50 / 15 | 28 / 62 / 15 | 10 / 72 / 23 |
| Repeated validation | 12 / 54 / 39 | 9 / 60 / 36 | 10 / 73 / 22 | 10 / 65 / 30 | 9 / 51 / 45 |
| Repeated and regularized | 14 / 49 / 42 | 10 / 61 / 34 | 12 / 72 / 21 | 13 / 62 / 30 | 12 / 48 / 45 |
| Stability check | 13 / 49 / 43 | 10 / 59 / 36 | 11 / 70 / 24 | 12 / 63 / 30 | 10 / 49 / 46 |
| Full procedure | 14 / 49 / 42 | 12 / 58 / 35 | 13 / 68 / 24 | 14 / 62 / 29 | 11 / 49 / 45 |
| Equal blend | 24 / 42 / 39 | 26 / 43 / 36 | 33 / 44 / 28 | 27 / 42 / 36 | 24 / 39 / 42 |
| Top 3 | — | 23 / 72 / 10 | 39 / 55 / 11 | 28 / 67 / 10 | 18 / 58 / 29 |
| Top 5 | 10 / 72 / 23 | — | 34 / 62 / 9 | 17 / 79 / 9 | 12 / 61 / 32 |
| Top 8 | 11 / 55 / 39 | 9 / 62 / 34 | — | 13 / 65 / 27 | 10 / 53 / 42 |
| Vote 5 | 10 / 67 / 28 | 9 / 79 / 17 | 27 / 65 / 13 | — | 12 / 58 / 35 |
| Screen 5 | 29 / 58 / 18 | 32 / 61 / 12 | 42 / 53 / 10 | 35 / 58 / 12 | — |

### 32 binary tasks

| Comparator | Top 3 | Top 5 | Top 8 | Vote 5 | Screen 5 |
| --- | --- | --- | --- | --- | --- |
| Best single model | 24 / 2 / 6 | 25 / 2 / 5 | 25 / 4 / 3 | 25 / 2 / 5 | 25 / 4 / 3 |
| Native stacking | 11 / 6 / 15 | 12 / 6 / 14 | 14 / 4 / 14 | 11 / 5 / 16 | 11 / 6 / 15 |
| Original Caruana | 10 / 9 / 13 | 10 / 12 / 10 | 20 / 9 / 3 | 8 / 14 / 10 | 6 / 11 / 15 |
| Accelerated Caruana | 10 / 9 / 13 | 10 / 12 / 10 | 20 / 9 / 3 | 8 / 14 / 10 | 6 / 11 / 15 |
| Single-model check | 10 / 10 / 12 | 11 / 12 / 9 | 19 / 9 / 4 | 9 / 15 / 8 | 7 / 11 / 14 |
| Continuous weights | 10 / 9 / 13 | 10 / 12 / 10 | 20 / 8 / 4 | 8 / 14 / 10 | 6 / 11 / 15 |
| Metric-specific weights | 10 / 10 / 12 | 11 / 12 / 9 | 21 / 9 / 2 | 9 / 14 / 9 | 7 / 12 / 13 |
| Regularized weights | 10 / 10 / 12 | 11 / 13 / 8 | 21 / 9 / 2 | 8 / 16 / 8 | 7 / 12 / 13 |
| Repeated validation | 5 / 9 / 18 | 5 / 11 / 16 | 9 / 13 / 10 | 5 / 9 / 18 | 3 / 10 / 19 |
| Repeated and regularized | 5 / 9 / 18 | 6 / 11 / 15 | 10 / 13 / 9 | 6 / 8 / 18 | 5 / 8 / 19 |
| Stability check | 5 / 9 / 18 | 6 / 10 / 16 | 10 / 12 / 10 | 6 / 8 / 18 | 4 / 9 / 19 |
| Full procedure | 6 / 9 / 17 | 8 / 9 / 15 | 12 / 10 / 10 | 8 / 7 / 17 | 5 / 9 / 18 |
| Equal blend | 6 / 7 / 19 | 6 / 10 / 16 | 11 / 10 / 11 | 7 / 8 / 17 | 8 / 6 / 18 |
| Top 3 | — | 13 / 12 / 7 | 18 / 9 / 5 | 15 / 10 / 7 | 9 / 11 / 12 |
| Top 5 | 7 / 12 / 13 | — | 19 / 9 / 4 | 8 / 17 / 7 | 5 / 14 / 13 |
| Top 8 | 5 / 9 / 18 | 4 / 9 / 19 | — | 4 / 11 / 17 | 3 / 9 / 20 |
| Vote 5 | 7 / 10 / 15 | 7 / 17 / 8 | 17 / 11 / 4 | — | 7 / 14 / 11 |
| Screen 5 | 12 / 11 / 9 | 13 / 14 / 5 | 20 / 9 / 3 | 11 / 14 / 7 | — |

### 50 multiclass tasks

| Comparator | Top 3 | Top 5 | Top 8 | Vote 5 | Screen 5 |
| --- | --- | --- | --- | --- | --- |
| Best single model | 26 / 22 / 2 | 26 / 20 / 4 | 30 / 17 / 3 | 29 / 18 / 3 | 23 / 25 / 2 |
| Native stacking | 24 / 15 / 11 | 26 / 14 / 10 | 28 / 13 / 9 | 27 / 15 / 8 | 26 / 10 / 14 |
| Original Caruana | 9 / 30 / 11 | 11 / 30 / 9 | 12 / 29 / 9 | 13 / 33 / 4 | 2 / 42 / 6 |
| Accelerated Caruana | 9 / 30 / 11 | 11 / 30 / 9 | 12 / 29 / 9 | 13 / 33 / 4 | 2 / 42 / 6 |
| Single-model check | 9 / 29 / 12 | 11 / 30 / 9 | 13 / 29 / 8 | 14 / 33 / 3 | 3 / 41 / 6 |
| Continuous weights | 12 / 26 / 12 | 9 / 29 / 12 | 12 / 27 / 11 | 13 / 31 / 6 | 2 / 39 / 9 |
| Metric-specific weights | 12 / 26 / 12 | 9 / 29 / 12 | 12 / 27 / 11 | 13 / 31 / 6 | 2 / 39 / 9 |
| Regularized weights | 11 / 27 / 12 | 11 / 28 / 11 | 12 / 27 / 11 | 13 / 32 / 5 | 2 / 39 / 9 |
| Repeated validation | 4 / 29 / 17 | 3 / 31 / 16 | 1 / 39 / 10 | 3 / 36 / 11 | 5 / 27 / 18 |
| Repeated and regularized | 5 / 24 / 21 | 3 / 32 / 15 | 1 / 38 / 11 | 4 / 35 / 11 | 6 / 26 / 18 |
| Stability check | 5 / 24 / 21 | 3 / 31 / 16 | 1 / 37 / 12 | 4 / 35 / 11 | 5 / 27 / 18 |
| Full procedure | 5 / 24 / 21 | 3 / 31 / 16 | 1 / 37 / 12 | 4 / 35 / 11 | 5 / 27 / 18 |
| Equal blend | 12 / 23 / 15 | 15 / 21 / 14 | 17 / 21 / 12 | 15 / 22 / 13 | 11 / 22 / 17 |
| Top 3 | — | 7 / 42 / 1 | 17 / 30 / 3 | 9 / 39 / 2 | 8 / 32 / 10 |
| Top 5 | 1 / 42 / 7 | — | 11 / 35 / 4 | 5 / 44 / 1 | 5 / 35 / 10 |
| Top 8 | 3 / 30 / 17 | 4 / 35 / 11 | — | 7 / 33 / 10 | 5 / 31 / 14 |
| Vote 5 | 2 / 39 / 9 | 1 / 44 / 5 | 10 / 33 / 7 | — | 3 / 32 / 15 |
| Screen 5 | 10 / 32 / 8 | 10 / 35 / 5 | 14 / 31 / 5 | 15 / 32 / 3 | — |

### 23 regression tasks

| Comparator | Top 3 | Top 5 | Top 8 | Vote 5 | Screen 5 |
| --- | --- | --- | --- | --- | --- |
| Best single model | 12 / 11 / 0 | 10 / 11 / 2 | 10 / 11 / 2 | 12 / 10 / 1 | 4 / 18 / 1 |
| Native stacking | 11 / 8 / 4 | 9 / 10 / 4 | 9 / 10 / 4 | 10 / 9 / 4 | 9 / 8 / 6 |
| Original Caruana | 7 / 14 / 2 | 7 / 13 / 3 | 6 / 15 / 2 | 8 / 13 / 2 | 0 / 22 / 1 |
| Accelerated Caruana | 7 / 14 / 2 | 7 / 13 / 3 | 6 / 15 / 2 | 8 / 13 / 2 | 0 / 22 / 1 |
| Single-model check | 8 / 13 / 2 | 8 / 12 / 3 | 8 / 13 / 2 | 9 / 12 / 2 | 0 / 22 / 1 |
| Continuous weights | 7 / 14 / 2 | 9 / 11 / 3 | 9 / 10 / 4 | 8 / 13 / 2 | 1 / 20 / 2 |
| Metric-specific weights | 7 / 14 / 2 | 9 / 11 / 3 | 9 / 10 / 4 | 8 / 13 / 2 | 1 / 20 / 2 |
| Regularized weights | 7 / 14 / 2 | 9 / 11 / 3 | 7 / 14 / 2 | 7 / 14 / 2 | 1 / 21 / 1 |
| Repeated validation | 3 / 16 / 4 | 1 / 18 / 4 | 0 / 21 / 2 | 2 / 20 / 1 | 1 / 14 / 8 |
| Repeated and regularized | 4 / 16 / 3 | 1 / 18 / 4 | 1 / 21 / 1 | 3 / 19 / 1 | 1 / 14 / 8 |
| Stability check | 3 / 16 / 4 | 1 / 18 / 4 | 0 / 21 / 2 | 2 / 20 / 1 | 1 / 13 / 9 |
| Full procedure | 3 / 16 / 4 | 1 / 18 / 4 | 0 / 21 / 2 | 2 / 20 / 1 | 1 / 13 / 9 |
| Equal blend | 6 / 12 / 5 | 5 / 12 / 6 | 5 / 13 / 5 | 5 / 12 / 6 | 5 / 11 / 7 |
| Top 3 | — | 3 / 18 / 2 | 4 / 16 / 3 | 4 / 18 / 1 | 1 / 15 / 7 |
| Top 5 | 2 / 18 / 3 | — | 4 / 18 / 1 | 4 / 18 / 1 | 2 / 12 / 9 |
| Top 8 | 3 / 16 / 4 | 1 / 18 / 4 | — | 2 / 21 / 0 | 2 / 13 / 8 |
| Vote 5 | 1 / 18 / 4 | 1 / 18 / 4 | 0 / 21 / 2 | — | 2 / 12 / 9 |
| Screen 5 | 7 / 15 / 1 | 9 / 12 / 2 | 8 / 13 / 2 | 9 / 12 / 2 | — |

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

## Matched time

Each column represents a new method. The row names the method it is tested against. Each cell counts **wins / ties / losses for the column method**. A dash means the same procedure appears on both sides. A practical win requires an AUC gain above 0.001 or a reduction of more than 1% in log loss or RMSE relative to the row method. Changing the denominator can move a close result across the threshold.

### All 105 datasets

| Comparator | Top 3 | Top 5 | Top 8 | Vote 5 | Screen 5 |
| --- | --- | --- | --- | --- | --- |
| Best single model | 51 / 36 / 18 | 58 / 30 / 17 | 56 / 26 / 23 | 62 / 27 / 16 | 52 / 39 / 14 |
| Native stacking | 47 / 21 / 37 | 46 / 25 / 34 | 47 / 26 / 32 | 49 / 22 / 34 | 47 / 27 / 31 |
| Original Caruana | 20 / 51 / 34 | 28 / 50 / 27 | 26 / 49 / 30 | 25 / 61 / 19 | 25 / 53 / 27 |
| Accelerated Caruana | 23 / 44 / 38 | 23 / 47 / 35 | 24 / 45 / 36 | 23 / 56 / 26 | 19 / 60 / 26 |
| Single-model check | 21 / 45 / 39 | 27 / 42 / 36 | 22 / 46 / 37 | 25 / 50 / 30 | 18 / 58 / 29 |
| Continuous weights | 23 / 45 / 37 | 28 / 42 / 35 | 26 / 45 / 34 | 26 / 52 / 27 | 18 / 58 / 29 |
| Metric-specific weights | 24 / 44 / 37 | 30 / 43 / 32 | 26 / 46 / 33 | 29 / 51 / 25 | 19 / 56 / 30 |
| Regularized weights | 25 / 42 / 38 | 29 / 43 / 33 | 26 / 45 / 34 | 29 / 50 / 26 | 19 / 56 / 30 |
| Repeated validation | 30 / 42 / 33 | 29 / 48 / 28 | 23 / 58 / 24 | 36 / 46 / 23 | 33 / 39 / 33 |
| Repeated and regularized | 33 / 38 / 34 | 32 / 48 / 25 | 26 / 55 / 24 | 36 / 47 / 22 | 34 / 42 / 29 |
| Stability check | 32 / 41 / 32 | 31 / 48 / 26 | 28 / 55 / 22 | 36 / 49 / 20 | 34 / 41 / 30 |
| Full procedure | 32 / 40 / 33 | 31 / 49 / 25 | 22 / 60 / 23 | 36 / 50 / 19 | 34 / 41 / 30 |
| Equal blend | 34 / 34 / 37 | 45 / 29 / 31 | 39 / 34 / 32 | 42 / 33 / 30 | 43 / 30 / 32 |
| Top 3 | — | 31 / 55 / 19 | 31 / 48 / 26 | 34 / 52 / 19 | 33 / 53 / 19 |
| Top 5 | 19 / 55 / 31 | — | 25 / 53 / 27 | 25 / 66 / 14 | 27 / 49 / 29 |
| Top 8 | 26 / 47 / 32 | 27 / 53 / 25 | — | 34 / 57 / 14 | 26 / 47 / 32 |
| Vote 5 | 19 / 52 / 34 | 14 / 66 / 25 | 14 / 57 / 34 | — | 23 / 48 / 34 |
| Screen 5 | 19 / 53 / 33 | 29 / 49 / 27 | 31 / 48 / 26 | 34 / 48 / 23 | — |

### 32 binary tasks

| Comparator | Top 3 | Top 5 | Top 8 | Vote 5 | Screen 5 |
| --- | --- | --- | --- | --- | --- |
| Best single model | 20 / 5 / 7 | 26 / 1 / 5 | 23 / 2 / 7 | 24 / 2 / 6 | 24 / 2 / 6 |
| Native stacking | 11 / 1 / 20 | 11 / 4 / 17 | 12 / 3 / 17 | 13 / 2 / 17 | 13 / 5 / 14 |
| Original Caruana | 8 / 7 / 17 | 13 / 9 / 10 | 12 / 8 / 12 | 14 / 10 / 8 | 12 / 9 / 11 |
| Accelerated Caruana | 10 / 5 / 17 | 9 / 8 / 15 | 11 / 6 / 15 | 12 / 11 / 9 | 12 / 9 / 11 |
| Single-model check | 9 / 6 / 17 | 11 / 6 / 15 | 10 / 7 / 15 | 13 / 8 / 11 | 10 / 9 / 13 |
| Continuous weights | 10 / 6 / 16 | 10 / 8 / 14 | 11 / 7 / 14 | 12 / 9 / 11 | 11 / 10 / 11 |
| Metric-specific weights | 11 / 5 / 16 | 12 / 9 / 11 | 11 / 8 / 13 | 15 / 8 / 9 | 12 / 8 / 12 |
| Regularized weights | 10 / 6 / 16 | 11 / 9 / 12 | 10 / 9 / 13 | 13 / 10 / 9 | 11 / 9 / 12 |
| Repeated validation | 10 / 5 / 17 | 8 / 11 / 13 | 8 / 12 / 12 | 13 / 6 / 13 | 12 / 5 / 15 |
| Repeated and regularized | 9 / 5 / 18 | 9 / 10 / 13 | 10 / 9 / 13 | 10 / 9 / 13 | 12 / 5 / 15 |
| Stability check | 11 / 4 / 17 | 10 / 11 / 11 | 10 / 11 / 11 | 13 / 8 / 11 | 12 / 5 / 15 |
| Full procedure | 10 / 4 / 18 | 9 / 12 / 11 | 7 / 13 / 12 | 12 / 9 / 11 | 12 / 5 / 15 |
| Equal blend | 8 / 5 / 19 | 14 / 4 / 14 | 11 / 6 / 15 | 11 / 7 / 14 | 14 / 4 / 14 |
| Top 3 | — | 17 / 6 / 9 | 16 / 6 / 10 | 17 / 8 / 7 | 16 / 8 / 8 |
| Top 5 | 9 / 6 / 17 | — | 12 / 8 / 12 | 15 / 10 / 7 | 10 / 8 / 14 |
| Top 8 | 10 / 6 / 16 | 12 / 8 / 12 | — | 15 / 12 / 5 | 10 / 8 / 14 |
| Vote 5 | 7 / 8 / 17 | 7 / 10 / 15 | 5 / 12 / 15 | — | 9 / 7 / 16 |
| Screen 5 | 8 / 8 / 16 | 14 / 8 / 10 | 14 / 8 / 10 | 16 / 7 / 9 | — |

### 50 multiclass tasks

| Comparator | Top 3 | Top 5 | Top 8 | Vote 5 | Screen 5 |
| --- | --- | --- | --- | --- | --- |
| Best single model | 22 / 19 / 9 | 23 / 17 / 10 | 25 / 13 / 12 | 28 / 13 / 9 | 22 / 23 / 5 |
| Native stacking | 27 / 11 / 12 | 26 / 12 / 12 | 26 / 13 / 11 | 27 / 11 / 12 | 25 / 14 / 11 |
| Original Caruana | 10 / 28 / 12 | 10 / 27 / 13 | 10 / 28 / 12 | 9 / 33 / 8 | 12 / 26 / 12 |
| Accelerated Caruana | 9 / 25 / 16 | 8 / 26 / 16 | 9 / 26 / 15 | 8 / 28 / 14 | 7 / 32 / 11 |
| Single-model check | 8 / 25 / 17 | 8 / 25 / 17 | 8 / 27 / 15 | 8 / 26 / 16 | 8 / 30 / 12 |
| Continuous weights | 9 / 25 / 16 | 9 / 24 / 17 | 9 / 27 / 14 | 8 / 30 / 12 | 6 / 31 / 13 |
| Metric-specific weights | 9 / 25 / 16 | 9 / 24 / 17 | 9 / 27 / 14 | 8 / 30 / 12 | 6 / 31 / 13 |
| Regularized weights | 10 / 23 / 17 | 9 / 24 / 17 | 10 / 25 / 15 | 8 / 28 / 14 | 7 / 29 / 14 |
| Repeated validation | 15 / 22 / 13 | 14 / 23 / 13 | 10 / 31 / 9 | 17 / 24 / 9 | 14 / 23 / 13 |
| Repeated and regularized | 17 / 21 / 12 | 16 / 22 / 12 | 12 / 29 / 9 | 19 / 23 / 8 | 15 / 25 / 10 |
| Stability check | 17 / 21 / 12 | 15 / 23 / 12 | 13 / 28 / 9 | 17 / 25 / 8 | 16 / 24 / 10 |
| Full procedure | 17 / 21 / 12 | 15 / 23 / 12 | 11 / 30 / 9 | 17 / 25 / 8 | 15 / 25 / 10 |
| Equal blend | 18 / 18 / 14 | 22 / 14 / 14 | 20 / 18 / 12 | 22 / 16 / 12 | 20 / 17 / 13 |
| Top 3 | — | 10 / 31 / 9 | 11 / 27 / 12 | 12 / 29 / 9 | 14 / 28 / 8 |
| Top 5 | 9 / 31 / 10 | — | 9 / 33 / 8 | 7 / 38 / 5 | 14 / 27 / 9 |
| Top 8 | 12 / 26 / 12 | 8 / 33 / 9 | — | 12 / 31 / 7 | 12 / 25 / 13 |
| Vote 5 | 9 / 29 / 12 | 5 / 38 / 7 | 7 / 31 / 12 | — | 12 / 27 / 11 |
| Screen 5 | 8 / 28 / 14 | 9 / 27 / 14 | 12 / 26 / 12 | 11 / 27 / 12 | — |

### 23 regression tasks

| Comparator | Top 3 | Top 5 | Top 8 | Vote 5 | Screen 5 |
| --- | --- | --- | --- | --- | --- |
| Best single model | 9 / 12 / 2 | 9 / 12 / 2 | 8 / 11 / 4 | 10 / 12 / 1 | 6 / 14 / 3 |
| Native stacking | 9 / 9 / 5 | 9 / 9 / 5 | 9 / 10 / 4 | 9 / 9 / 5 | 9 / 8 / 6 |
| Original Caruana | 2 / 16 / 5 | 5 / 14 / 4 | 4 / 13 / 6 | 2 / 18 / 3 | 1 / 18 / 4 |
| Accelerated Caruana | 4 / 14 / 5 | 6 / 13 / 4 | 4 / 13 / 6 | 3 / 17 / 3 | 0 / 19 / 4 |
| Single-model check | 4 / 14 / 5 | 8 / 11 / 4 | 4 / 12 / 7 | 4 / 16 / 3 | 0 / 19 / 4 |
| Continuous weights | 4 / 14 / 5 | 9 / 10 / 4 | 6 / 11 / 6 | 6 / 13 / 4 | 1 / 17 / 5 |
| Metric-specific weights | 4 / 14 / 5 | 9 / 10 / 4 | 6 / 11 / 6 | 6 / 13 / 4 | 1 / 17 / 5 |
| Regularized weights | 5 / 13 / 5 | 9 / 10 / 4 | 6 / 11 / 6 | 8 / 12 / 3 | 1 / 18 / 4 |
| Repeated validation | 5 / 15 / 3 | 7 / 14 / 2 | 5 / 15 / 3 | 6 / 16 / 1 | 7 / 11 / 5 |
| Repeated and regularized | 7 / 12 / 4 | 7 / 16 / 0 | 4 / 17 / 2 | 7 / 15 / 1 | 7 / 12 / 4 |
| Stability check | 4 / 16 / 3 | 6 / 14 / 3 | 5 / 16 / 2 | 6 / 16 / 1 | 6 / 12 / 5 |
| Full procedure | 5 / 15 / 3 | 7 / 14 / 2 | 4 / 17 / 2 | 7 / 16 / 0 | 7 / 11 / 5 |
| Equal blend | 8 / 11 / 4 | 9 / 11 / 3 | 8 / 10 / 5 | 9 / 10 / 4 | 9 / 9 / 5 |
| Top 3 | — | 4 / 18 / 1 | 4 / 15 / 4 | 5 / 15 / 3 | 3 / 17 / 3 |
| Top 5 | 1 / 18 / 4 | — | 4 / 12 / 7 | 3 / 18 / 2 | 3 / 14 / 6 |
| Top 8 | 4 / 15 / 4 | 7 / 12 / 4 | — | 7 / 14 / 2 | 4 / 14 / 5 |
| Vote 5 | 3 / 15 / 5 | 2 / 18 / 3 | 2 / 14 / 7 | — | 2 / 14 / 7 |
| Screen 5 | 3 / 17 / 3 | 6 / 14 / 3 | 5 / 14 / 4 | 7 / 14 / 2 | — |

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

## Sensitivity to random seeds

Each triplet counts wins, ties and losses for Top 5. Each seed uses the two outer test folds. The time constraint applies across the six cases together. A reversal means that at least one seed recorded a practical win and another recorded a practical loss on the same dataset.

| Budget | Top 5 vs | Seed 42 | Seed 137 | Seed 2026 | Reversals |
| --- | --- | --- | --- | --- | --- |
| 15 trials | Best single model | 52 / 35 / 18 | 59 / 28 / 18 | 60 / 33 / 12 | 30 |
| 15 trials | Native stacking | 52 / 23 / 30 | 47 / 22 / 36 | 43 / 28 / 34 | 17 |
| 15 trials | Original Caruana | 29 / 51 / 25 | 24 / 55 / 26 | 36 / 46 / 23 | 31 |
| 15 trials | Accelerated Caruana | 29 / 51 / 25 | 24 / 55 / 26 | 36 / 46 / 23 | 31 |
| 15 trials | Repeated validation | 13 / 59 / 33 | 8 / 61 / 36 | 15 / 57 / 33 | 18 |
| Matched time | Best single model | 47 / 32 / 26 | 57 / 25 / 23 | 58 / 24 / 23 | 34 |
| Matched time | Native stacking | 55 / 22 / 28 | 44 / 24 / 37 | 47 / 24 / 34 | 19 |
| Matched time | Original Caruana | 32 / 42 / 31 | 32 / 46 / 27 | 28 / 47 / 30 | 36 |
| Matched time | Accelerated Caruana | 28 / 40 / 37 | 29 / 39 / 37 | 25 / 48 / 32 | 37 |
| Matched time | Repeated validation | 29 / 48 / 28 | 33 / 44 / 28 | 32 / 42 / 31 | 33 |
