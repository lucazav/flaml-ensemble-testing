# Comparison tables for the independent panel

Read each result from the row method's perspective. Each cell gives wins, ties and losses in that order. Each dataset contributes its mean test score over two folds and three seeds. A practical win requires an AUC increase above 0.001 or an error reduction above 1% relative to the column method. A loss uses the opposite threshold. The relative threshold changes slightly when you swap methods. A dash means the comparison does not apply.

The standardized logistic stack applies to classification. Comparisons involving this method cover only classification even in the first table. The other methods share the entire panel. Resource totals are comparable over the same tasks. Each method pays for the work required to train it, including any repeated validation, with test prediction and scoring excluded.

The [report](REPORT.md) covers the ten primary tests. The remaining comparisons are descriptive. See the [complete comparison data](comparisons.csv) for timing checks, seed counts, intervals and natural score differences. See the [interactive view](explore.html) for individual datasets.

| Code | Method |
| --- | --- |
| single | Best single model |
| original | Original Caruana vote |
| fast | Accelerated Caruana vote |
| adaptive | Adaptive validation |
| repeated | Repeated-validation vote |
| stack | Native FLAML stack |
| scaled | Stack with standardized logistic regression |


## All eligible problems

### 15 search trials

| Method | single | original | fast | adaptive | repeated | stack | scaled |
| --- | --- | --- | --- | --- | --- | --- | --- |
| single | — | 3 / 15 / 32 | 3 / 15 / 32 | 2 / 12 / 36 | 0 / 15 / 35 | 12 / 9 / 29 | 13 / 7 / 18 |
| original | 31 / 16 / 3 | — | 0 / 50 / 0 | 7 / 29 / 14 | 6 / 27 / 17 | 18 / 11 / 21 | 16 / 9 / 13 |
| fast | 31 / 16 / 3 | 0 / 50 / 0 | — | 7 / 29 / 14 | 6 / 27 / 17 | 18 / 11 / 21 | 16 / 9 / 13 |
| adaptive | 36 / 12 / 2 | 14 / 29 / 7 | 14 / 29 / 7 | — | 3 / 39 / 8 | 22 / 10 / 18 | 18 / 7 / 13 |
| repeated | 35 / 15 / 0 | 17 / 27 / 6 | 17 / 27 / 6 | 7 / 40 / 3 | — | 23 / 9 / 18 | 18 / 9 / 11 |
| stack | 29 / 9 / 12 | 21 / 11 / 18 | 21 / 11 / 18 | 18 / 9 / 23 | 18 / 9 / 23 | — | 15 / 11 / 12 |
| scaled | 18 / 7 / 13 | 13 / 9 / 16 | 13 / 9 / 16 | 13 / 7 / 18 | 11 / 9 / 18 | 12 / 11 / 15 | — |


| Method | Datasets | Total seconds | Trials per fit | Final models per fit | Extra validation fits | Fits with convergence warnings |
| --- | --- | --- | --- | --- | --- | --- |
| single | 50 | 58.11 | 15.00 | 1.00 | 0 | 0 |
| original | 50 | 94.45 | 15.00 | 5.00 | 0 | 0 |
| fast | 50 | 72.80 | 15.00 | 5.00 | 0 | 0 |
| adaptive | 50 | 135.01 | 15.00 | 4.33 | 4522 | 0 |
| repeated | 50 | 181.85 | 15.00 | 5.52 | 9000 | 0 |
| stack | 50 | 153.51 | 15.00 | 2.99 | 0 | 83 |
| scaled | 38 | 137.88 | 15.00 | 2.99 | 0 | 0 |


### Matched total training time

| Method | single | original | fast | adaptive | repeated | stack | scaled |
| --- | --- | --- | --- | --- | --- | --- | --- |
| single | — | 6 / 13 / 31 | 2 / 13 / 35 | 5 / 14 / 31 | 12 / 12 / 26 | 17 / 9 / 24 | 11 / 8 / 19 |
| original | 31 / 13 / 6 | — | 9 / 26 / 15 | 12 / 26 / 12 | 17 / 20 / 13 | 20 / 13 / 17 | 20 / 7 / 11 |
| fast | 35 / 13 / 2 | 15 / 26 / 9 | — | 13 / 24 / 13 | 19 / 21 / 10 | 24 / 9 / 17 | 20 / 6 / 12 |
| adaptive | 31 / 14 / 5 | 12 / 25 / 13 | 13 / 24 / 13 | — | 19 / 26 / 5 | 25 / 11 / 14 | 17 / 8 / 13 |
| repeated | 26 / 12 / 12 | 13 / 20 / 17 | 10 / 21 / 19 | 5 / 26 / 19 | — | 22 / 8 / 20 | 17 / 7 / 14 |
| stack | 24 / 9 / 17 | 17 / 13 / 20 | 17 / 9 / 24 | 14 / 11 / 25 | 20 / 8 / 22 | — | 15 / 10 / 13 |
| scaled | 19 / 8 / 11 | 11 / 7 / 20 | 12 / 6 / 20 | 13 / 8 / 17 | 14 / 7 / 17 | 13 / 10 / 15 | — |


| Method | Datasets | Total seconds | Trials per fit | Final models per fit | Extra validation fits | Fits with convergence warnings |
| --- | --- | --- | --- | --- | --- | --- |
| single | 50 | 153.31 | 38.08 | 1.00 | 0 | 0 |
| original | 50 | 153.36 | 23.62 | 5.83 | 0 | 0 |
| fast | 50 | 153.52 | 32.59 | 6.35 | 0 | 0 |
| adaptive | 50 | 153.73 | 18.46 | 4.35 | 4586 | 0 |
| repeated | 50 | 153.63 | 11.97 | 4.74 | 7182 | 0 |
| stack | 50 | 153.51 | 15.00 | 2.99 | 0 | 83 |
| scaled | 38 | 136.69 | 15.25 | 2.99 | 0 | 0 |


## All classification problems

### 15 search trials

| Method | single | original | fast | adaptive | repeated | stack | scaled |
| --- | --- | --- | --- | --- | --- | --- | --- |
| single | — | 2 / 10 / 26 | 2 / 10 / 26 | 2 / 7 / 29 | 0 / 10 / 28 | 9 / 8 / 21 | 13 / 7 / 18 |
| original | 26 / 10 / 2 | — | 0 / 38 / 0 | 7 / 21 / 10 | 6 / 20 / 12 | 16 / 8 / 14 | 16 / 9 / 13 |
| fast | 26 / 10 / 2 | 0 / 38 / 0 | — | 7 / 21 / 10 | 6 / 20 / 12 | 16 / 8 / 14 | 16 / 9 / 13 |
| adaptive | 29 / 7 / 2 | 10 / 21 / 7 | 10 / 21 / 7 | — | 3 / 27 / 8 | 18 / 8 / 12 | 18 / 7 / 13 |
| repeated | 28 / 10 / 0 | 12 / 20 / 6 | 12 / 20 / 6 | 7 / 28 / 3 | — | 18 / 8 / 12 | 18 / 9 / 11 |
| stack | 21 / 8 / 9 | 14 / 8 / 16 | 14 / 8 / 16 | 12 / 7 / 19 | 12 / 8 / 18 | — | 15 / 11 / 12 |
| scaled | 18 / 7 / 13 | 13 / 9 / 16 | 13 / 9 / 16 | 13 / 7 / 18 | 11 / 9 / 18 | 12 / 11 / 15 | — |


| Method | Datasets | Total seconds | Trials per fit | Final models per fit | Extra validation fits | Fits with convergence warnings |
| --- | --- | --- | --- | --- | --- | --- |
| single | 38 | 51.20 | 15.00 | 1.00 | 0 | 0 |
| original | 38 | 84.76 | 15.00 | 5.15 | 0 | 0 |
| fast | 38 | 64.30 | 15.00 | 5.15 | 0 | 0 |
| adaptive | 38 | 120.55 | 15.00 | 4.56 | 3624 | 0 |
| repeated | 38 | 160.63 | 15.00 | 5.65 | 6840 | 0 |
| stack | 38 | 136.68 | 15.00 | 2.99 | 0 | 83 |
| scaled | 38 | 137.88 | 15.00 | 2.99 | 0 | 0 |


### Matched total training time

| Method | single | original | fast | adaptive | repeated | stack | scaled |
| --- | --- | --- | --- | --- | --- | --- | --- |
| single | — | 5 / 9 / 24 | 1 / 9 / 28 | 4 / 9 / 25 | 8 / 9 / 21 | 13 / 7 / 18 | 11 / 8 / 19 |
| original | 24 / 9 / 5 | — | 8 / 17 / 13 | 11 / 18 / 9 | 14 / 14 / 10 | 17 / 8 / 13 | 20 / 7 / 11 |
| fast | 28 / 9 / 1 | 13 / 17 / 8 | — | 12 / 16 / 10 | 14 / 16 / 8 | 20 / 5 / 13 | 20 / 6 / 12 |
| adaptive | 25 / 9 / 4 | 9 / 17 / 12 | 10 / 16 / 12 | — | 14 / 20 / 4 | 20 / 7 / 11 | 17 / 8 / 13 |
| repeated | 21 / 9 / 8 | 10 / 14 / 14 | 8 / 16 / 14 | 4 / 20 / 14 | — | 18 / 7 / 13 | 17 / 7 / 14 |
| stack | 18 / 7 / 13 | 13 / 8 / 17 | 13 / 5 / 20 | 11 / 7 / 20 | 13 / 7 / 18 | — | 15 / 10 / 13 |
| scaled | 19 / 8 / 11 | 11 / 7 / 20 | 12 / 6 / 20 | 13 / 8 / 17 | 14 / 7 / 17 | 13 / 10 / 15 | — |


| Method | Datasets | Total seconds | Trials per fit | Final models per fit | Extra validation fits | Fits with convergence warnings |
| --- | --- | --- | --- | --- | --- | --- |
| single | 38 | 136.50 | 38.36 | 1.00 | 0 | 0 |
| original | 38 | 136.53 | 22.32 | 5.96 | 0 | 0 |
| fast | 38 | 136.67 | 32.50 | 6.57 | 0 | 0 |
| adaptive | 38 | 136.91 | 18.16 | 4.55 | 3662 | 0 |
| repeated | 38 | 136.76 | 12.17 | 4.93 | 5550 | 0 |
| stack | 38 | 136.68 | 15.00 | 2.99 | 0 | 83 |
| scaled | 38 | 136.69 | 15.25 | 2.99 | 0 | 0 |


## Multiclass classification

### 15 search trials

| Method | single | original | fast | adaptive | repeated | stack | scaled |
| --- | --- | --- | --- | --- | --- | --- | --- |
| single | — | 1 / 10 / 13 | 1 / 10 / 13 | 1 / 6 / 17 | 0 / 9 / 15 | 7 / 8 / 9 | 9 / 6 / 9 |
| original | 13 / 10 / 1 | — | 0 / 24 / 0 | 2 / 18 / 4 | 1 / 19 / 4 | 10 / 8 / 6 | 10 / 9 / 5 |
| fast | 13 / 10 / 1 | 0 / 24 / 0 | — | 2 / 18 / 4 | 1 / 19 / 4 | 10 / 8 / 6 | 10 / 9 / 5 |
| adaptive | 17 / 6 / 1 | 4 / 18 / 2 | 4 / 18 / 2 | — | 1 / 22 / 1 | 12 / 8 / 4 | 11 / 7 / 6 |
| repeated | 15 / 9 / 0 | 4 / 19 / 1 | 4 / 19 / 1 | 0 / 23 / 1 | — | 13 / 7 / 4 | 12 / 8 / 4 |
| stack | 9 / 8 / 7 | 6 / 8 / 10 | 6 / 8 / 10 | 4 / 7 / 13 | 4 / 7 / 13 | — | 6 / 9 / 9 |
| scaled | 9 / 6 / 9 | 5 / 9 / 10 | 5 / 9 / 10 | 6 / 7 / 11 | 4 / 8 / 12 | 9 / 9 / 6 | — |


| Method | Datasets | Total seconds | Trials per fit | Final models per fit | Extra validation fits | Fits with convergence warnings |
| --- | --- | --- | --- | --- | --- | --- |
| single | 24 | 39.41 | 15.00 | 1.00 | 0 | 0 |
| original | 24 | 60.92 | 15.00 | 4.50 | 0 | 0 |
| fast | 24 | 48.18 | 15.00 | 4.50 | 0 | 0 |
| adaptive | 24 | 89.92 | 15.00 | 4.17 | 2344 | 0 |
| repeated | 24 | 120.68 | 15.00 | 5.08 | 4320 | 0 |
| stack | 24 | 109.59 | 15.00 | 3.00 | 0 | 36 |
| scaled | 24 | 110.22 | 15.00 | 3.00 | 0 | 0 |


### Matched total training time

| Method | single | original | fast | adaptive | repeated | stack | scaled |
| --- | --- | --- | --- | --- | --- | --- | --- |
| single | — | 2 / 9 / 13 | 0 / 9 / 15 | 1 / 9 / 14 | 5 / 9 / 10 | 11 / 5 / 8 | 9 / 7 / 8 |
| original | 13 / 9 / 2 | — | 3 / 14 / 7 | 3 / 16 / 5 | 7 / 11 / 6 | 11 / 7 / 6 | 12 / 7 / 5 |
| fast | 15 / 9 / 0 | 7 / 14 / 3 | — | 5 / 13 / 6 | 7 / 12 / 5 | 13 / 5 / 6 | 13 / 5 / 6 |
| adaptive | 14 / 9 / 1 | 5 / 15 / 4 | 6 / 13 / 5 | — | 6 / 16 / 2 | 14 / 7 / 3 | 12 / 7 / 5 |
| repeated | 10 / 9 / 5 | 6 / 11 / 7 | 5 / 12 / 7 | 2 / 16 / 6 | — | 13 / 7 / 4 | 12 / 5 / 7 |
| stack | 8 / 5 / 11 | 6 / 7 / 11 | 6 / 5 / 13 | 3 / 7 / 14 | 4 / 7 / 13 | — | 6 / 9 / 9 |
| scaled | 8 / 7 / 9 | 5 / 7 / 12 | 6 / 5 / 13 | 5 / 7 / 12 | 7 / 5 / 12 | 9 / 9 / 6 | — |


| Method | Datasets | Total seconds | Trials per fit | Final models per fit | Extra validation fits | Fits with convergence warnings |
| --- | --- | --- | --- | --- | --- | --- |
| single | 24 | 109.45 | 40.69 | 1.00 | 0 | 0 |
| original | 24 | 109.38 | 25.33 | 5.71 | 0 | 0 |
| fast | 24 | 109.55 | 35.22 | 6.32 | 0 | 0 |
| adaptive | 24 | 109.73 | 20.83 | 4.42 | 2482 | 0 |
| repeated | 24 | 109.62 | 13.44 | 4.73 | 3870 | 0 |
| stack | 24 | 109.59 | 15.00 | 3.00 | 0 | 36 |
| scaled | 24 | 109.59 | 15.33 | 3.00 | 0 | 0 |


## Binary classification

### 15 search trials

| Method | single | original | fast | adaptive | repeated | stack | scaled |
| --- | --- | --- | --- | --- | --- | --- | --- |
| single | — | 1 / 0 / 13 | 1 / 0 / 13 | 1 / 1 / 12 | 0 / 1 / 13 | 2 / 0 / 12 | 4 / 1 / 9 |
| original | 13 / 0 / 1 | — | 0 / 14 / 0 | 5 / 3 / 6 | 5 / 1 / 8 | 6 / 0 / 8 | 6 / 0 / 8 |
| fast | 13 / 0 / 1 | 0 / 14 / 0 | — | 5 / 3 / 6 | 5 / 1 / 8 | 6 / 0 / 8 | 6 / 0 / 8 |
| adaptive | 12 / 1 / 1 | 6 / 3 / 5 | 6 / 3 / 5 | — | 2 / 5 / 7 | 6 / 0 / 8 | 7 / 0 / 7 |
| repeated | 13 / 1 / 0 | 8 / 1 / 5 | 8 / 1 / 5 | 7 / 5 / 2 | — | 5 / 1 / 8 | 6 / 1 / 7 |
| stack | 12 / 0 / 2 | 8 / 0 / 6 | 8 / 0 / 6 | 8 / 0 / 6 | 8 / 1 / 5 | — | 9 / 2 / 3 |
| scaled | 9 / 1 / 4 | 8 / 0 / 6 | 8 / 0 / 6 | 7 / 0 / 7 | 7 / 1 / 6 | 3 / 2 / 9 | — |


| Method | Datasets | Total seconds | Trials per fit | Final models per fit | Extra validation fits | Fits with convergence warnings |
| --- | --- | --- | --- | --- | --- | --- |
| single | 14 | 11.79 | 15.00 | 1.00 | 0 | 0 |
| original | 14 | 23.84 | 15.00 | 6.26 | 0 | 0 |
| fast | 14 | 16.12 | 15.00 | 6.26 | 0 | 0 |
| adaptive | 14 | 30.63 | 15.00 | 5.24 | 1280 | 0 |
| repeated | 14 | 39.96 | 15.00 | 6.64 | 2520 | 0 |
| stack | 14 | 27.09 | 15.00 | 2.96 | 0 | 47 |
| scaled | 14 | 27.67 | 15.00 | 2.96 | 0 | 0 |


### Matched total training time

| Method | single | original | fast | adaptive | repeated | stack | scaled |
| --- | --- | --- | --- | --- | --- | --- | --- |
| single | — | 3 / 0 / 11 | 1 / 0 / 13 | 3 / 0 / 11 | 3 / 0 / 11 | 2 / 2 / 10 | 2 / 1 / 11 |
| original | 11 / 0 / 3 | — | 5 / 3 / 6 | 8 / 2 / 4 | 7 / 3 / 4 | 6 / 1 / 7 | 8 / 0 / 6 |
| fast | 13 / 0 / 1 | 6 / 3 / 5 | — | 7 / 3 / 4 | 7 / 4 / 3 | 7 / 0 / 7 | 7 / 1 / 6 |
| adaptive | 11 / 0 / 3 | 4 / 2 / 8 | 4 / 3 / 7 | — | 8 / 4 / 2 | 6 / 0 / 8 | 5 / 1 / 8 |
| repeated | 11 / 0 / 3 | 4 / 3 / 7 | 3 / 4 / 7 | 2 / 4 / 8 | — | 5 / 0 / 9 | 5 / 2 / 7 |
| stack | 10 / 2 / 2 | 7 / 1 / 6 | 7 / 0 / 7 | 8 / 0 / 6 | 9 / 0 / 5 | — | 9 / 1 / 4 |
| scaled | 11 / 1 / 2 | 6 / 0 / 8 | 6 / 1 / 7 | 8 / 1 / 5 | 7 / 2 / 5 | 4 / 1 / 9 | — |


| Method | Datasets | Total seconds | Trials per fit | Final models per fit | Extra validation fits | Fits with convergence warnings |
| --- | --- | --- | --- | --- | --- | --- |
| single | 14 | 27.06 | 34.35 | 1.00 | 0 | 0 |
| original | 14 | 27.14 | 17.17 | 6.39 | 0 | 0 |
| fast | 14 | 27.12 | 27.85 | 7.00 | 0 | 0 |
| adaptive | 14 | 27.18 | 13.58 | 4.79 | 1180 | 0 |
| repeated | 14 | 27.14 | 10.00 | 5.27 | 1680 | 0 |
| stack | 14 | 27.09 | 15.00 | 2.96 | 0 | 47 |
| scaled | 14 | 27.10 | 15.11 | 2.96 | 0 | 0 |


## Regression

### 15 search trials

| Method | single | original | fast | adaptive | repeated | stack |
| --- | --- | --- | --- | --- | --- | --- |
| single | — | 1 / 5 / 6 | 1 / 5 / 6 | 0 / 5 / 7 | 0 / 5 / 7 | 3 / 1 / 8 |
| original | 5 / 6 / 1 | — | 0 / 12 / 0 | 0 / 8 / 4 | 0 / 7 / 5 | 2 / 3 / 7 |
| fast | 5 / 6 / 1 | 0 / 12 / 0 | — | 0 / 8 / 4 | 0 / 7 / 5 | 2 / 3 / 7 |
| adaptive | 7 / 5 / 0 | 4 / 8 / 0 | 4 / 8 / 0 | — | 0 / 12 / 0 | 4 / 2 / 6 |
| repeated | 7 / 5 / 0 | 5 / 7 / 0 | 5 / 7 / 0 | 0 / 12 / 0 | — | 5 / 1 / 6 |
| stack | 8 / 1 / 3 | 7 / 3 / 2 | 7 / 3 / 2 | 6 / 2 / 4 | 6 / 1 / 5 | — |


| Method | Datasets | Total seconds | Trials per fit | Final models per fit | Extra validation fits | Fits with convergence warnings |
| --- | --- | --- | --- | --- | --- | --- |
| single | 12 | 6.91 | 15.00 | 1.00 | 0 | 0 |
| original | 12 | 9.69 | 15.00 | 4.53 | 0 | 0 |
| fast | 12 | 8.50 | 15.00 | 4.53 | 0 | 0 |
| adaptive | 12 | 14.46 | 15.00 | 3.60 | 898 | 0 |
| repeated | 12 | 21.22 | 15.00 | 5.11 | 2160 | 0 |
| stack | 12 | 16.83 | 15.00 | 3.00 | 0 | 0 |


### Matched total training time

| Method | single | original | fast | adaptive | repeated | stack |
| --- | --- | --- | --- | --- | --- | --- |
| single | — | 1 / 4 / 7 | 1 / 4 / 7 | 1 / 5 / 6 | 4 / 3 / 5 | 4 / 2 / 6 |
| original | 7 / 4 / 1 | — | 1 / 9 / 2 | 1 / 8 / 3 | 3 / 6 / 3 | 3 / 5 / 4 |
| fast | 7 / 4 / 1 | 2 / 9 / 1 | — | 1 / 8 / 3 | 5 / 5 / 2 | 4 / 4 / 4 |
| adaptive | 6 / 5 / 1 | 3 / 8 / 1 | 3 / 8 / 1 | — | 5 / 6 / 1 | 5 / 4 / 3 |
| repeated | 5 / 3 / 4 | 3 / 6 / 3 | 2 / 5 / 5 | 1 / 6 / 5 | — | 4 / 1 / 7 |
| stack | 6 / 2 / 4 | 4 / 5 / 3 | 4 / 4 / 4 | 3 / 4 / 5 | 7 / 1 / 4 | — |


| Method | Datasets | Total seconds | Trials per fit | Final models per fit | Extra validation fits | Fits with convergence warnings |
| --- | --- | --- | --- | --- | --- | --- |
| single | 12 | 16.81 | 37.21 | 1.00 | 0 | 0 |
| original | 12 | 16.83 | 27.72 | 5.43 | 0 | 0 |
| fast | 12 | 16.85 | 32.86 | 5.65 | 0 | 0 |
| adaptive | 12 | 16.82 | 19.43 | 3.69 | 924 | 0 |
| repeated | 12 | 16.87 | 11.33 | 4.15 | 1632 | 0 |
| stack | 12 | 16.83 | 15.00 | 3.00 | 0 | 0 |
