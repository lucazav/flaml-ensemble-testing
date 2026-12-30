# Matched-time FLAML tree portfolios

The audit verified 5,640 fit records, including 0 failed fits.

Each method received the same nominal time allowance. The minimum trial count and full-data refits can force overruns. Use the timing-matched subsets when comparing methods with different measured training costs. The overrun totals sum only positive deviations from the adjusted targets.

Azure vote denotes the local Azure-style Caruana implementation on FLAML trials. All four methods ran locally. W/T/L means wins, ties and losses for the first method in each comparison. See [all dataset scores and fit times](TASKS.md).

## Primary comparison on the later panel at 2×

Hybrid’s practical record against Azure vote was **3/2/4** across 9 complete datasets. The result falls short of the confirmation rule.

| Prespecified condition | Met |
| --- | --- |
| All nine hybrid/vote dataset timing spreads are at most 5% | No |
| Hybrid/vote panel timing spread is at most 2% | No |
| All planned hybrid and Azure vote fits returned valid predictions | Yes |
| Hybrid has more practical wins than losses against Azure vote | No |
| Hybrid has more practical wins than losses against FLAML single | No |
| Hybrid median warm latency is at or below Azure vote | Yes |
| Hybrid has a positive practical result at two or more search seeds | No |

| Metric | Tasks | Median improvement | Practical W/T/L | 95% bootstrap interval |
| --- | --- | --- | --- | --- |
| roc_auc | 3 | 0.0023 | 2/1/0 | 0.00% to 100.00% |
| log_loss | 3 | -3.95% | 1/0/2 | -100.00% to 100.00% |
| rmse | 3 | -9.21% | 0/1/2 | -100.00% to 0.00% |

| Seed | Datasets | Versus Azure vote | Versus FLAML single |
| --- | --- | --- | --- |
| 42 | 9 | 2/2/5 | 3/3/3 |
| 137 | 9 | 3/2/4 | 1/2/6 |
| 2026 | 9 | 5/1/3 | 6/1/2 |

| Dataset | Metric | Hybrid | Azure vote | Improvement | Hybrid/vote fit spread |
| --- | --- | --- | --- | --- | --- |
| Moneyball | rmse | 24.277679 | 24.201016 | -0.32% | 0.15% |
| phoneme | roc_auc | 0.941319 | 0.926517 | 0.014802 | 0.05% |
| diamonds | rmse | 615.820151 | 563.874284 | -9.21% | 0.36% |
| elevators | rmse | 0.003182 | 0.002867 | -10.97% | 0.02% |
| eucalyptus | log_loss | 0.754626 | 0.791430 | 4.65% | 0.42% |
| GesturePhaseSegmentationProcessed | log_loss | 1.106879 | 1.064784 | -3.95% | 131.69% |
| PhishingWebsites | roc_auc | 0.991943 | 0.989669 | 0.002274 | 0.17% |
| jungle_chess_2pcs_raw_endgame_complete | log_loss | 0.421233 | 0.338416 | -24.47% | 0.09% |
| bank-marketing | roc_auc | 0.929183 | 0.928370 | 0.000813 | 14.28% |

The hybrid and Azure vote timing comparison covered 7 datasets within 5%. The practical record on that subset was 3/1/3.

The overall hybrid/vote fit spread was **21.26%**. The median warm prediction time ratio was **0.813**. A ratio below one favors the hybrid.

### Where the hybrid spent its time

Each fit must finish at least nine trials before it can stop. Search includes preprocessing. Finalization includes selection, full-data refits and cleanup. Fit times are means in seconds over successful fits. Trial counts are medians. The last column compares search alone with the nominal allowance before the controller adjusts for earlier fits.

| Dataset | Budget (s) | Trials hybrid / vote | Hybrid at minimum | Hybrid search (s) | Hybrid finalization (s) | Vote fit (s) | Hybrid search over budget |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Moneyball | 0.80 | 37.0 / 59.0 | 0/30 | 0.711 | 0.089 | 0.798 | 0/30 |
| phoneme | 0.80 | 12.0 / 25.0 | 6/30 | 0.521 | 0.280 | 0.802 | 0/30 |
| diamonds | 5.80 | 17.0 / 42.5 | 0/30 | 4.369 | 1.440 | 5.789 | 1/30 |
| elevators | 2.20 | 13.0 / 37.0 | 0/30 | 1.677 | 0.520 | 2.198 | 0/30 |
| eucalyptus | 0.80 | 22.0 / 34.0 | 0/30 | 0.624 | 0.176 | 0.797 | 0/30 |
| GesturePhaseSegmentationProcessed | 3.00 | 9.0 / 33.5 | 30/30 | 4.605 | 2.346 | 3.000 | 30/30 |
| PhishingWebsites | 1.40 | 12.0 / 29.0 | 0/30 | 1.015 | 0.383 | 1.395 | 0/30 |
| jungle_chess_2pcs_raw_endgame_complete | 2.60 | 13.0 / 36.0 | 1/30 | 1.922 | 0.677 | 2.602 | 0/30 |
| bank-marketing | 4.00 | 9.0 / 31.0 | 29/30 | 3.013 | 1.559 | 4.001 | 1/30 |

## Results by panel and allowance

The report averages seeds within each fold and then gives each fold equal weight. Dataset comparisons and ranks use complete dataset blocks. The fit-pair denominator shows how many cases were observed. On failures, the sensitivity analysis substitutes a prediction from training class priors or the training target mean.

Practical margins are 0.001 AUC and 1% relative loss. The larger margins are 0.005 AUC and 5% relative loss. When the reference loss is zero, a positive loss counts as a deterioration and the report gives the absolute loss change. The 10,000-draw bootstrap resamples whole datasets within metric and panel. Its interval estimates the proportion of practical wins minus losses.

### Later panel, 1× allowance

1 of 9 datasets met the four-method 5% timing threshold. The overall spread was 90.67%.

For hybrid versus Azure vote alone, the overall fit-time spread was 90.67%. Within the 3 datasets meeting the pairwise 5% threshold, the hybrid recorded **2/0/1** practical wins/ties/losses. The timing-matched column below uses the four-method threshold.

| Comparison | Observed fit pairs | Complete datasets | Raw W/T/L | Practical W/T/L | Larger margins W/T/L | 95% bootstrap interval | Timing-matched W/T/L | Failure sensitivity W/T/L |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Hybrid vs Azure vote | 270/270 | 9 | 8/0/1 | 8/0/1 | 6/2/1 | 33.33% to 100.00% | 1/0/0 | 8/0/1 |
| Hybrid vs FLAML single | 270/270 | 9 | 7/0/2 | 6/1/2 | 4/3/2 | 0.00% to 88.89% | 1/0/0 | 6/1/2 |
| Hybrid vs Stack | 270/270 | 9 | 9/0/0 | 9/0/0 | 9/0/0 | 100.00% to 100.00% | 1/0/0 | 9/0/0 |
| Azure vote vs FLAML single | 270/270 | 9 | 1/0/8 | 1/2/6 | 1/3/5 | -66.67% to -33.33% | 1/0/0 | 1/2/6 |
| Azure vote vs Stack | 270/270 | 9 | 6/0/3 | 5/1/3 | 5/4/0 | -22.22% to 66.67% | 1/0/0 | 5/1/3 |
| Stack vs FLAML single | 270/270 | 9 | 0/0/9 | 0/0/9 | 0/3/6 | -100.00% to -100.00% | 0/0/1 | 0/0/9 |
| Hybrid vs Caruana automatic gate | 270/270 | 9 | 8/0/1 | 8/0/1 | 6/2/1 | 33.33% to 100.00% | 1/0/0 | 8/0/1 |
| Hybrid vs Hybrid’s single winner | 270/270 | 9 | 9/0/0 | 5/4/0 | 1/8/0 | 22.22% to 88.89% | 1/0/0 | 5/4/0 |

| Method | Fit seconds | Overrun seconds | Valid fits | Failed fits | Fallbacks | Mean rank |
| --- | --- | --- | --- | --- | --- | --- |
| FLAML single | 321.43 | 9.17 | 270 | 0 | 0 | 1.89 |
| Stack | 350.26 | 127.41 | 270 | 0 | 0 | 3.67 |
| Azure vote | 321.40 | 13.26 | 270 | 0 | 0 | 3.11 |
| Hybrid | 612.81 | 428.13 | 270 | 0 | 12 | 1.33 |

### Later panel, 2× allowance

7 of 9 datasets met the four-method 5% timing threshold. The overall spread was 21.26%.

For hybrid versus Azure vote alone, the overall fit-time spread was 21.26%. Within the 7 datasets meeting the pairwise 5% threshold, the hybrid recorded **3/1/3** practical wins/ties/losses. The timing-matched column below uses the four-method threshold.

| Comparison | Observed fit pairs | Complete datasets | Raw W/T/L | Practical W/T/L | Larger margins W/T/L | 95% bootstrap interval | Timing-matched W/T/L | Failure sensitivity W/T/L |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Hybrid vs Azure vote | 270/270 | 9 | 4/0/5 | 3/2/4 | 1/5/3 | -55.56% to 33.33% | 3/1/3 | 3/2/4 |
| Hybrid vs FLAML single | 270/270 | 9 | 3/0/6 | 3/0/6 | 1/5/3 | -100.00% to 33.33% | 2/0/5 | 3/0/6 |
| Hybrid vs Stack | 270/270 | 9 | 6/0/3 | 5/3/1 | 3/5/1 | 22.22% to 66.67% | 4/2/1 | 5/3/1 |
| Azure vote vs FLAML single | 270/270 | 9 | 6/0/3 | 6/0/3 | 1/6/2 | -11.11% to 77.78% | 4/0/3 | 6/0/3 |
| Azure vote vs Stack | 270/270 | 9 | 6/0/3 | 6/1/2 | 4/4/1 | 0.00% to 88.89% | 4/1/2 | 6/1/2 |
| Stack vs FLAML single | 270/270 | 9 | 2/0/7 | 1/1/7 | 1/3/5 | -100.00% to -22.22% | 1/1/5 | 1/1/7 |
| Hybrid vs Caruana automatic gate | 270/270 | 9 | 4/0/5 | 3/2/4 | 1/5/3 | -55.56% to 33.33% | 3/1/3 | 3/2/4 |
| Hybrid vs Hybrid’s single winner | 270/270 | 9 | 9/0/0 | 7/2/0 | 1/8/0 | 55.56% to 100.00% | 6/1/0 | 7/2/0 |

| Method | Fit seconds | Overrun seconds | Valid fits | Failed fits | Fallbacks | Mean rank |
| --- | --- | --- | --- | --- | --- | --- |
| FLAML single | 642.62 | 18.54 | 270 | 0 | 0 | 2.22 |
| Stack | 641.82 | 46.67 | 270 | 0 | 0 | 3.11 |
| Azure vote | 641.48 | 27.83 | 270 | 0 | 0 | 2.11 |
| Hybrid | 777.87 | 275.40 | 270 | 0 | 28 | 2.56 |

### Later panel, 4× allowance

8 of 9 datasets met the four-method 5% timing threshold. The overall spread was 3.07%.

For hybrid versus Azure vote alone, the overall fit-time spread was 2.76%. Within the 8 datasets meeting the pairwise 5% threshold, the hybrid recorded **1/1/6** practical wins/ties/losses. The timing-matched column below uses the four-method threshold.

| Comparison | Observed fit pairs | Complete datasets | Raw W/T/L | Practical W/T/L | Larger margins W/T/L | 95% bootstrap interval | Timing-matched W/T/L | Failure sensitivity W/T/L |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Hybrid vs Azure vote | 270/270 | 9 | 1/0/8 | 1/1/7 | 0/6/3 | -100.00% to -33.33% | 1/1/6 | 1/1/7 |
| Hybrid vs FLAML single | 270/270 | 9 | 4/0/5 | 3/1/5 | 1/6/2 | -77.78% to 33.33% | 3/1/4 | 3/1/5 |
| Hybrid vs Stack | 270/270 | 9 | 5/0/4 | 5/1/3 | 1/7/1 | -33.33% to 77.78% | 5/1/2 | 5/1/3 |
| Azure vote vs FLAML single | 270/270 | 9 | 6/0/3 | 6/1/2 | 2/7/0 | -11.11% to 88.89% | 5/1/2 | 6/1/2 |
| Azure vote vs Stack | 270/270 | 9 | 7/0/2 | 6/2/1 | 5/4/0 | 11.11% to 88.89% | 5/2/1 | 6/2/1 |
| Stack vs FLAML single | 270/270 | 9 | 2/0/7 | 1/3/5 | 1/7/1 | -88.89% to 0.00% | 1/3/4 | 1/3/5 |
| Hybrid vs Caruana automatic gate | 270/270 | 9 | 1/0/8 | 1/1/7 | 0/6/3 | -100.00% to -33.33% | 1/1/6 | 1/1/7 |
| Hybrid vs Hybrid’s single winner | 270/270 | 9 | 9/0/0 | 7/2/0 | 1/8/0 | 55.56% to 100.00% | 7/1/0 | 7/2/0 |

| Method | Fit seconds | Overrun seconds | Valid fits | Failed fits | Fallbacks | Mean rank |
| --- | --- | --- | --- | --- | --- | --- |
| FLAML single | 1285.22 | 39.28 | 270 | 0 | 0 | 2.33 |
| Stack | 1282.56 | 87.63 | 270 | 0 | 0 | 3.11 |
| Azure vote | 1286.44 | 55.88 | 270 | 0 | 0 | 1.67 |
| Hybrid | 1321.99 | 181.90 | 270 | 0 | 21 | 2.89 |

### Original panel, original allowance

18 of 20 datasets met the four-method 5% timing threshold. The overall spread was 2.52%.

For hybrid versus Azure vote alone, the overall fit-time spread was 2.38%. Within the 18 datasets meeting the pairwise 5% threshold, the hybrid recorded **6/6/6** practical wins/ties/losses. The timing-matched column below uses the four-method threshold.

| Comparison | Observed fit pairs | Complete datasets | Raw W/T/L | Practical W/T/L | Larger margins W/T/L | 95% bootstrap interval | Timing-matched W/T/L | Failure sensitivity W/T/L |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Hybrid vs Azure vote | 600/600 | 20 | 11/0/9 | 8/6/6 | 6/12/2 | -20.00% to 35.00% | 6/6/6 | 8/6/6 |
| Hybrid vs FLAML single | 600/600 | 20 | 16/0/4 | 11/8/1 | 8/12/0 | 25.00% to 70.00% | 9/8/1 | 11/8/1 |
| Hybrid vs Stack | 600/600 | 20 | 14/0/6 | 10/6/4 | 6/10/4 | -5.00% to 65.00% | 8/6/4 | 10/6/4 |
| Azure vote vs FLAML single | 600/600 | 20 | 18/0/2 | 13/6/1 | 4/16/0 | 35.00% to 85.00% | 12/5/1 | 13/6/1 |
| Azure vote vs Stack | 600/600 | 20 | 15/0/5 | 11/5/4 | 7/9/4 | 5.00% to 65.00% | 9/5/4 | 11/5/4 |
| Stack vs FLAML single | 600/600 | 20 | 8/0/12 | 6/5/9 | 4/11/5 | -50.00% to 20.00% | 6/5/7 | 6/5/9 |
| Hybrid vs Caruana automatic gate | 600/600 | 20 | 11/0/9 | 8/6/6 | 6/12/2 | -20.00% to 35.00% | 6/6/6 | 8/6/6 |
| Hybrid vs Hybrid’s single winner | 600/600 | 20 | 19/0/1 | 16/4/0 | 7/13/0 | 60.00% to 95.00% | 14/4/0 | 16/4/0 |

| Method | Fit seconds | Overrun seconds | Valid fits | Failed fits | Fallbacks | Mean rank |
| --- | --- | --- | --- | --- | --- | --- |
| FLAML single | 1152.02 | 45.78 | 600 | 0 | 0 | 3.10 |
| Stack | 1151.49 | 110.99 | 600 | 0 | 0 | 3.05 |
| Azure vote | 1153.08 | 56.49 | 600 | 0 | 0 | 1.90 |
| Hybrid | 1180.50 | 129.10 | 600 | 0 | 30 | 1.95 |

## Primary inference and model resources

Ratios use the same test batch within each fold and seed. The latency gate takes each dataset’s median warm ratio and then the median across datasets. First prediction follows serialization for the model size measurement. Peak RSS is the worker’s absolute memory use during fit, including memory it already held.

| Dataset | Hybrid/vote first batch median / p90 | Hybrid/vote warm batch median / p90 | Model KiB median, hybrid / vote | Fit peak MiB p90, hybrid / vote |
| --- | --- | --- | --- | --- |
| Moneyball | 0.59 / 0.95 | 0.58 / 0.92 | 709.9 / 502.6 | 255.7 / 260.5 |
| phoneme | 0.86 / 1.17 | 0.83 / 1.11 | 405.4 / 100.4 | 256.1 / 255.6 |
| diamonds | 0.84 / 1.21 | 0.81 / 1.16 | 1266.2 / 2724.6 | 258.8 / 263.0 |
| elevators | 0.83 / 1.25 | 0.78 / 1.35 | 492.3 / 257.2 | 262.4 / 271.5 |
| eucalyptus | 0.90 / 1.35 | 0.92 / 1.35 | 542.9 / 168.7 | 260.5 / 255.5 |
| GesturePhaseSegmentationProcessed | 0.94 / 1.31 | 1.05 / 1.41 | 915.6 / 436.2 | 261.1 / 249.9 |
| PhishingWebsites | 0.83 / 1.19 | 0.81 / 1.15 | 421.6 / 155.8 | 255.4 / 255.4 |
| jungle_chess_2pcs_raw_endgame_complete | 1.51 / 2.22 | 1.71 / 2.45 | 971.4 / 252.2 | 254.5 / 254.5 |
| bank-marketing | 0.74 / 0.99 | 0.70 / 0.87 | 410.8 / 272.1 | 244.6 / 252.7 |

Across these panels, 0 fitted hybrid votes omitted the native search winner. The selector normalizes probability rows before scoring standalone candidates. Tiny changes can break exact ties in ROC AUC, so the first greedy selection can differ from FLAML’s winner.

## Published stress cases

The previously replayed Car cases were folds 2 and 3 at seed 42. The table shows log loss on those same cases under this timing protocol. [Published replay](../../multiseed/REPORT.md)

| Case | FLAML single | Stack | Azure vote | Hybrid |
| --- | --- | --- | --- | --- |
| Fold 2 | 0.038989 | 0.045406 | 0.177077 | 0.036935 |
| Fold 3 | 6.249552 | 0.095048 | 0.189458 | 0.051859 |

The maximum observed Car log loss was 12.518076 for FLAML single, 0.126339 for Stack, 0.291704 for Azure vote, 0.249172 for Hybrid.

The official PhishingWebsites folds have 7,564 of 11,055 test rows with matching predictor vectors in training. Hybrid’s AUC difference against Azure vote was 0.002274. The sensitivity excluding this task gives a practical record of 2/2/4 against Azure vote. [Input audit](../../validation/data_checks.csv)

## Reproduction

The raw fit records include trial, validation, timing and prediction metadata. The per-case table contains one row per paired fold and seed. The numeric summary contains the resource measurements for every dataset, larger-margin intervals, per-seed results and failure details. [Raw fits](runs.json) · [Paired cases](paired.csv) · [Numeric summary](summary.json)

Summary SHA-256 `5c5ac14c8c0f34fc2876c01a93ac78e5f0f7d3e70e98edf671d0109337459884`
