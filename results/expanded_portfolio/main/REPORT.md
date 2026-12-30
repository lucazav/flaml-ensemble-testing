# Six versus three cost-constrained Caruana warm starts

The audit verified 4,230 independent fits in 1,410 paired cases, including 0 fit or prediction failures.

All arms use the original raw Azure-style Caruana vote, FLAML's CFO search, and a common six-trial minimum. The three-start arm uses the first cycle from `cost-v1`. The six-start arm uses that same cycle followed by the development-selected cycle from `cost-six`. CFO uses FLAML's own starting points. The primary comparison is six versus three starts on the later tasks at 2×. The study is explanatory because these tasks were used in earlier experiments.

W/T/L lists wins, ties and losses for the first arm. The analysis averages seeds within folds and folds within tasks, then weights tasks equally. Practical margins are 0.001 AUC and 1% relative loss. The larger margins are 0.005 AUC and 5% relative loss. The raw tie tolerance is 1e-10. The 10,000-draw bootstrap with seed 701 resamples tasks within metric and panel and estimates the net practical win proportion. Failure sensitivity substitutes the training class priors or target mean. The numeric summary includes per-seed results and larger-margin intervals.

Fit time charges search, selection and full-data refits, including time spent on failed attempts. The signed fit ratio is the first arm's cumulative fit time divided by the second's, minus one. Spread is the longer time divided by the shorter, minus one. A time match requires complete scores, at most 5% spread on every included task and at most 2% spread across those tasks. Warm-start trial times are cumulative FLAML trial durations within the search. Trial and resource medians aggregate per-task medians. Resource ratios report the median and 90th percentile across tasks.

## Later tasks at 2× (primary)

| Comparison | Scope | Tasks | Fit pairs | Raw W/T/L | Practical W/T/L | Larger margin W/T/L | Net practical wins 95% CI | Signed fit ratio | Pooled spread | Matched |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Six starts vs Three starts | All exact pairs | 9/9 | 270/270 | 3/0/6 | 3/2/4 | 1/6/2 | -33.33% to 11.11% | -0.23% | 0.24% | Yes |
| Six starts vs Three starts | Within 5% on each task | 9/9 | 270/270 | 3/0/6 | 3/2/4 | 1/6/2 | -33.33% to 11.11% | -0.23% | 0.24% | Yes |
| Six starts vs CFO | All exact pairs | 9/9 | 270/270 | 7/0/2 | 7/0/2 | 1/6/2 | 33.33% to 100.00% | 0.17% | 0.17% | Yes |
| Six starts vs CFO | Within 5% on each task | 9/9 | 270/270 | 7/0/2 | 7/0/2 | 1/6/2 | 33.33% to 100.00% | 0.17% | 0.17% | Yes |
| Three starts vs CFO | All exact pairs | 9/9 | 270/270 | 6/0/3 | 5/3/1 | 1/8/0 | 22.22% to 66.67% | 0.40% | 0.40% | Yes |
| Three starts vs CFO | Within 5% on each task | 9/9 | 270/270 | 6/0/3 | 5/3/1 | 1/8/0 | 22.22% to 66.67% | 0.40% | 0.40% | Yes |

| Comparison | Scope | Metric | Tasks | Median improvement | Zero loss references | Practical W/T/L | Net practical wins 95% CI |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Six starts vs Three starts | All exact pairs | roc_auc | 3 | -0.00177 | 0 | 0/1/2 | -100.00% to 0.00% |
| Six starts vs Three starts | All exact pairs | log_loss | 3 | -8.59% | 0 | 0/1/2 | -100.00% to 0.00% |
| Six starts vs Three starts | All exact pairs | rmse | 3 | 4.09% | 0 | 3/0/0 | 100.00% to 100.00% |
| Six starts vs Three starts | Within 5% | roc_auc | 3 | -0.00177 | 0 | 0/1/2 | -100.00% to 0.00% |
| Six starts vs Three starts | Within 5% | log_loss | 3 | -8.59% | 0 | 0/1/2 | -100.00% to 0.00% |
| Six starts vs Three starts | Within 5% | rmse | 3 | 4.09% | 0 | 3/0/0 | 100.00% to 100.00% |
| Six starts vs CFO | All exact pairs | roc_auc | 3 | 0.00158 | 0 | 3/0/0 | 100.00% to 100.00% |
| Six starts vs CFO | All exact pairs | log_loss | 3 | -5.29% | 0 | 1/0/2 | -100.00% to 100.00% |
| Six starts vs CFO | All exact pairs | rmse | 3 | 3.41% | 0 | 3/0/0 | 100.00% to 100.00% |
| Six starts vs CFO | Within 5% | roc_auc | 3 | 0.00158 | 0 | 3/0/0 | 100.00% to 100.00% |
| Six starts vs CFO | Within 5% | log_loss | 3 | -5.29% | 0 | 1/0/2 | -100.00% to 100.00% |
| Six starts vs CFO | Within 5% | rmse | 3 | 3.41% | 0 | 3/0/0 | 100.00% to 100.00% |
| Three starts vs CFO | All exact pairs | roc_auc | 3 | 0.00316 | 0 | 3/0/0 | 100.00% to 100.00% |
| Three starts vs CFO | All exact pairs | log_loss | 3 | 3.04% | 0 | 2/1/0 | 0.00% to 100.00% |
| Three starts vs CFO | All exact pairs | rmse | 3 | -0.68% | 0 | 0/2/1 | -100.00% to 0.00% |
| Three starts vs CFO | Within 5% | roc_auc | 3 | 0.00316 | 0 | 3/0/0 | 100.00% to 100.00% |
| Three starts vs CFO | Within 5% | log_loss | 3 | 3.04% | 0 | 2/1/0 | 0.00% to 100.00% |
| Three starts vs CFO | Within 5% | rmse | 3 | -0.68% | 0 | 0/2/1 | -100.00% to 0.00% |

### Fit time and resources

| Arm | Scored fits | Fit/prediction failures | Fit s | Targets s | Search s | Post-search s | Selection s | Native refit s | Extra refits s | Overrun s | Over target | Over nominal | Search over nominal |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| CFO | 270/270 | 0/0 | 641.60 | 628.92 | 442.54 | 199.06 | 94.10 | 19.78 | 85.04 | 30.85 | 152 | 135 | 1 |
| Three starts | 270/270 | 0/0 | 644.19 | 624.87 | 463.93 | 180.27 | 62.79 | 27.34 | 90.00 | 38.75 | 154 | 132 | 0 |
| Six starts | 270/270 | 0/0 | 642.68 | 619.58 | 447.47 | 195.21 | 54.96 | 24.85 | 115.27 | 37.89 | 155 | 116 | 2 |

| Arm | At six trials | At trial cap | Trials | Warm-start trials | CFO trials | Candidates | Warm-start trial s | Second-cycle trial s | Active members | Model bytes | Process peak RSS bytes | First prediction s | Repeated prediction s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| CFO | 0/270 | 0 | 41.0 | 0.0 | 41.0 | 41.0 | 0.00 | 0.00 | 5.5 | 580288.5 | 355082240.0 | 0.011913 | 0.011473 |
| Three starts | 0/270 | 0 | 31.0 | 3.0 | 28.0 | 31.0 | 34.37 | 0.00 | 6.0 | 1143901.0 | 430424064.0 | 0.017527 | 0.017150 |
| Six starts | 0/270 | 0 | 26.0 | 6.0 | 20.0 | 26.0 | 71.66 | 37.44 | 6.0 | 879956.0 | 430485504.0 | 0.015474 | 0.014401 |

| Arm | Votes scored | Votes using a second-cycle point | Votes using both starts of a family | Votes with distinct configurations from one family |
| --- | --- | --- | --- | --- |
| CFO | 270 | 0 | 0 | 248 |
| Three starts | 270 | 0 | 0 | 236 |
| Six starts | 270 | 20 | 1 | 238 |

| Comparison | Member ratio | Model byte ratio | Peak RSS ratio | First prediction ratio | Repeated prediction ratio |
| --- | --- | --- | --- | --- | --- |
| Six starts vs Three starts | 1.000 / 1.155 | 0.716 / 1.065 | 1.000 / 1.546 | 0.965 / 1.032 | 0.981 / 1.037 |
| Six starts vs CFO | 1.000 / 1.283 | 2.120 / 3.288 | 1.215 / 1.479 | 1.203 / 1.505 | 1.102 / 1.644 |
| Three starts vs CFO | 1.000 / 1.233 | 2.430 / 4.305 | 1.212 / 1.581 | 1.256 / 1.521 | 1.210 / 1.624 |

### Failure sensitivity

| Comparison | Scope | Tasks | Raw W/T/L | Practical W/T/L | Larger margin W/T/L | Net practical wins 95% CI |
| --- | --- | --- | --- | --- | --- | --- |
| Six starts vs Three starts | All tasks | 9/9 | 3/0/6 | 3/2/4 | 1/6/2 | -33.33% to 11.11% |
| Six starts vs Three starts | Within 5% on each task | 9/9 | 3/0/6 | 3/2/4 | 1/6/2 | -33.33% to 11.11% |
| Six starts vs CFO | All tasks | 9/9 | 7/0/2 | 7/0/2 | 1/6/2 | 33.33% to 100.00% |
| Six starts vs CFO | Within 5% on each task | 9/9 | 7/0/2 | 7/0/2 | 1/6/2 | 33.33% to 100.00% |
| Three starts vs CFO | All tasks | 9/9 | 6/0/3 | 5/3/1 | 1/8/0 | 22.22% to 66.67% |
| Three starts vs CFO | Within 5% on each task | 9/9 | 6/0/3 | 5/3/1 | 1/8/0 | 22.22% to 66.67% |

| Mean rank scope | Tasks | CFO | Three starts | Six starts |
| --- | --- | --- | --- | --- |
| observed | 9 | 2.44 | 1.67 | 1.89 |
| failure sensitivity | 9 | 2.44 | 1.67 | 1.89 |

## Original tasks at the original allowances

| Comparison | Scope | Tasks | Fit pairs | Raw W/T/L | Practical W/T/L | Larger margin W/T/L | Net practical wins 95% CI | Signed fit ratio | Pooled spread | Matched |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Six starts vs Three starts | All exact pairs | 20/20 | 600/600 | 11/0/9 | 5/11/4 | 0/20/0 | -25.00% to 30.00% | -0.05% | 0.05% | Yes |
| Six starts vs Three starts | Within 5% on each task | 20/20 | 600/600 | 11/0/9 | 5/11/4 | 0/20/0 | -25.00% to 30.00% | -0.05% | 0.05% | Yes |
| Six starts vs CFO | All exact pairs | 20/20 | 600/600 | 18/0/2 | 12/8/0 | 6/14/0 | 40.00% to 80.00% | 0.17% | 0.17% | Yes |
| Six starts vs CFO | Within 5% on each task | 20/20 | 600/600 | 18/0/2 | 12/8/0 | 6/14/0 | 40.00% to 80.00% | 0.17% | 0.17% | Yes |
| Three starts vs CFO | All exact pairs | 20/20 | 600/600 | 16/0/4 | 10/9/1 | 4/16/0 | 25.00% to 65.00% | 0.22% | 0.22% | Yes |
| Three starts vs CFO | Within 5% on each task | 20/20 | 600/600 | 16/0/4 | 10/9/1 | 4/16/0 | 25.00% to 65.00% | 0.22% | 0.22% | Yes |

| Comparison | Scope | Metric | Tasks | Median improvement | Zero loss references | Practical W/T/L | Net practical wins 95% CI |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Six starts vs Three starts | All exact pairs | roc_auc | 6 | 0.00035 | 0 | 2/3/1 | -33.33% to 66.67% |
| Six starts vs Three starts | All exact pairs | log_loss | 6 | -0.57% | 0 | 0/4/2 | -66.67% to 0.00% |
| Six starts vs Three starts | All exact pairs | rmse | 8 | 0.73% | 0 | 3/4/1 | -25.00% to 62.50% |
| Six starts vs Three starts | Within 5% | roc_auc | 6 | 0.00035 | 0 | 2/3/1 | -33.33% to 66.67% |
| Six starts vs Three starts | Within 5% | log_loss | 6 | -0.57% | 0 | 0/4/2 | -66.67% to 0.00% |
| Six starts vs Three starts | Within 5% | rmse | 8 | 0.73% | 0 | 3/4/1 | -25.00% to 62.50% |
| Six starts vs CFO | All exact pairs | roc_auc | 6 | 0.00425 | 0 | 4/2/0 | 33.33% to 100.00% |
| Six starts vs CFO | All exact pairs | log_loss | 6 | 6.16% | 0 | 4/2/0 | 33.33% to 100.00% |
| Six starts vs CFO | All exact pairs | rmse | 8 | 1.01% | 0 | 4/4/0 | 12.50% to 87.50% |
| Six starts vs CFO | Within 5% | roc_auc | 6 | 0.00425 | 0 | 4/2/0 | 33.33% to 100.00% |
| Six starts vs CFO | Within 5% | log_loss | 6 | 6.16% | 0 | 4/2/0 | 33.33% to 100.00% |
| Six starts vs CFO | Within 5% | rmse | 8 | 1.01% | 0 | 4/4/0 | 12.50% to 87.50% |
| Three starts vs CFO | All exact pairs | roc_auc | 6 | 0.00232 | 0 | 5/1/0 | 50.00% to 100.00% |
| Three starts vs CFO | All exact pairs | log_loss | 6 | 7.27% | 0 | 4/2/0 | 33.33% to 100.00% |
| Three starts vs CFO | All exact pairs | rmse | 8 | 0.11% | 0 | 1/6/1 | -37.50% to 37.50% |
| Three starts vs CFO | Within 5% | roc_auc | 6 | 0.00232 | 0 | 5/1/0 | 50.00% to 100.00% |
| Three starts vs CFO | Within 5% | log_loss | 6 | 7.27% | 0 | 4/2/0 | 33.33% to 100.00% |
| Three starts vs CFO | Within 5% | rmse | 8 | 0.11% | 0 | 1/6/1 | -37.50% to 37.50% |

### Fit time and resources

| Arm | Scored fits | Fit/prediction failures | Fit s | Targets s | Search s | Post-search s | Selection s | Native refit s | Extra refits s | Overrun s | Over target | Over nominal | Search over nominal |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| CFO | 600/600 | 0/0 | 1151.78 | 1119.79 | 824.27 | 327.51 | 141.49 | 38.09 | 147.55 | 70.44 | 316 | 286 | 5 |
| Three starts | 600/600 | 0/0 | 1154.31 | 1129.74 | 848.67 | 305.64 | 121.23 | 34.03 | 150.03 | 50.27 | 334 | 298 | 1 |
| Six starts | 600/600 | 0/0 | 1153.69 | 1130.81 | 867.01 | 286.67 | 119.51 | 26.07 | 140.75 | 43.77 | 340 | 276 | 2 |

| Arm | At six trials | At trial cap | Trials | Warm-start trials | CFO trials | Candidates | Warm-start trial s | Second-cycle trial s | Active members | Model bytes | Process peak RSS bytes | First prediction s | Repeated prediction s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| CFO | 0/600 | 11 | 63.5 | 0.0 | 63.5 | 50.0 | 0.00 | 0.00 | 7.0 | 257490.2 | 609751040.0 | 0.008891 | 0.008320 |
| Three starts | 0/600 | 1 | 50.5 | 3.0 | 47.5 | 50.0 | 30.32 | 0.00 | 7.0 | 655802.2 | 608911360.0 | 0.009391 | 0.009077 |
| Six starts | 0/600 | 1 | 49.2 | 6.0 | 43.2 | 49.0 | 59.76 | 29.79 | 7.0 | 639215.5 | 471448576.0 | 0.010740 | 0.009846 |

| Arm | Votes scored | Votes using a second-cycle point | Votes using both starts of a family | Votes with distinct configurations from one family |
| --- | --- | --- | --- | --- |
| CFO | 600 | 0 | 0 | 572 |
| Three starts | 600 | 0 | 0 | 581 |
| Six starts | 600 | 90 | 5 | 585 |

| Comparison | Member ratio | Model byte ratio | Peak RSS ratio | First prediction ratio | Repeated prediction ratio |
| --- | --- | --- | --- | --- | --- |
| Six starts vs Three starts | 1.000 / 1.144 | 0.955 / 1.097 | 0.816 / 2.056 | 1.000 / 1.048 | 0.994 / 1.048 |
| Six starts vs CFO | 1.000 / 1.134 | 1.913 / 2.496 | 0.743 / 2.056 | 1.109 / 1.197 | 1.080 / 1.196 |
| Three starts vs CFO | 1.000 / 1.121 | 2.138 / 3.774 | 0.877 / 2.042 | 1.060 / 1.260 | 1.074 / 1.279 |

### Failure sensitivity

| Comparison | Scope | Tasks | Raw W/T/L | Practical W/T/L | Larger margin W/T/L | Net practical wins 95% CI |
| --- | --- | --- | --- | --- | --- | --- |
| Six starts vs Three starts | All tasks | 20/20 | 11/0/9 | 5/11/4 | 0/20/0 | -25.00% to 30.00% |
| Six starts vs Three starts | Within 5% on each task | 20/20 | 11/0/9 | 5/11/4 | 0/20/0 | -25.00% to 30.00% |
| Six starts vs CFO | All tasks | 20/20 | 18/0/2 | 12/8/0 | 6/14/0 | 40.00% to 80.00% |
| Six starts vs CFO | Within 5% on each task | 20/20 | 18/0/2 | 12/8/0 | 6/14/0 | 40.00% to 80.00% |
| Three starts vs CFO | All tasks | 20/20 | 16/0/4 | 10/9/1 | 4/16/0 | 25.00% to 65.00% |
| Three starts vs CFO | Within 5% on each task | 20/20 | 16/0/4 | 10/9/1 | 4/16/0 | 25.00% to 65.00% |

| Mean rank scope | Tasks | CFO | Three starts | Six starts |
| --- | --- | --- | --- | --- |
| observed | 20 | 2.70 | 1.75 | 1.55 |
| failure sensitivity | 20 | 2.70 | 1.75 | 1.55 |

## Later tasks at 1×

| Comparison | Scope | Tasks | Fit pairs | Raw W/T/L | Practical W/T/L | Larger margin W/T/L | Net practical wins 95% CI | Signed fit ratio | Pooled spread | Matched |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Six starts vs Three starts | All exact pairs | 9/9 | 270/270 | 4/0/5 | 3/3/3 | 0/8/1 | -44.44% to 44.44% | -0.12% | 0.12% | Yes |
| Six starts vs Three starts | Within 5% on each task | 9/9 | 270/270 | 4/0/5 | 3/3/3 | 0/8/1 | -44.44% to 44.44% | -0.12% | 0.12% | Yes |
| Six starts vs CFO | All exact pairs | 9/9 | 270/270 | 7/0/2 | 7/0/2 | 5/4/0 | 33.33% to 100.00% | -0.09% | 0.09% | Yes |
| Six starts vs CFO | Within 5% on each task | 9/9 | 270/270 | 7/0/2 | 7/0/2 | 5/4/0 | 33.33% to 100.00% | -0.09% | 0.09% | Yes |
| Three starts vs CFO | All exact pairs | 9/9 | 270/270 | 7/0/2 | 7/2/0 | 3/6/0 | 55.56% to 100.00% | 0.03% | 0.03% | Yes |
| Three starts vs CFO | Within 5% on each task | 9/9 | 270/270 | 7/0/2 | 7/2/0 | 3/6/0 | 55.56% to 100.00% | 0.03% | 0.03% | Yes |

| Comparison | Scope | Metric | Tasks | Median improvement | Zero loss references | Practical W/T/L | Net practical wins 95% CI |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Six starts vs Three starts | All exact pairs | roc_auc | 3 | -0.00011 | 0 | 1/2/0 | 0.00% to 100.00% |
| Six starts vs Three starts | All exact pairs | log_loss | 3 | -4.66% | 0 | 0/1/2 | -100.00% to 0.00% |
| Six starts vs Three starts | All exact pairs | rmse | 3 | 3.81% | 0 | 2/0/1 | -100.00% to 100.00% |
| Six starts vs Three starts | Within 5% | roc_auc | 3 | -0.00011 | 0 | 1/2/0 | 0.00% to 100.00% |
| Six starts vs Three starts | Within 5% | log_loss | 3 | -4.66% | 0 | 0/1/2 | -100.00% to 0.00% |
| Six starts vs Three starts | Within 5% | rmse | 3 | 3.81% | 0 | 2/0/1 | -100.00% to 100.00% |
| Six starts vs CFO | All exact pairs | roc_auc | 3 | 0.00531 | 0 | 3/0/0 | 100.00% to 100.00% |
| Six starts vs CFO | All exact pairs | log_loss | 3 | -1.58% | 0 | 1/0/2 | -100.00% to 100.00% |
| Six starts vs CFO | All exact pairs | rmse | 3 | 5.18% | 0 | 3/0/0 | 100.00% to 100.00% |
| Six starts vs CFO | Within 5% | roc_auc | 3 | 0.00531 | 0 | 3/0/0 | 100.00% to 100.00% |
| Six starts vs CFO | Within 5% | log_loss | 3 | -1.58% | 0 | 1/0/2 | -100.00% to 100.00% |
| Six starts vs CFO | Within 5% | rmse | 3 | 5.18% | 0 | 3/0/0 | 100.00% to 100.00% |
| Three starts vs CFO | All exact pairs | roc_auc | 3 | 0.00398 | 0 | 3/0/0 | 100.00% to 100.00% |
| Three starts vs CFO | All exact pairs | log_loss | 3 | 3.98% | 0 | 2/1/0 | 0.00% to 100.00% |
| Three starts vs CFO | All exact pairs | rmse | 3 | 2.22% | 0 | 2/1/0 | 0.00% to 100.00% |
| Three starts vs CFO | Within 5% | roc_auc | 3 | 0.00398 | 0 | 3/0/0 | 100.00% to 100.00% |
| Three starts vs CFO | Within 5% | log_loss | 3 | 3.98% | 0 | 2/1/0 | 0.00% to 100.00% |
| Three starts vs CFO | Within 5% | rmse | 3 | 2.22% | 0 | 2/1/0 | 0.00% to 100.00% |

### Fit time and resources

| Arm | Scored fits | Fit/prediction failures | Fit s | Targets s | Search s | Post-search s | Selection s | Native refit s | Extra refits s | Overrun s | Over target | Over nominal | Search over nominal |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| CFO | 270/270 | 0/0 | 321.89 | 313.78 | 216.75 | 105.14 | 53.51 | 13.68 | 37.83 | 14.78 | 151 | 124 | 0 |
| Three starts | 270/270 | 0/0 | 321.99 | 313.22 | 221.94 | 100.05 | 33.46 | 21.10 | 45.37 | 18.37 | 157 | 136 | 0 |
| Six starts | 270/270 | 0/0 | 321.60 | 309.89 | 205.64 | 115.96 | 28.63 | 28.77 | 58.44 | 21.16 | 157 | 128 | 0 |

| Arm | At six trials | At trial cap | Trials | Warm-start trials | CFO trials | Candidates | Warm-start trial s | Second-cycle trial s | Active members | Model bytes | Process peak RSS bytes | First prediction s | Repeated prediction s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| CFO | 0/270 | 0 | 24.0 | 0.0 | 24.0 | 24.0 | 0.00 | 0.00 | 4.0 | 142183.5 | 432795648.0 | 0.008041 | 0.007172 |
| Three starts | 6/270 | 0 | 14.0 | 3.0 | 11.0 | 14.0 | 34.15 | 0.00 | 4.5 | 455014.5 | 609751040.0 | 0.011497 | 0.010613 |
| Six starts | 22/270 | 0 | 13.0 | 6.0 | 7.0 | 13.0 | 70.92 | 37.13 | 5.0 | 350089.5 | 609730560.0 | 0.012495 | 0.011296 |

| Arm | Votes scored | Votes using a second-cycle point | Votes using both starts of a family | Votes with distinct configurations from one family |
| --- | --- | --- | --- | --- |
| CFO | 270 | 0 | 0 | 219 |
| Three starts | 270 | 0 | 0 | 191 |
| Six starts | 270 | 99 | 35 | 205 |

| Comparison | Member ratio | Model byte ratio | Peak RSS ratio | First prediction ratio | Repeated prediction ratio |
| --- | --- | --- | --- | --- | --- |
| Six starts vs Three starts | 1.000 / 2.200 | 0.869 / 1.100 | 0.710 / 1.816 | 1.004 / 1.070 | 0.999 / 1.108 |
| Six starts vs CFO | 1.000 / 1.533 | 2.607 / 4.749 | 1.254 / 2.590 | 1.122 / 1.266 | 1.127 / 1.335 |
| Three starts vs CFO | 0.857 / 1.150 | 3.951 / 6.863 | 1.409 / 2.154 | 1.073 / 1.366 | 1.078 / 1.441 |

### Failure sensitivity

| Comparison | Scope | Tasks | Raw W/T/L | Practical W/T/L | Larger margin W/T/L | Net practical wins 95% CI |
| --- | --- | --- | --- | --- | --- | --- |
| Six starts vs Three starts | All tasks | 9/9 | 4/0/5 | 3/3/3 | 0/8/1 | -44.44% to 44.44% |
| Six starts vs Three starts | Within 5% on each task | 9/9 | 4/0/5 | 3/3/3 | 0/8/1 | -44.44% to 44.44% |
| Six starts vs CFO | All tasks | 9/9 | 7/0/2 | 7/0/2 | 5/4/0 | 33.33% to 100.00% |
| Six starts vs CFO | Within 5% on each task | 9/9 | 7/0/2 | 7/0/2 | 5/4/0 | 33.33% to 100.00% |
| Three starts vs CFO | All tasks | 9/9 | 7/0/2 | 7/2/0 | 3/6/0 | 55.56% to 100.00% |
| Three starts vs CFO | Within 5% on each task | 9/9 | 7/0/2 | 7/2/0 | 3/6/0 | 55.56% to 100.00% |

| Mean rank scope | Tasks | CFO | Three starts | Six starts |
| --- | --- | --- | --- | --- |
| observed | 9 | 2.56 | 1.67 | 1.78 |
| failure sensitivity | 9 | 2.56 | 1.67 | 1.78 |

## Later tasks at 4×

| Comparison | Scope | Tasks | Fit pairs | Raw W/T/L | Practical W/T/L | Larger margin W/T/L | Net practical wins 95% CI | Signed fit ratio | Pooled spread | Matched |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Six starts vs Three starts | All exact pairs | 9/9 | 270/270 | 5/0/4 | 3/4/2 | 0/9/0 | -22.22% to 44.44% | 0.20% | 0.20% | Yes |
| Six starts vs Three starts | Within 5% on each task | 9/9 | 270/270 | 5/0/4 | 3/4/2 | 0/9/0 | -22.22% to 44.44% | 0.20% | 0.20% | Yes |
| Six starts vs CFO | All exact pairs | 9/9 | 270/270 | 6/0/3 | 3/4/2 | 0/7/2 | -22.22% to 55.56% | -0.06% | 0.06% | Yes |
| Six starts vs CFO | Within 5% on each task | 9/9 | 270/270 | 6/0/3 | 3/4/2 | 0/7/2 | -22.22% to 55.56% | -0.06% | 0.06% | Yes |
| Three starts vs CFO | All exact pairs | 9/9 | 270/270 | 3/0/6 | 1/6/2 | 0/8/1 | -33.33% to 33.33% | -0.26% | 0.26% | Yes |
| Three starts vs CFO | Within 5% on each task | 9/9 | 270/270 | 3/0/6 | 1/6/2 | 0/8/1 | -33.33% to 33.33% | -0.26% | 0.26% | Yes |

| Comparison | Scope | Metric | Tasks | Median improvement | Zero loss references | Practical W/T/L | Net practical wins 95% CI |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Six starts vs Three starts | All exact pairs | roc_auc | 3 | -0.00015 | 0 | 1/2/0 | 0.00% to 100.00% |
| Six starts vs Three starts | All exact pairs | log_loss | 3 | -1.06% | 0 | 0/1/2 | -100.00% to 0.00% |
| Six starts vs Three starts | All exact pairs | rmse | 3 | 1.77% | 0 | 2/1/0 | 0.00% to 100.00% |
| Six starts vs Three starts | Within 5% | roc_auc | 3 | -0.00015 | 0 | 1/2/0 | 0.00% to 100.00% |
| Six starts vs Three starts | Within 5% | log_loss | 3 | -1.06% | 0 | 0/1/2 | -100.00% to 0.00% |
| Six starts vs Three starts | Within 5% | rmse | 3 | 1.77% | 0 | 2/1/0 | 0.00% to 100.00% |
| Six starts vs CFO | All exact pairs | roc_auc | 3 | 0.00012 | 0 | 0/3/0 | 0.00% to 0.00% |
| Six starts vs CFO | All exact pairs | log_loss | 3 | -5.53% | 0 | 1/0/2 | -100.00% to 100.00% |
| Six starts vs CFO | All exact pairs | rmse | 3 | 1.52% | 0 | 2/1/0 | 0.00% to 100.00% |
| Six starts vs CFO | Within 5% | roc_auc | 3 | 0.00012 | 0 | 0/3/0 | 0.00% to 0.00% |
| Six starts vs CFO | Within 5% | log_loss | 3 | -5.53% | 0 | 1/0/2 | -100.00% to 100.00% |
| Six starts vs CFO | Within 5% | rmse | 3 | 1.52% | 0 | 2/1/0 | 0.00% to 100.00% |
| Three starts vs CFO | All exact pairs | roc_auc | 3 | 0.00010 | 0 | 0/3/0 | 0.00% to 0.00% |
| Three starts vs CFO | All exact pairs | log_loss | 3 | -2.55% | 0 | 1/0/2 | -100.00% to 100.00% |
| Three starts vs CFO | All exact pairs | rmse | 3 | -0.37% | 0 | 0/3/0 | 0.00% to 0.00% |
| Three starts vs CFO | Within 5% | roc_auc | 3 | 0.00010 | 0 | 0/3/0 | 0.00% to 0.00% |
| Three starts vs CFO | Within 5% | log_loss | 3 | -2.55% | 0 | 1/0/2 | -100.00% to 100.00% |
| Three starts vs CFO | Within 5% | rmse | 3 | -0.37% | 0 | 0/3/0 | 0.00% to 0.00% |

### Fit time and resources

| Arm | Scored fits | Fit/prediction failures | Fit s | Targets s | Search s | Post-search s | Selection s | Native refit s | Extra refits s | Overrun s | Over target | Over nominal | Search over nominal |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| CFO | 270/270 | 0/0 | 1286.02 | 1256.16 | 956.39 | 329.62 | 112.14 | 38.76 | 178.55 | 57.61 | 149 | 133 | 1 |
| Three starts | 270/270 | 0/0 | 1282.63 | 1253.94 | 946.24 | 336.39 | 103.32 | 49.56 | 183.33 | 54.52 | 150 | 129 | 1 |
| Six starts | 270/270 | 0/0 | 1285.21 | 1249.28 | 964.39 | 320.81 | 96.00 | 41.38 | 183.27 | 55.23 | 161 | 135 | 4 |

| Arm | At six trials | At trial cap | Trials | Warm-start trials | CFO trials | Candidates | Warm-start trial s | Second-cycle trial s | Active members | Model bytes | Process peak RSS bytes | First prediction s | Repeated prediction s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| CFO | 0/270 | 0 | 65.0 | 0.0 | 65.0 | 50.0 | 0.00 | 0.00 | 8.0 | 2908217.5 | 610942976.0 | 0.018677 | 0.018915 |
| Three starts | 0/270 | 0 | 51.5 | 3.0 | 48.5 | 50.0 | 34.12 | 0.00 | 8.0 | 2828694.5 | 433287168.0 | 0.019294 | 0.018801 |
| Six starts | 0/270 | 0 | 48.0 | 6.0 | 42.0 | 48.0 | 71.31 | 37.51 | 8.0 | 2183636.0 | 609447936.0 | 0.022710 | 0.022002 |

| Arm | Votes scored | Votes using a second-cycle point | Votes using both starts of a family | Votes with distinct configurations from one family |
| --- | --- | --- | --- | --- |
| CFO | 270 | 0 | 0 | 270 |
| Three starts | 270 | 0 | 0 | 260 |
| Six starts | 270 | 0 | 0 | 261 |

| Comparison | Member ratio | Model byte ratio | Peak RSS ratio | First prediction ratio | Repeated prediction ratio |
| --- | --- | --- | --- | --- | --- |
| Six starts vs Three starts | 1.000 / 1.138 | 0.833 / 1.064 | 1.461 / 2.504 | 0.982 / 1.026 | 0.992 / 1.013 |
| Six starts vs CFO | 1.000 / 1.123 | 1.056 / 1.360 | 1.455 / 1.983 | 1.025 / 1.196 | 0.986 / 1.206 |
| Three starts vs CFO | 1.000 / 1.012 | 1.032 / 2.674 | 0.567 / 1.694 | 0.997 / 1.264 | 1.039 / 1.216 |

### Failure sensitivity

| Comparison | Scope | Tasks | Raw W/T/L | Practical W/T/L | Larger margin W/T/L | Net practical wins 95% CI |
| --- | --- | --- | --- | --- | --- | --- |
| Six starts vs Three starts | All tasks | 9/9 | 5/0/4 | 3/4/2 | 0/9/0 | -22.22% to 44.44% |
| Six starts vs Three starts | Within 5% on each task | 9/9 | 5/0/4 | 3/4/2 | 0/9/0 | -22.22% to 44.44% |
| Six starts vs CFO | All tasks | 9/9 | 6/0/3 | 3/4/2 | 0/7/2 | -22.22% to 55.56% |
| Six starts vs CFO | Within 5% on each task | 9/9 | 6/0/3 | 3/4/2 | 0/7/2 | -22.22% to 55.56% |
| Three starts vs CFO | All tasks | 9/9 | 3/0/6 | 1/6/2 | 0/8/1 | -33.33% to 33.33% |
| Three starts vs CFO | Within 5% on each task | 9/9 | 3/0/6 | 1/6/2 | 0/8/1 | -33.33% to 33.33% |

| Mean rank scope | Tasks | CFO | Three starts | Six starts |
| --- | --- | --- | --- | --- |
| observed | 9 | 2.00 | 2.22 | 1.78 |
| failure sensitivity | 9 | 2.00 | 2.22 | 1.78 |

## Reproduction

[Raw fits](runs.json.gz) · [Paired cases](paired.csv) · [Numeric summary](summary.json) · [Task scores and timings](TASKS.md)

Summary SHA-256 `0b41005f122fb29feac7bbdcb47f7e2b3c6e44f93a7e4f1ee31e6a12c9cc96b1`
