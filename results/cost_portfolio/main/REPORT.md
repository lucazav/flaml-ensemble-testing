# Cost-constrained warm starts with Caruana voting

The audit verified 4,230 independent fits in 1,410 paired cases, including 0 fit or prediction failures.

All arms use the original raw Azure-style Caruana vote. CFO uses FLAML’s own starting points. Current starts with the v1 prefix and Cost-constrained with the development-optimized prefix. The report treats the results as explanatory because the evaluation tasks were used in earlier experiments. [All dataset scores, timings and diagnostics](TASKS.md)

W/T/L lists wins, ties and losses for the first arm. The analysis averages seeds within each fold, folds within tasks, and weights tasks equally. Practical margins are 0.001 AUC and 1% relative loss. The larger margins are 0.005 AUC and 5% relative loss. The raw tie tolerance is 1e-10. The 10,000-draw bootstrap resamples full tasks within metric and panel and estimates the proportion of practical wins minus losses. Failure sensitivity substitutes the training class priors or training target mean.

The common nominal allowance covers the search, selection and full-data refits. The signed ratio is the first arm’s cumulative fit time divided by the second’s, minus one. Spread is the longer time divided by the shorter, minus one. A matched comparison has complete scores, at most 5% spread on every included task and at most 2% spread across those tasks. The tables include attempted fit time for failures. An overrun sums positive deviations from the adjusted targets. The resource tables summarize per-task medians, and the resource ratios show the median and 90th percentile across those tasks.

## Later tasks at 2× (primary)

| Comparison | Scope | Tasks | Fit pairs | Raw W/T/L | Practical W/T/L | Larger margin W/T/L | Net practical wins 95% CI | Signed fit ratio | Pooled spread | Matched |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Cost-constrained vs Current | All exact pairs | 9/9 | 270/270 | 9/0/0 | 8/1/0 | 6/3/0 | 66.67% to 100.00% | -0.61% | 0.61% | Yes |
| Cost-constrained vs Current | Within 5% on each task | 9/9 | 270/270 | 9/0/0 | 8/1/0 | 6/3/0 | 66.67% to 100.00% | -0.61% | 0.61% | Yes |
| Cost-constrained vs CFO | All exact pairs | 9/9 | 270/270 | 6/0/3 | 4/4/1 | 2/6/1 | 0.00% to 66.67% | 0.13% | 0.13% | Yes |
| Cost-constrained vs CFO | Within 5% on each task | 9/9 | 270/270 | 6/0/3 | 4/4/1 | 2/6/1 | 0.00% to 66.67% | 0.13% | 0.13% | Yes |
| Current vs CFO | All exact pairs | 9/9 | 270/270 | 2/0/7 | 2/1/6 | 0/5/4 | -88.89% to 0.00% | 0.75% | 0.75% | Yes |
| Current vs CFO | Within 5% on each task | 9/9 | 270/270 | 2/0/7 | 2/1/6 | 0/5/4 | -88.89% to 0.00% | 0.75% | 0.75% | Yes |

### Score changes by metric

| Comparison | Scope | Metric | Tasks | Median improvement | Zero loss references | Practical W/T/L | Net practical wins 95% CI |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Cost-constrained vs Current | All exact pairs | roc_auc | 3 | 0.00777 | 0 | 3/0/0 | 100.00% to 100.00% |
| Cost-constrained vs Current | All exact pairs | log_loss | 3 | 9.31% | 0 | 3/0/0 | 100.00% to 100.00% |
| Cost-constrained vs Current | All exact pairs | rmse | 3 | 6.09% | 0 | 2/1/0 | 0.00% to 100.00% |
| Cost-constrained vs Current | Within 5% on each task | roc_auc | 3 | 0.00777 | 0 | 3/0/0 | 100.00% to 100.00% |
| Cost-constrained vs Current | Within 5% on each task | log_loss | 3 | 9.31% | 0 | 3/0/0 | 100.00% to 100.00% |
| Cost-constrained vs Current | Within 5% on each task | rmse | 3 | 6.09% | 0 | 2/1/0 | 0.00% to 100.00% |
| Cost-constrained vs CFO | All exact pairs | roc_auc | 3 | 0.00518 | 0 | 3/0/0 | 100.00% to 100.00% |
| Cost-constrained vs CFO | All exact pairs | log_loss | 3 | 0.53% | 0 | 1/1/1 | -100.00% to 100.00% |
| Cost-constrained vs CFO | All exact pairs | rmse | 3 | -0.11% | 0 | 0/3/0 | 0.00% to 0.00% |
| Cost-constrained vs CFO | Within 5% on each task | roc_auc | 3 | 0.00518 | 0 | 3/0/0 | 100.00% to 100.00% |
| Cost-constrained vs CFO | Within 5% on each task | log_loss | 3 | 0.53% | 0 | 1/1/1 | -100.00% to 100.00% |
| Cost-constrained vs CFO | Within 5% on each task | rmse | 3 | -0.11% | 0 | 0/3/0 | 0.00% to 0.00% |
| Current vs CFO | All exact pairs | roc_auc | 3 | -0.00023 | 0 | 1/1/1 | -100.00% to 100.00% |
| Current vs CFO | All exact pairs | log_loss | 3 | -9.68% | 0 | 1/0/2 | -100.00% to 100.00% |
| Current vs CFO | All exact pairs | rmse | 3 | -6.43% | 0 | 0/0/3 | -100.00% to -100.00% |
| Current vs CFO | Within 5% on each task | roc_auc | 3 | -0.00023 | 0 | 1/1/1 | -100.00% to 100.00% |
| Current vs CFO | Within 5% on each task | log_loss | 3 | -9.68% | 0 | 1/0/2 | -100.00% to 100.00% |
| Current vs CFO | Within 5% on each task | rmse | 3 | -6.43% | 0 | 0/0/3 | -100.00% to -100.00% |

### Fit time and search

| Arm | Scored fits | Fit/prediction failures | Fit s | Targets s | Search s | Post-search s | Selection s | Native refit s | Extra refits s | Over target | Over nominal | Search over nominal | Overrun s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| CFO | 270/270 | 0/0 | 642.48 | 626.74 | 439.02 | 203.46 | 98.06 | 22.04 | 83.21 | 155 | 138 | 0 | 29.73 |
| Current | 270/270 | 0/0 | 647.28 | 595.80 | 411.88 | 235.39 | 28.79 | 89.83 | 116.65 | 161 | 127 | 2 | 72.48 |
| Cost-constrained | 270/270 | 0/0 | 643.33 | 624.04 | 464.56 | 178.78 | 64.61 | 28.84 | 85.19 | 159 | 127 | 0 | 35.77 |

| Arm | Completed trials | Warm-start trials | CFO trials | Candidates | Active members | Model bytes | Process peak RSS bytes | First prediction s | Repeated prediction s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| CFO | 38.5 | 0.0 | 38.5 | 38.5 | 6.0 | 386630.5 | 265256960.0 | 0.012198 | 0.011430 |
| Current | 13.0 | 3.0 | 10.0 | 13.0 | 5.0 | 724748.0 | 326488064.0 | 0.015301 | 0.014345 |
| Cost-constrained | 29.0 | 3.0 | 26.0 | 29.0 | 6.0 | 1093885.0 | 355559424.0 | 0.015498 | 0.013834 |

| Comparison | Tasks within 5% | Tasks in panel | Active member ratio | Model byte ratio | First prediction ratio | Repeated prediction ratio |
| --- | --- | --- | --- | --- | --- | --- |
| Cost-constrained vs Current | 9 | 9 | 1.000 / 2.000 | 0.998 / 2.870 | 1.031 / 1.631 | 1.077 / 1.551 |
| Cost-constrained vs CFO | 9 | 9 | 1.000 / 1.031 | 2.993 / 4.155 | 1.200 / 1.480 | 1.220 / 1.483 |
| Current vs CFO | 9 | 9 | 1.000 / 1.100 | 2.038 / 3.406 | 1.065 / 1.278 | 1.077 / 1.272 |

### Score sensitivity

| Comparison | Failure substitution scope | Tasks | Raw W/T/L | Practical W/T/L | Larger margin W/T/L | Net practical wins 95% CI |
| --- | --- | --- | --- | --- | --- | --- |
| Cost-constrained vs Current | All tasks | 9/9 | 9/0/0 | 8/1/0 | 6/3/0 | 66.67% to 100.00% |
| Cost-constrained vs Current | Within 5% on each task | 9/9 | 9/0/0 | 8/1/0 | 6/3/0 | 66.67% to 100.00% |
| Cost-constrained vs CFO | All tasks | 9/9 | 6/0/3 | 4/4/1 | 2/6/1 | 0.00% to 66.67% |
| Cost-constrained vs CFO | Within 5% on each task | 9/9 | 6/0/3 | 4/4/1 | 2/6/1 | 0.00% to 66.67% |
| Current vs CFO | All tasks | 9/9 | 2/0/7 | 2/1/6 | 0/5/4 | -88.89% to 0.00% |
| Current vs CFO | Within 5% on each task | 9/9 | 2/0/7 | 2/1/6 | 0/5/4 | -88.89% to 0.00% |

| Comparison | Scope | Seed | Tasks | Raw W/T/L | Practical W/T/L | Larger margin W/T/L |
| --- | --- | --- | --- | --- | --- | --- |
| Cost-constrained vs Current | All exact pairs | 42 | 9 | 9/0/0 | 8/1/0 | 5/4/0 |
| Cost-constrained vs Current | All exact pairs | 137 | 9 | 9/0/0 | 7/2/0 | 6/3/0 |
| Cost-constrained vs Current | All exact pairs | 2026 | 9 | 9/0/0 | 7/2/0 | 3/6/0 |
| Cost-constrained vs Current | Within 5% on each task | 42 | 9 | 9/0/0 | 8/1/0 | 5/4/0 |
| Cost-constrained vs Current | Within 5% on each task | 137 | 9 | 9/0/0 | 7/2/0 | 6/3/0 |
| Cost-constrained vs Current | Within 5% on each task | 2026 | 9 | 9/0/0 | 7/2/0 | 3/6/0 |
| Cost-constrained vs Current | With failure substitution | 42 | 9 | 9/0/0 | 8/1/0 | 5/4/0 |
| Cost-constrained vs Current | With failure substitution | 137 | 9 | 9/0/0 | 7/2/0 | 6/3/0 |
| Cost-constrained vs Current | With failure substitution | 2026 | 9 | 9/0/0 | 7/2/0 | 3/6/0 |
| Cost-constrained vs Current | Within 5% with failure substitution | 42 | 9 | 9/0/0 | 8/1/0 | 5/4/0 |
| Cost-constrained vs Current | Within 5% with failure substitution | 137 | 9 | 9/0/0 | 7/2/0 | 6/3/0 |
| Cost-constrained vs Current | Within 5% with failure substitution | 2026 | 9 | 9/0/0 | 7/2/0 | 3/6/0 |
| Cost-constrained vs CFO | All exact pairs | 42 | 9 | 5/0/4 | 5/1/3 | 3/5/1 |
| Cost-constrained vs CFO | All exact pairs | 137 | 9 | 5/0/4 | 5/1/3 | 2/6/1 |
| Cost-constrained vs CFO | All exact pairs | 2026 | 9 | 8/0/1 | 7/1/1 | 2/7/0 |
| Cost-constrained vs CFO | Within 5% on each task | 42 | 9 | 5/0/4 | 5/1/3 | 3/5/1 |
| Cost-constrained vs CFO | Within 5% on each task | 137 | 9 | 5/0/4 | 5/1/3 | 2/6/1 |
| Cost-constrained vs CFO | Within 5% on each task | 2026 | 9 | 8/0/1 | 7/1/1 | 2/7/0 |
| Cost-constrained vs CFO | With failure substitution | 42 | 9 | 5/0/4 | 5/1/3 | 3/5/1 |
| Cost-constrained vs CFO | With failure substitution | 137 | 9 | 5/0/4 | 5/1/3 | 2/6/1 |
| Cost-constrained vs CFO | With failure substitution | 2026 | 9 | 8/0/1 | 7/1/1 | 2/7/0 |
| Cost-constrained vs CFO | Within 5% with failure substitution | 42 | 9 | 5/0/4 | 5/1/3 | 3/5/1 |
| Cost-constrained vs CFO | Within 5% with failure substitution | 137 | 9 | 5/0/4 | 5/1/3 | 2/6/1 |
| Cost-constrained vs CFO | Within 5% with failure substitution | 2026 | 9 | 8/0/1 | 7/1/1 | 2/7/0 |
| Current vs CFO | All exact pairs | 42 | 9 | 4/0/5 | 3/1/5 | 1/5/3 |
| Current vs CFO | All exact pairs | 137 | 9 | 2/0/7 | 2/0/7 | 0/5/4 |
| Current vs CFO | All exact pairs | 2026 | 9 | 3/0/6 | 3/2/4 | 1/7/1 |
| Current vs CFO | Within 5% on each task | 42 | 9 | 4/0/5 | 3/1/5 | 1/5/3 |
| Current vs CFO | Within 5% on each task | 137 | 9 | 2/0/7 | 2/0/7 | 0/5/4 |
| Current vs CFO | Within 5% on each task | 2026 | 9 | 3/0/6 | 3/2/4 | 1/7/1 |
| Current vs CFO | With failure substitution | 42 | 9 | 4/0/5 | 3/1/5 | 1/5/3 |
| Current vs CFO | With failure substitution | 137 | 9 | 2/0/7 | 2/0/7 | 0/5/4 |
| Current vs CFO | With failure substitution | 2026 | 9 | 3/0/6 | 3/2/4 | 1/7/1 |
| Current vs CFO | Within 5% with failure substitution | 42 | 9 | 4/0/5 | 3/1/5 | 1/5/3 |
| Current vs CFO | Within 5% with failure substitution | 137 | 9 | 2/0/7 | 2/0/7 | 0/5/4 |
| Current vs CFO | Within 5% with failure substitution | 2026 | 9 | 3/0/6 | 3/2/4 | 1/7/1 |

| Mean rank scope | Tasks | CFO | Current | Cost-constrained |
| --- | --- | --- | --- | --- |
| observed | 9 | 1.89 | 2.78 | 1.33 |
| failure sensitivity | 9 | 1.89 | 2.78 | 1.33 |

## Original tasks at the original allowances

| Comparison | Scope | Tasks | Fit pairs | Raw W/T/L | Practical W/T/L | Larger margin W/T/L | Net practical wins 95% CI | Signed fit ratio | Pooled spread | Matched |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Cost-constrained vs Current | All exact pairs | 20/20 | 600/600 | 16/0/4 | 9/8/3 | 5/15/0 | 10.00% to 50.00% | 0.06% | 0.06% | Yes |
| Cost-constrained vs Current | Within 5% on each task | 20/20 | 600/600 | 16/0/4 | 9/8/3 | 5/15/0 | 10.00% to 50.00% | 0.06% | 0.06% | Yes |
| Cost-constrained vs CFO | All exact pairs | 20/20 | 600/600 | 17/0/3 | 11/8/1 | 5/15/0 | 30.00% to 70.00% | 0.15% | 0.15% | Yes |
| Cost-constrained vs CFO | Within 5% on each task | 20/20 | 600/600 | 17/0/3 | 11/8/1 | 5/15/0 | 30.00% to 70.00% | 0.15% | 0.15% | Yes |
| Current vs CFO | All exact pairs | 20/20 | 600/600 | 10/0/10 | 6/6/8 | 5/13/2 | -35.00% to 15.00% | 0.09% | 0.09% | Yes |
| Current vs CFO | Within 5% on each task | 20/20 | 600/600 | 10/0/10 | 6/6/8 | 5/13/2 | -35.00% to 15.00% | 0.09% | 0.09% | Yes |

### Score changes by metric

| Comparison | Scope | Metric | Tasks | Median improvement | Zero loss references | Practical W/T/L | Net practical wins 95% CI |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Cost-constrained vs Current | All exact pairs | roc_auc | 6 | -0.00160 | 0 | 0/3/3 | -83.33% to -16.67% |
| Cost-constrained vs Current | All exact pairs | log_loss | 6 | 8.76% | 0 | 4/2/0 | 33.33% to 100.00% |
| Cost-constrained vs Current | All exact pairs | rmse | 8 | 2.50% | 0 | 5/3/0 | 25.00% to 87.50% |
| Cost-constrained vs Current | Within 5% on each task | roc_auc | 6 | -0.00160 | 0 | 0/3/3 | -83.33% to -16.67% |
| Cost-constrained vs Current | Within 5% on each task | log_loss | 6 | 8.76% | 0 | 4/2/0 | 33.33% to 100.00% |
| Cost-constrained vs Current | Within 5% on each task | rmse | 8 | 2.50% | 0 | 5/3/0 | 25.00% to 87.50% |
| Cost-constrained vs CFO | All exact pairs | roc_auc | 6 | 0.00300 | 0 | 5/1/0 | 50.00% to 100.00% |
| Cost-constrained vs CFO | All exact pairs | log_loss | 6 | 6.50% | 0 | 5/1/0 | 50.00% to 100.00% |
| Cost-constrained vs CFO | All exact pairs | rmse | 8 | 0.13% | 0 | 1/6/1 | -37.50% to 37.50% |
| Cost-constrained vs CFO | Within 5% on each task | roc_auc | 6 | 0.00300 | 0 | 5/1/0 | 50.00% to 100.00% |
| Cost-constrained vs CFO | Within 5% on each task | log_loss | 6 | 6.50% | 0 | 5/1/0 | 50.00% to 100.00% |
| Cost-constrained vs CFO | Within 5% on each task | rmse | 8 | 0.13% | 0 | 1/6/1 | -37.50% to 37.50% |
| Current vs CFO | All exact pairs | roc_auc | 6 | 0.00558 | 0 | 5/1/0 | 50.00% to 100.00% |
| Current vs CFO | All exact pairs | log_loss | 6 | -1.05% | 0 | 1/2/3 | -83.33% to 33.33% |
| Current vs CFO | All exact pairs | rmse | 8 | -1.67% | 0 | 0/3/5 | -87.50% to -25.00% |
| Current vs CFO | Within 5% on each task | roc_auc | 6 | 0.00558 | 0 | 5/1/0 | 50.00% to 100.00% |
| Current vs CFO | Within 5% on each task | log_loss | 6 | -1.05% | 0 | 1/2/3 | -83.33% to 33.33% |
| Current vs CFO | Within 5% on each task | rmse | 8 | -1.67% | 0 | 0/3/5 | -87.50% to -25.00% |

### Fit time and search

| Arm | Scored fits | Fit/prediction failures | Fit s | Targets s | Search s | Post-search s | Selection s | Native refit s | Extra refits s | Over target | Over nominal | Search over nominal | Overrun s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| CFO | 600/600 | 0/0 | 1152.38 | 1118.68 | 827.49 | 324.89 | 139.88 | 38.97 | 145.66 | 334 | 300 | 4 | 68.92 |
| Current | 600/600 | 0/0 | 1153.47 | 1126.30 | 830.32 | 323.15 | 84.92 | 38.45 | 199.48 | 329 | 300 | 2 | 57.55 |
| Cost-constrained | 600/600 | 0/0 | 1154.12 | 1129.31 | 848.27 | 305.85 | 121.43 | 35.64 | 148.44 | 333 | 285 | 1 | 49.70 |

| Arm | Completed trials | Warm-start trials | CFO trials | Candidates | Active members | Model bytes | Process peak RSS bytes | First prediction s | Repeated prediction s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| CFO | 64.0 | 0.0 | 64.0 | 50.0 | 7.0 | 290437.8 | 462170112.0 | 0.008817 | 0.008169 |
| Current | 31.0 | 3.0 | 28.0 | 31.0 | 6.0 | 897226.8 | 670926848.0 | 0.010156 | 0.009356 |
| Cost-constrained | 50.0 | 3.0 | 47.0 | 49.5 | 7.0 | 639426.5 | 463261696.0 | 0.009399 | 0.008643 |

| Comparison | Tasks within 5% | Tasks in panel | Active member ratio | Model byte ratio | First prediction ratio | Repeated prediction ratio |
| --- | --- | --- | --- | --- | --- | --- |
| Cost-constrained vs Current | 20 | 20 | 1.135 / 1.507 | 0.892 / 1.878 | 1.004 / 1.258 | 1.017 / 1.293 |
| Cost-constrained vs CFO | 20 | 20 | 1.000 / 1.070 | 2.134 / 3.262 | 1.045 / 1.280 | 1.028 / 1.302 |
| Current vs CFO | 20 | 20 | 0.894 / 1.000 | 2.153 / 3.762 | 1.064 / 1.182 | 1.079 / 1.179 |

### Score sensitivity

| Comparison | Failure substitution scope | Tasks | Raw W/T/L | Practical W/T/L | Larger margin W/T/L | Net practical wins 95% CI |
| --- | --- | --- | --- | --- | --- | --- |
| Cost-constrained vs Current | All tasks | 20/20 | 16/0/4 | 9/8/3 | 5/15/0 | 10.00% to 50.00% |
| Cost-constrained vs Current | Within 5% on each task | 20/20 | 16/0/4 | 9/8/3 | 5/15/0 | 10.00% to 50.00% |
| Cost-constrained vs CFO | All tasks | 20/20 | 17/0/3 | 11/8/1 | 5/15/0 | 30.00% to 70.00% |
| Cost-constrained vs CFO | Within 5% on each task | 20/20 | 17/0/3 | 11/8/1 | 5/15/0 | 30.00% to 70.00% |
| Current vs CFO | All tasks | 20/20 | 10/0/10 | 6/6/8 | 5/13/2 | -35.00% to 15.00% |
| Current vs CFO | Within 5% on each task | 20/20 | 10/0/10 | 6/6/8 | 5/13/2 | -35.00% to 15.00% |

| Comparison | Scope | Seed | Tasks | Raw W/T/L | Practical W/T/L | Larger margin W/T/L |
| --- | --- | --- | --- | --- | --- | --- |
| Cost-constrained vs Current | All exact pairs | 42 | 20 | 15/0/5 | 9/8/3 | 5/15/0 |
| Cost-constrained vs Current | All exact pairs | 137 | 20 | 14/0/6 | 10/6/4 | 6/12/2 |
| Cost-constrained vs Current | All exact pairs | 2026 | 20 | 13/0/7 | 10/6/4 | 4/14/2 |
| Cost-constrained vs Current | Within 5% on each task | 42 | 20 | 15/0/5 | 9/8/3 | 5/15/0 |
| Cost-constrained vs Current | Within 5% on each task | 137 | 20 | 14/0/6 | 10/6/4 | 6/12/2 |
| Cost-constrained vs Current | Within 5% on each task | 2026 | 20 | 13/0/7 | 10/6/4 | 4/14/2 |
| Cost-constrained vs Current | With failure substitution | 42 | 20 | 15/0/5 | 9/8/3 | 5/15/0 |
| Cost-constrained vs Current | With failure substitution | 137 | 20 | 14/0/6 | 10/6/4 | 6/12/2 |
| Cost-constrained vs Current | With failure substitution | 2026 | 20 | 13/0/7 | 10/6/4 | 4/14/2 |
| Cost-constrained vs Current | Within 5% with failure substitution | 42 | 20 | 15/0/5 | 9/8/3 | 5/15/0 |
| Cost-constrained vs Current | Within 5% with failure substitution | 137 | 20 | 14/0/6 | 10/6/4 | 6/12/2 |
| Cost-constrained vs Current | Within 5% with failure substitution | 2026 | 20 | 13/0/7 | 10/6/4 | 4/14/2 |
| Cost-constrained vs CFO | All exact pairs | 42 | 20 | 14/0/6 | 9/10/1 | 4/16/0 |
| Cost-constrained vs CFO | All exact pairs | 137 | 20 | 15/0/5 | 10/8/2 | 5/15/0 |
| Cost-constrained vs CFO | All exact pairs | 2026 | 20 | 16/0/4 | 11/6/3 | 7/13/0 |
| Cost-constrained vs CFO | Within 5% on each task | 42 | 20 | 14/0/6 | 9/10/1 | 4/16/0 |
| Cost-constrained vs CFO | Within 5% on each task | 137 | 20 | 15/0/5 | 10/8/2 | 5/15/0 |
| Cost-constrained vs CFO | Within 5% on each task | 2026 | 20 | 16/0/4 | 11/6/3 | 7/13/0 |
| Cost-constrained vs CFO | With failure substitution | 42 | 20 | 14/0/6 | 9/10/1 | 4/16/0 |
| Cost-constrained vs CFO | With failure substitution | 137 | 20 | 15/0/5 | 10/8/2 | 5/15/0 |
| Cost-constrained vs CFO | With failure substitution | 2026 | 20 | 16/0/4 | 11/6/3 | 7/13/0 |
| Cost-constrained vs CFO | Within 5% with failure substitution | 42 | 20 | 14/0/6 | 9/10/1 | 4/16/0 |
| Cost-constrained vs CFO | Within 5% with failure substitution | 137 | 20 | 15/0/5 | 10/8/2 | 5/15/0 |
| Cost-constrained vs CFO | Within 5% with failure substitution | 2026 | 20 | 16/0/4 | 11/6/3 | 7/13/0 |
| Current vs CFO | All exact pairs | 42 | 20 | 8/0/12 | 5/10/5 | 2/16/2 |
| Current vs CFO | All exact pairs | 137 | 20 | 10/0/10 | 6/6/8 | 5/13/2 |
| Current vs CFO | All exact pairs | 2026 | 20 | 12/0/8 | 9/5/6 | 5/13/2 |
| Current vs CFO | Within 5% on each task | 42 | 20 | 8/0/12 | 5/10/5 | 2/16/2 |
| Current vs CFO | Within 5% on each task | 137 | 20 | 10/0/10 | 6/6/8 | 5/13/2 |
| Current vs CFO | Within 5% on each task | 2026 | 20 | 12/0/8 | 9/5/6 | 5/13/2 |
| Current vs CFO | With failure substitution | 42 | 20 | 8/0/12 | 5/10/5 | 2/16/2 |
| Current vs CFO | With failure substitution | 137 | 20 | 10/0/10 | 6/6/8 | 5/13/2 |
| Current vs CFO | With failure substitution | 2026 | 20 | 12/0/8 | 9/5/6 | 5/13/2 |
| Current vs CFO | Within 5% with failure substitution | 42 | 20 | 8/0/12 | 5/10/5 | 2/16/2 |
| Current vs CFO | Within 5% with failure substitution | 137 | 20 | 10/0/10 | 6/6/8 | 5/13/2 |
| Current vs CFO | Within 5% with failure substitution | 2026 | 20 | 12/0/8 | 9/5/6 | 5/13/2 |

| Mean rank scope | Tasks | CFO | Current | Cost-constrained |
| --- | --- | --- | --- | --- |
| observed | 20 | 2.35 | 2.30 | 1.35 |
| failure sensitivity | 20 | 2.35 | 2.30 | 1.35 |

## Later tasks at 1×

| Comparison | Scope | Tasks | Fit pairs | Raw W/T/L | Practical W/T/L | Larger margin W/T/L | Net practical wins 95% CI | Signed fit ratio | Pooled spread | Matched |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Cost-constrained vs Current | All exact pairs | 9/9 | 270/270 | 9/0/0 | 9/0/0 | 5/4/0 | 100.00% to 100.00% | -7.31% | 7.89% | No |
| Cost-constrained vs Current | Within 5% on each task | 8/8 | 240/240 | 8/0/0 | 8/0/0 | 5/3/0 | 100.00% to 100.00% | 0.33% | 0.33% | Yes |
| Cost-constrained vs CFO | All exact pairs | 9/9 | 270/270 | 9/0/0 | 7/2/0 | 3/6/0 | 55.56% to 100.00% | 0.26% | 0.26% | Yes |
| Cost-constrained vs CFO | Within 5% on each task | 9/9 | 270/270 | 9/0/0 | 7/2/0 | 3/6/0 | 55.56% to 100.00% | 0.26% | 0.26% | Yes |
| Current vs CFO | All exact pairs | 9/9 | 270/270 | 4/0/5 | 3/1/5 | 2/4/3 | -77.78% to 33.33% | 8.17% | 8.17% | No |
| Current vs CFO | Within 5% on each task | 8/8 | 240/240 | 4/0/4 | 3/1/4 | 2/3/3 | -75.00% to 50.00% | -0.04% | 0.04% | Yes |

### Score changes by metric

| Comparison | Scope | Metric | Tasks | Median improvement | Zero loss references | Practical W/T/L | Net practical wins 95% CI |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Cost-constrained vs Current | All exact pairs | roc_auc | 3 | 0.00627 | 0 | 3/0/0 | 100.00% to 100.00% |
| Cost-constrained vs Current | All exact pairs | log_loss | 3 | 4.52% | 0 | 3/0/0 | 100.00% to 100.00% |
| Cost-constrained vs Current | All exact pairs | rmse | 3 | 10.55% | 0 | 3/0/0 | 100.00% to 100.00% |
| Cost-constrained vs Current | Within 5% on each task | roc_auc | 3 | 0.00627 | 0 | 3/0/0 | 100.00% to 100.00% |
| Cost-constrained vs Current | Within 5% on each task | log_loss | 2 | 9.32% | 0 | 2/0/0 | 100.00% to 100.00% |
| Cost-constrained vs Current | Within 5% on each task | rmse | 3 | 10.55% | 0 | 3/0/0 | 100.00% to 100.00% |
| Cost-constrained vs CFO | All exact pairs | roc_auc | 3 | 0.00418 | 0 | 3/0/0 | 100.00% to 100.00% |
| Cost-constrained vs CFO | All exact pairs | log_loss | 3 | 3.39% | 0 | 2/1/0 | 0.00% to 100.00% |
| Cost-constrained vs CFO | All exact pairs | rmse | 3 | 2.36% | 0 | 2/1/0 | 0.00% to 100.00% |
| Cost-constrained vs CFO | Within 5% on each task | roc_auc | 3 | 0.00418 | 0 | 3/0/0 | 100.00% to 100.00% |
| Cost-constrained vs CFO | Within 5% on each task | log_loss | 3 | 3.39% | 0 | 2/1/0 | 0.00% to 100.00% |
| Cost-constrained vs CFO | Within 5% on each task | rmse | 3 | 2.36% | 0 | 2/1/0 | 0.00% to 100.00% |
| Current vs CFO | All exact pairs | roc_auc | 3 | 0.00093 | 0 | 1/1/1 | -100.00% to 100.00% |
| Current vs CFO | All exact pairs | log_loss | 3 | -4.48% | 0 | 1/0/2 | -100.00% to 100.00% |
| Current vs CFO | All exact pairs | rmse | 3 | -6.16% | 0 | 1/0/2 | -100.00% to 100.00% |
| Current vs CFO | Within 5% on each task | roc_auc | 3 | 0.00093 | 0 | 1/1/1 | -100.00% to 100.00% |
| Current vs CFO | Within 5% on each task | log_loss | 2 | -2.95% | 0 | 1/0/1 | -100.00% to 100.00% |
| Current vs CFO | Within 5% on each task | rmse | 3 | -6.16% | 0 | 1/0/2 | -100.00% to 100.00% |

### Fit time and search

| Arm | Scored fits | Fit/prediction failures | Fit s | Targets s | Search s | Post-search s | Selection s | Native refit s | Extra refits s | Over target | Over nominal | Search over nominal | Overrun s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| CFO | 270/270 | 0/0 | 321.40 | 314.70 | 217.01 | 104.39 | 53.31 | 14.07 | 36.89 | 153 | 126 | 0 | 13.86 |
| Current | 270/270 | 0/0 | 347.66 | 275.72 | 198.95 | 148.71 | 13.42 | 68.84 | 66.35 | 163 | 127 | 1 | 81.85 |
| Cost-constrained | 270/270 | 0/0 | 322.24 | 313.04 | 224.10 | 98.14 | 33.42 | 21.05 | 43.56 | 155 | 135 | 0 | 18.43 |

| Arm | Completed trials | Warm-start trials | CFO trials | Candidates | Active members | Model bytes | Process peak RSS bytes | First prediction s | Repeated prediction s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| CFO | 24.0 | 0.0 | 24.0 | 24.0 | 4.0 | 142183.5 | 463978496.0 | 0.007953 | 0.007214 |
| Current | 6.5 | 3.0 | 3.5 | 6.5 | 3.0 | 419893.0 | 671678464.0 | 0.010979 | 0.010311 |
| Cost-constrained | 15.5 | 3.0 | 12.5 | 15.5 | 5.0 | 459391.0 | 462274560.0 | 0.011759 | 0.010544 |

| Comparison | Tasks within 5% | Tasks in panel | Active member ratio | Model byte ratio | First prediction ratio | Repeated prediction ratio |
| --- | --- | --- | --- | --- | --- | --- |
| Cost-constrained vs Current | 8 | 9 | 1.100 / 2.000 | 0.994 / 2.844 | 1.022 / 1.475 | 0.976 / 1.482 |
| Cost-constrained vs CFO | 9 | 9 | 0.857 / 1.133 | 4.418 / 6.804 | 1.105 / 1.341 | 1.096 / 1.390 |
| Current vs CFO | 8 | 9 | 0.800 / 1.317 | 3.142 / 5.398 | 1.046 / 1.444 | 1.025 / 1.475 |

### Score sensitivity

| Comparison | Failure substitution scope | Tasks | Raw W/T/L | Practical W/T/L | Larger margin W/T/L | Net practical wins 95% CI |
| --- | --- | --- | --- | --- | --- | --- |
| Cost-constrained vs Current | All tasks | 9/9 | 9/0/0 | 9/0/0 | 5/4/0 | 100.00% to 100.00% |
| Cost-constrained vs Current | Within 5% on each task | 8/8 | 8/0/0 | 8/0/0 | 5/3/0 | 100.00% to 100.00% |
| Cost-constrained vs CFO | All tasks | 9/9 | 9/0/0 | 7/2/0 | 3/6/0 | 55.56% to 100.00% |
| Cost-constrained vs CFO | Within 5% on each task | 9/9 | 9/0/0 | 7/2/0 | 3/6/0 | 55.56% to 100.00% |
| Current vs CFO | All tasks | 9/9 | 4/0/5 | 3/1/5 | 2/4/3 | -77.78% to 33.33% |
| Current vs CFO | Within 5% on each task | 8/8 | 4/0/4 | 3/1/4 | 2/3/3 | -75.00% to 50.00% |

| Comparison | Scope | Seed | Tasks | Raw W/T/L | Practical W/T/L | Larger margin W/T/L |
| --- | --- | --- | --- | --- | --- | --- |
| Cost-constrained vs Current | All exact pairs | 42 | 9 | 9/0/0 | 9/0/0 | 5/4/0 |
| Cost-constrained vs Current | All exact pairs | 137 | 9 | 7/0/2 | 5/2/2 | 3/6/0 |
| Cost-constrained vs Current | All exact pairs | 2026 | 9 | 9/0/0 | 8/1/0 | 7/2/0 |
| Cost-constrained vs Current | Within 5% on each task | 42 | 8 | 8/0/0 | 8/0/0 | 5/3/0 |
| Cost-constrained vs Current | Within 5% on each task | 137 | 8 | 6/0/2 | 4/2/2 | 2/6/0 |
| Cost-constrained vs Current | Within 5% on each task | 2026 | 8 | 8/0/0 | 7/1/0 | 6/2/0 |
| Cost-constrained vs Current | With failure substitution | 42 | 9 | 9/0/0 | 9/0/0 | 5/4/0 |
| Cost-constrained vs Current | With failure substitution | 137 | 9 | 7/0/2 | 5/2/2 | 3/6/0 |
| Cost-constrained vs Current | With failure substitution | 2026 | 9 | 9/0/0 | 8/1/0 | 7/2/0 |
| Cost-constrained vs Current | Within 5% with failure substitution | 42 | 8 | 8/0/0 | 8/0/0 | 5/3/0 |
| Cost-constrained vs Current | Within 5% with failure substitution | 137 | 8 | 6/0/2 | 4/2/2 | 2/6/0 |
| Cost-constrained vs Current | Within 5% with failure substitution | 2026 | 8 | 8/0/0 | 7/1/0 | 6/2/0 |
| Cost-constrained vs CFO | All exact pairs | 42 | 9 | 7/0/2 | 6/2/1 | 5/4/0 |
| Cost-constrained vs CFO | All exact pairs | 137 | 9 | 6/0/3 | 4/3/2 | 3/5/1 |
| Cost-constrained vs CFO | All exact pairs | 2026 | 9 | 9/0/0 | 8/1/0 | 4/5/0 |
| Cost-constrained vs CFO | Within 5% on each task | 42 | 9 | 7/0/2 | 6/2/1 | 5/4/0 |
| Cost-constrained vs CFO | Within 5% on each task | 137 | 9 | 6/0/3 | 4/3/2 | 3/5/1 |
| Cost-constrained vs CFO | Within 5% on each task | 2026 | 9 | 9/0/0 | 8/1/0 | 4/5/0 |
| Cost-constrained vs CFO | With failure substitution | 42 | 9 | 7/0/2 | 6/2/1 | 5/4/0 |
| Cost-constrained vs CFO | With failure substitution | 137 | 9 | 6/0/3 | 4/3/2 | 3/5/1 |
| Cost-constrained vs CFO | With failure substitution | 2026 | 9 | 9/0/0 | 8/1/0 | 4/5/0 |
| Cost-constrained vs CFO | Within 5% with failure substitution | 42 | 9 | 7/0/2 | 6/2/1 | 5/4/0 |
| Cost-constrained vs CFO | Within 5% with failure substitution | 137 | 9 | 6/0/3 | 4/3/2 | 3/5/1 |
| Cost-constrained vs CFO | Within 5% with failure substitution | 2026 | 9 | 9/0/0 | 8/1/0 | 4/5/0 |
| Current vs CFO | All exact pairs | 42 | 9 | 4/0/5 | 4/1/4 | 2/5/2 |
| Current vs CFO | All exact pairs | 137 | 9 | 4/0/5 | 3/1/5 | 2/4/3 |
| Current vs CFO | All exact pairs | 2026 | 9 | 2/0/7 | 2/0/7 | 1/5/3 |
| Current vs CFO | Within 5% on each task | 42 | 8 | 4/0/4 | 4/1/3 | 2/4/2 |
| Current vs CFO | Within 5% on each task | 137 | 8 | 4/0/4 | 3/1/4 | 2/4/2 |
| Current vs CFO | Within 5% on each task | 2026 | 8 | 2/0/6 | 2/0/6 | 1/4/3 |
| Current vs CFO | With failure substitution | 42 | 9 | 4/0/5 | 4/1/4 | 2/5/2 |
| Current vs CFO | With failure substitution | 137 | 9 | 4/0/5 | 3/1/5 | 2/4/3 |
| Current vs CFO | With failure substitution | 2026 | 9 | 2/0/7 | 2/0/7 | 1/5/3 |
| Current vs CFO | Within 5% with failure substitution | 42 | 8 | 4/0/4 | 4/1/3 | 2/4/2 |
| Current vs CFO | Within 5% with failure substitution | 137 | 8 | 4/0/4 | 3/1/4 | 2/4/2 |
| Current vs CFO | Within 5% with failure substitution | 2026 | 8 | 2/0/6 | 2/0/6 | 1/4/3 |

| Mean rank scope | Tasks | CFO | Current | Cost-constrained |
| --- | --- | --- | --- | --- |
| observed | 9 | 2.44 | 2.56 | 1.00 |
| failure sensitivity | 9 | 2.44 | 2.56 | 1.00 |

## Later tasks at 4×

| Comparison | Scope | Tasks | Fit pairs | Raw W/T/L | Practical W/T/L | Larger margin W/T/L | Net practical wins 95% CI | Signed fit ratio | Pooled spread | Matched |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Cost-constrained vs Current | All exact pairs | 9/9 | 270/270 | 9/0/0 | 9/0/0 | 2/7/0 | 100.00% to 100.00% | 0.01% | 0.01% | Yes |
| Cost-constrained vs Current | Within 5% on each task | 9/9 | 270/270 | 9/0/0 | 9/0/0 | 2/7/0 | 100.00% to 100.00% | 0.01% | 0.01% | Yes |
| Cost-constrained vs CFO | All exact pairs | 9/9 | 270/270 | 3/0/6 | 1/6/2 | 0/8/1 | -33.33% to 33.33% | -0.13% | 0.13% | Yes |
| Cost-constrained vs CFO | Within 5% on each task | 9/9 | 270/270 | 3/0/6 | 1/6/2 | 0/8/1 | -33.33% to 33.33% | -0.13% | 0.13% | Yes |
| Current vs CFO | All exact pairs | 9/9 | 270/270 | 0/0/9 | 0/1/8 | 0/6/3 | -100.00% to -66.67% | -0.14% | 0.14% | Yes |
| Current vs CFO | Within 5% on each task | 9/9 | 270/270 | 0/0/9 | 0/1/8 | 0/6/3 | -100.00% to -66.67% | -0.14% | 0.14% | Yes |

### Score changes by metric

| Comparison | Scope | Metric | Tasks | Median improvement | Zero loss references | Practical W/T/L | Net practical wins 95% CI |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Cost-constrained vs Current | All exact pairs | roc_auc | 3 | 0.00353 | 0 | 3/0/0 | 100.00% to 100.00% |
| Cost-constrained vs Current | All exact pairs | log_loss | 3 | 2.57% | 0 | 3/0/0 | 100.00% to 100.00% |
| Cost-constrained vs Current | All exact pairs | rmse | 3 | 2.66% | 0 | 3/0/0 | 100.00% to 100.00% |
| Cost-constrained vs Current | Within 5% on each task | roc_auc | 3 | 0.00353 | 0 | 3/0/0 | 100.00% to 100.00% |
| Cost-constrained vs Current | Within 5% on each task | log_loss | 3 | 2.57% | 0 | 3/0/0 | 100.00% to 100.00% |
| Cost-constrained vs Current | Within 5% on each task | rmse | 3 | 2.66% | 0 | 3/0/0 | 100.00% to 100.00% |
| Cost-constrained vs CFO | All exact pairs | roc_auc | 3 | 0.00007 | 0 | 0/3/0 | 0.00% to 0.00% |
| Cost-constrained vs CFO | All exact pairs | log_loss | 3 | -2.63% | 0 | 1/0/2 | -100.00% to 100.00% |
| Cost-constrained vs CFO | All exact pairs | rmse | 3 | -0.16% | 0 | 0/3/0 | 0.00% to 0.00% |
| Cost-constrained vs CFO | Within 5% on each task | roc_auc | 3 | 0.00007 | 0 | 0/3/0 | 0.00% to 0.00% |
| Cost-constrained vs CFO | Within 5% on each task | log_loss | 3 | -2.63% | 0 | 1/0/2 | -100.00% to 100.00% |
| Cost-constrained vs CFO | Within 5% on each task | rmse | 3 | -0.16% | 0 | 0/3/0 | 0.00% to 0.00% |
| Current vs CFO | All exact pairs | roc_auc | 3 | -0.00279 | 0 | 0/0/3 | -100.00% to -100.00% |
| Current vs CFO | All exact pairs | log_loss | 3 | -13.23% | 0 | 0/1/2 | -100.00% to 0.00% |
| Current vs CFO | All exact pairs | rmse | 3 | -3.13% | 0 | 0/0/3 | -100.00% to -100.00% |
| Current vs CFO | Within 5% on each task | roc_auc | 3 | -0.00279 | 0 | 0/0/3 | -100.00% to -100.00% |
| Current vs CFO | Within 5% on each task | log_loss | 3 | -13.23% | 0 | 0/1/2 | -100.00% to 0.00% |
| Current vs CFO | Within 5% on each task | rmse | 3 | -3.13% | 0 | 0/0/3 | -100.00% to -100.00% |

### Fit time and search

| Arm | Scored fits | Fit/prediction failures | Fit s | Targets s | Search s | Post-search s | Selection s | Native refit s | Extra refits s | Over target | Over nominal | Search over nominal | Overrun s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| CFO | 270/270 | 0/0 | 1286.17 | 1258.52 | 954.50 | 331.67 | 113.20 | 39.19 | 179.09 | 151 | 130 | 2 | 56.75 |
| Current | 270/270 | 0/0 | 1284.37 | 1240.68 | 917.08 | 367.29 | 61.91 | 82.86 | 222.38 | 149 | 132 | 1 | 94.40 |
| Cost-constrained | 270/270 | 0/0 | 1284.49 | 1253.45 | 949.38 | 335.11 | 102.67 | 50.05 | 182.22 | 160 | 123 | 2 | 58.57 |

| Arm | Completed trials | Warm-start trials | CFO trials | Candidates | Active members | Model bytes | Process peak RSS bytes | First prediction s | Repeated prediction s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| CFO | 64.0 | 0.0 | 64.0 | 50.0 | 7.0 | 2945647.5 | 670928896.0 | 0.020941 | 0.019911 |
| Current | 32.0 | 3.0 | 29.0 | 32.0 | 6.0 | 2394365.5 | 462512128.0 | 0.019312 | 0.019268 |
| Cost-constrained | 52.0 | 3.0 | 49.0 | 50.0 | 8.0 | 2872813.0 | 671395840.0 | 0.019693 | 0.017936 |

| Comparison | Tasks within 5% | Tasks in panel | Active member ratio | Model byte ratio | First prediction ratio | Repeated prediction ratio |
| --- | --- | --- | --- | --- | --- | --- |
| Cost-constrained vs Current | 9 | 9 | 1.267 / 1.437 | 1.346 / 2.578 | 1.385 / 1.745 | 1.390 / 1.743 |
| Cost-constrained vs CFO | 9 | 9 | 1.000 / 1.079 | 1.210 / 2.714 | 1.088 / 1.326 | 1.065 / 1.318 |
| Current vs CFO | 9 | 9 | 0.750 / 0.940 | 0.718 / 1.623 | 0.824 / 1.092 | 0.815 / 1.112 |

### Score sensitivity

| Comparison | Failure substitution scope | Tasks | Raw W/T/L | Practical W/T/L | Larger margin W/T/L | Net practical wins 95% CI |
| --- | --- | --- | --- | --- | --- | --- |
| Cost-constrained vs Current | All tasks | 9/9 | 9/0/0 | 9/0/0 | 2/7/0 | 100.00% to 100.00% |
| Cost-constrained vs Current | Within 5% on each task | 9/9 | 9/0/0 | 9/0/0 | 2/7/0 | 100.00% to 100.00% |
| Cost-constrained vs CFO | All tasks | 9/9 | 3/0/6 | 1/6/2 | 0/8/1 | -33.33% to 33.33% |
| Cost-constrained vs CFO | Within 5% on each task | 9/9 | 3/0/6 | 1/6/2 | 0/8/1 | -33.33% to 33.33% |
| Current vs CFO | All tasks | 9/9 | 0/0/9 | 0/1/8 | 0/6/3 | -100.00% to -66.67% |
| Current vs CFO | Within 5% on each task | 9/9 | 0/0/9 | 0/1/8 | 0/6/3 | -100.00% to -66.67% |

| Comparison | Scope | Seed | Tasks | Raw W/T/L | Practical W/T/L | Larger margin W/T/L |
| --- | --- | --- | --- | --- | --- | --- |
| Cost-constrained vs Current | All exact pairs | 42 | 9 | 9/0/0 | 9/0/0 | 3/6/0 |
| Cost-constrained vs Current | All exact pairs | 137 | 9 | 9/0/0 | 9/0/0 | 4/5/0 |
| Cost-constrained vs Current | All exact pairs | 2026 | 9 | 7/0/2 | 4/4/1 | 1/8/0 |
| Cost-constrained vs Current | Within 5% on each task | 42 | 9 | 9/0/0 | 9/0/0 | 3/6/0 |
| Cost-constrained vs Current | Within 5% on each task | 137 | 9 | 9/0/0 | 9/0/0 | 4/5/0 |
| Cost-constrained vs Current | Within 5% on each task | 2026 | 9 | 7/0/2 | 4/4/1 | 1/8/0 |
| Cost-constrained vs Current | With failure substitution | 42 | 9 | 9/0/0 | 9/0/0 | 3/6/0 |
| Cost-constrained vs Current | With failure substitution | 137 | 9 | 9/0/0 | 9/0/0 | 4/5/0 |
| Cost-constrained vs Current | With failure substitution | 2026 | 9 | 7/0/2 | 4/4/1 | 1/8/0 |
| Cost-constrained vs Current | Within 5% with failure substitution | 42 | 9 | 9/0/0 | 9/0/0 | 3/6/0 |
| Cost-constrained vs Current | Within 5% with failure substitution | 137 | 9 | 9/0/0 | 9/0/0 | 4/5/0 |
| Cost-constrained vs Current | Within 5% with failure substitution | 2026 | 9 | 7/0/2 | 4/4/1 | 1/8/0 |
| Cost-constrained vs CFO | All exact pairs | 42 | 9 | 5/0/4 | 4/3/2 | 0/9/0 |
| Cost-constrained vs CFO | All exact pairs | 137 | 9 | 3/0/6 | 1/6/2 | 0/8/1 |
| Cost-constrained vs CFO | All exact pairs | 2026 | 9 | 2/0/7 | 1/5/3 | 0/7/2 |
| Cost-constrained vs CFO | Within 5% on each task | 42 | 9 | 5/0/4 | 4/3/2 | 0/9/0 |
| Cost-constrained vs CFO | Within 5% on each task | 137 | 9 | 3/0/6 | 1/6/2 | 0/8/1 |
| Cost-constrained vs CFO | Within 5% on each task | 2026 | 9 | 2/0/7 | 1/5/3 | 0/7/2 |
| Cost-constrained vs CFO | With failure substitution | 42 | 9 | 5/0/4 | 4/3/2 | 0/9/0 |
| Cost-constrained vs CFO | With failure substitution | 137 | 9 | 3/0/6 | 1/6/2 | 0/8/1 |
| Cost-constrained vs CFO | With failure substitution | 2026 | 9 | 2/0/7 | 1/5/3 | 0/7/2 |
| Cost-constrained vs CFO | Within 5% with failure substitution | 42 | 9 | 5/0/4 | 4/3/2 | 0/9/0 |
| Cost-constrained vs CFO | Within 5% with failure substitution | 137 | 9 | 3/0/6 | 1/6/2 | 0/8/1 |
| Cost-constrained vs CFO | Within 5% with failure substitution | 2026 | 9 | 2/0/7 | 1/5/3 | 0/7/2 |
| Current vs CFO | All exact pairs | 42 | 9 | 2/0/7 | 2/1/6 | 0/6/3 |
| Current vs CFO | All exact pairs | 137 | 9 | 0/0/9 | 0/0/9 | 0/5/4 |
| Current vs CFO | All exact pairs | 2026 | 9 | 2/0/7 | 1/3/5 | 0/7/2 |
| Current vs CFO | Within 5% on each task | 42 | 9 | 2/0/7 | 2/1/6 | 0/6/3 |
| Current vs CFO | Within 5% on each task | 137 | 9 | 0/0/9 | 0/0/9 | 0/5/4 |
| Current vs CFO | Within 5% on each task | 2026 | 9 | 2/0/7 | 1/3/5 | 0/7/2 |
| Current vs CFO | With failure substitution | 42 | 9 | 2/0/7 | 2/1/6 | 0/6/3 |
| Current vs CFO | With failure substitution | 137 | 9 | 0/0/9 | 0/0/9 | 0/5/4 |
| Current vs CFO | With failure substitution | 2026 | 9 | 2/0/7 | 1/3/5 | 0/7/2 |
| Current vs CFO | Within 5% with failure substitution | 42 | 9 | 2/0/7 | 2/1/6 | 0/6/3 |
| Current vs CFO | Within 5% with failure substitution | 137 | 9 | 0/0/9 | 0/0/9 | 0/5/4 |
| Current vs CFO | Within 5% with failure substitution | 2026 | 9 | 2/0/7 | 1/3/5 | 0/7/2 |

| Mean rank scope | Tasks | CFO | Current | Cost-constrained |
| --- | --- | --- | --- | --- |
| observed | 9 | 1.33 | 3.00 | 1.67 |
| failure sensitivity | 9 | 1.33 | 3.00 | 1.67 |

## Reproduction

[Raw fits](runs.json.gz) · [Paired cases](paired.csv) · [Numeric summary](summary.json)

Summary SHA-256 `8c0137d13d2efe557886f1feefa43f3db6c094abe0bf674fd81aa78f195e2ef9`
