# Six warm starts with the original Caruana vote

**Adding three starts produced mixed results against the three-start portfolio at matched fit times.** On the primary panel at 2×, all three regression tasks improved. Among the six classification tasks, two tied and four deteriorated. Six starts beat default CFO on seven of the nine primary tasks.

[Full report](main/REPORT.md) · [Task scores and timings](main/TASKS.md) · [Paired cases](main/paired.csv) · [Protocol](../../benchmarks/EXPANDED_PORTFOLIO_PROTOCOL.md)

## A second configuration from each family

The [six-start artifact](../../benchmarks/portfolio/cost-six.json) keeps the first three configurations of [cost-v1](../../benchmarks/portfolio/cost-v1.json). Its second cycle adds a second Random Forest, Extra Trees and LightGBM configuration. For example, the binary Random Forest changes the maximum number of leaves from 8 to 32 and the feature fraction from 0.6 to 1.0, with four trees in both cases. In regression, the added LightGBM uses 12 trees instead of 4.

We selected the second cycle from 27 candidates per problem type using the 1,080 frozen development runs. The objective was the mean best rank of the six points, with the cumulative timing proxy limited to the old v1 three-start cost. The first cycle remained fixed. [Development case records and trade-offs](development.json)

| Problem type | Trees in first cycle, RF / Extra Trees / LightGBM | Trees in second cycle | Mean best rank, three / six | Six-start cost vs old v1 | Six-start cost vs cost-v1 |
|---|---:|---:|---:|---:|---:|
| Binary classification | 4 / 4 / 12 | 4 / 4 / 12 | 7.4 / 5.8 | 69.4% | 2.65× |
| Multiclass classification | 4 / 12 / 12 | 4 / 4 / 4 | 8.0 / 7.6 | 93.6% | 1.66× |
| Regression | 4 / 12 / 4 | 4 / 4 / 12 | 6.6 / 5.2 | 95.7% | 1.81× |

Lower ranks are better. The cost columns use geometric means of task-level ratios for the warm-start trials measured offline. Search after the starting queue and full-data refits contribute to the online fit cost separately. The comparison uses the first six configurations only.

## Matched-time results

All arms trained independently with the original local Azure-style Caruana adapter, using the same ten official folds and seeds 42, 137 and 2026 on 29 tasks. The longest prefix requires six trials, so every arm had a six-trial minimum. The preceding [three-start benchmark](../cost_portfolio/README.md) used a three-trial minimum. All 4,230 planned fits in this run produced a prediction.

| Panel and allowance | Six vs three, W/T/L | Six vs CFO, W/T/L | Three vs CFO, W/T/L |
|---|---:|---:|---:|
| Original panel | 5 / 11 / 4 | 12 / 8 / 0 | 10 / 9 / 1 |
| Later panel 1× | 3 / 3 / 3 | 7 / 0 / 2 | 7 / 2 / 0 |
| Later panel 2×, primary | 3 / 2 / 4 | 7 / 0 / 2 | 5 / 3 / 1 |
| Later panel 4× | 3 / 4 / 2 | 3 / 4 / 2 | 1 / 6 / 2 |

A practical win exceeds 0.001 ROC AUC or a 1% relative loss reduction. All cells and pairs met the timing thresholds. The signed differences in total fit time between pairs were within 0.41% in each cell. Timing equality here means comparable measured fit totals under the same controller. Individual fits can exceed their allowances.

At 2×, total fitted time was 642.68 s for six starts, 644.19 s for three and 641.60 s for CFO. The median of per-task median total trials was 26, 31 and 41 respectively. After the starting queue, the same aggregation gave 20 CFO trials with six starts and 28 with three. Against three starts, median RMSE fell by 4.09%, median log loss rose by 8.59% and median AUC fell by 0.00177. Each metric had three tasks. The 95% task-bootstrap interval for the overall net practical win proportion was −33.3 to +11.1 percentage points. Against CFO the corresponding interval was +33.3 to +100. These estimates describe the reused benchmark datasets.

## Which starts entered the vote?

At 2×, at least one of the three added configurations entered 20 of the 270 six-start votes. Both warm starts of a single family entered the same vote in one fit. Across all budgets and tasks, the second cycle contributed directly to 209 of 1,410 six-start votes. Both distinct warm starts of the same family appeared in 41 votes. For six-start votes, 1,289 used distinct effective configurations from at least one family when counting both warm starts and later CFO proposals. These counts describe the fitted predictors. A start can also affect the proposals made by CFO.

## Reproduction

Run from the root of the pinned checkout.

```sh
python -m benchmarks.expanded_portfolio_build
python -m benchmarks.expanded_portfolio_report
```

The [frozen configuration](main/frozen.json) identifies the measured code and environment. The [archive](main/runs.json.gz) includes the observed fit costs, candidate and vote metadata, and the requested, dispatched and effective warm-start configurations. The fit ran on a four-CPU quota with one model thread per worker on an AMD EPYC 9V45 host. The analysis can be regenerated from the archive. New wall-time fits may use a different number of trials.
