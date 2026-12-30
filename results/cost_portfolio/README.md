# Cost-constrained warm starts with the original Caruana vote

The cost-constrained portfolio improved on the current portfolio at comparable measured fit times across all four benchmark cells. Its advantage over CFO was largest on the later tasks at 1× and on the original panel. At 4× it recorded one practical win and two losses against CFO.

[Full report](main/REPORT.md) · [Task scores and fit times](main/TASKS.md) · [Benchmark protocol](../../benchmarks/COST_PORTFOLIO_PROTOCOL.md)

## Development

We used 1,080 frozen trial records from 15 development datasets to evaluate 64 triplets per problem type. Every triplet includes one configuration per family, each with at most 12 trees. We minimized the mean rank of the best member subject to using at most 60% of the current triplet's trial time, measured as the geometric mean of task-level ratios. This cap applies to offline triplet costs. Later CFO proposals and final refits have their own measured costs.

| Problem | Trees in RF / Extra Trees / LightGBM | Selected / current mean loss rank | Trial time as share of current |
|---|---:|---:|---:|
| Binary classification | 4 / 4 / 12 | 7.4 / 6.2 | 26.2% |
| Multiclass classification | 4 / 12 / 12 | 8.0 / 6.2 | 56.4% |
| Regression | 4 / 12 / 4 | 6.6 / 7.0 | 52.8% |

Lower ranks are better. The selected triplets trade some development rank for compute in both classification problems. In leave-one-development-dataset-out checks, regression's average held-out rank was 11.4 against 7.0 for the current triplet. The small development sample makes rank estimates sensitive to which tasks contribute. [Artifact](../../benchmarks/portfolio/cost-v1.json) · [Development replay and trade-offs](development.json)

## Matched-time evaluation

All three arms used the raw vote from the original local Azure-style Caruana adapter. Each arm ran a fresh FLAML 3.1.0 search. The 4,230 fits covered 29 OpenML tasks, ten official folds and seeds 42, 137 and 2026. All fits returned a prediction. Fit time covers estimator setup, search, selection and full-data refits. Data loading, outer split extraction and prediction happen outside the fit clock.

| Panel and allowance | Cost-constrained vs current, W/T/L | Cost-constrained vs CFO, W/T/L | Current vs CFO, W/T/L |
|---|---:|---:|---:|
| Original panel | 9 / 8 / 3 | 11 / 8 / 1 | 6 / 6 / 8 |
| Later panel 1× | 8 / 0 / 0 | 7 / 2 / 0 | 3 / 1 / 4 |
| Later panel 2×, primary | 8 / 1 / 0 | 4 / 4 / 1 | 2 / 1 / 6 |
| Later panel 4× | 9 / 0 / 0 | 1 / 6 / 2 | 0 / 1 / 8 |

A practical win exceeds 0.001 ROC AUC or a 1% relative loss reduction. These comparisons use all tasks for which fit times were within 5% per task and 2% in aggregate. For comparisons involving the current portfolio at 1×, this excludes GesturePhaseSegmentationProcessed. Its current arm took 58.2% longer than CFO. Including it gives 9 / 0 / 0 for cost-constrained versus current and 3 / 1 / 5 for current versus CFO. All nine later tasks contributed to each comparison at the other budget levels.

At 2× the three cumulative fit times were 642.48 s (CFO), 647.28 s (current) and 643.33 s (cost-constrained). The median of per-task median trial counts was 38.5, 13 and 29 respectively. The cost-constrained portfolio reduced lost search opportunities while keeping learned initialization. It reduced median log loss by 9.31% and median RMSE by 6.09% against the current portfolio, and increased median ROC AUC by 0.00777. Against CFO it improved AUC on all three binary tasks at this budget. Regression results fell within the practical margin on all three tasks. The 95% bootstrap interval for the net practical win proportion was +66.7 to +100 percentage points against the current portfolio and 0 to +66.7 against CFO.

At 2× the median across tasks of the median paired repeated prediction ratio was 1.08 against current and 1.22 against CFO. By the same aggregation, the fitted model payload was 2.99 times CFO's size. A time match refers to cumulative measured fit time under the same controller. Individual fits can exceed their allowances. These 29 tasks were used in previous studies, so independent evaluation would be needed to confirm how the result generalizes.

## Use the portfolio from this checkout

For binary classification, load the artifact and pass its first three configurations to the existing adapter. Use `"multiclass"` or `"regression"` to select the corresponding prefix. The benchmark protocol describes the separate controller that charges the ready vote to an end-to-end budget.

```python
from flaml import tune
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split

from flaml_ensemble import CaruanaAutoML
from flaml_portfolio import load_portfolio

X, y = load_breast_cancer(return_X_y=True, as_frame=True)
X_train, X_test, y_train, _ = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)
portfolio = load_portfolio("benchmarks/portfolio/cost-v1.json")
tree_domain = {
    learner: {
        "n_estimators": {
            "domain": tune.lograndint(4, 129),
            "init_value": 4,
            "low_cost_init_value": 4,
        }
    }
    for learner in ("rf", "extra_tree", "lgbm")
}
model = CaruanaAutoML().fit(
    X_train, y_train, task="classification", metric="roc_auc",
    max_iter=15, seed=42, hpo_method="cfo",
    starting_points=portfolio.starts("binary", 3), custom_hp=tree_domain,
)
probabilities = model.predict_proba(X_test)
```

The [frozen run configuration](main/frozen.json) identifies the measured code and environment. The full run used four single-threaded workers with a four-CPU quota on an AMD EPYC 9V45 host. The [archive](main/runs.json.gz) and [paired CSV](main/paired.csv) preserve the scores and timing data. The report can be regenerated exactly from the archive. New wall-time runs may complete different trial counts.
