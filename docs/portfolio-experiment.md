# Reproducing the experimental tree portfolio

This experiment is available from the research checkout only. The installable library provides the original Caruana vote. Run the example from the root of the checkout so Python can find the experimental code. The hybrid missed the prespecified confirmation rule on the nine later tasks at 2×. The median across tasks of each task's median paired warm prediction time ratio was 0.81 for hybrid versus vote. Total hybrid training time was 21% higher. Among the seven tasks with comparable training times, it had three practical wins and three losses. Only one of the three search seeds produced a positive balance on the full panel.

| Panel and allowance | Hybrid vs Azure-style vote, W/T/L | Hybrid extra fit time | Tasks within 5% for the pair | W/T/L on those tasks |
|---|---:|---:|---:|---:|
| Original | 8/6/6 | 2.38% | 18/20 | 6/6/6 |
| Later 1× | 8/0/1 | 90.67% | 3/9 | 2/0/1 |
| Later 2×, primary | 3/2/4 | 21.26% | 7/9 | 3/1/3 |
| Later 4× | 1/1/7 | 2.76% | 8/9 | 1/1/6 |

Wins, ties and losses use 0.001 absolute ROC AUC or 1% relative loss as the practical margin. Each task contributes once after averaging the three seeds within each of ten official folds. The pairwise subset ignores timing differences in the other two arms. At 1× the hybrid stopped at the nine-trial minimum in 214 of 270 fits. Search alone exceeded the nominal allowance in 125 fits. Its eight wins came at a substantially higher training cost.

The hybrid's deployed predictor beat its **own** single winner on seven of the nine primary tasks with two practical ties. It kept the single winner in 28 of 270 fits. Its independent search completed a median of 13 trials versus 34 for the Azure-style vote. The [fixed-trial follow-up](../results/ablation/README.md) separates initialization and selection by replaying the selectors on the same validation predictions. Its results support learned starts when the number of trials is the limiting resource.

## Example

The experimental `PortfolioAutoML` estimator loads [three lists of starting points](../benchmarks/portfolio/v1.json) from this checkout. Training and prediction work offline. For example, try binary classification on a held-out split.

```python
from sklearn.datasets import load_breast_cancer
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

from flaml_portfolio import PortfolioAutoML, load_portfolio

X, y = load_breast_cancer(return_X_y=True, as_frame=True)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, stratify=y, test_size=0.2, random_state=42
)
model = PortfolioAutoML(
    portfolio=load_portfolio("benchmarks/portfolio/v1.json"),
).fit(X_train, y_train, task="classification", max_iter=30, seed=42)
print(model.chosen_strategy_, model.fallback_reason_, model.timings_)
print(roc_auc_score(y_test, model.predict_proba(X_test)[:, 1]))
```

The default prefix spends three trials on random forest, Extra Trees and LightGBM, in that order. FLAML continues with CFO within each family, keeping the round-robin schedule. The selector ranks up to 50 distinct configurations using the same validation rows. It starts with the strongest individual and makes 15 picks in total, allowing repeats and at most three distinct members. Counts in the earliest best prefix determine voting weights. A validation tie keeps FLAML's full-data winner. If an extra fit fails due to memory or a supported estimator error, the entire vote is discarded and the reason is recorded.

| Option | Behavior |
|---|---|
| `task` | `"classification"` selects binary ROC AUC or multiclass log loss by class count. `"regression"` uses RMSE. The estimator accepts dense NumPy arrays and pandas data frames, one target per row and optional sample weights. |
| `eval_method` | `"holdout"` uses 20% internal validation. `"cv"` averages fold scores with `n_splits=3` by default. Both modes refit selected configurations on all training rows. |
| `prefix_size` | Use a multiple of three from 0 to 15. Zero omits learned starts. A full prefix of 15 at `max_iter=15` leaves no CFO trials. |
| `time_budget` | `-1` runs to the trial limit. A positive target in seconds covers the full fit. At least two trials run. A trial or refit may exceed the target. Check `timings_["overrun_seconds"]` and `skipped_starts_`. |
| `iterations`, `max_members` | Greedy positions are independent of search length. Use `max_members=None` to remove the distinct-member cap. |

`trial_log_` records requested, dispatched and effective configurations. `trajectory_` contains trial IDs, `selection_positions_` identifies the retained prefix and `members_` describes the deployed predictor. `single_score_` and `vote_score_` are internal validation scores. Use an untouched test set to compare methods. The [development manifest](../benchmarks/portfolio/sources.json) identifies the 15 datasets used to learn the starting points. Exclude these and related sources from independent evaluations.

## Reproduce the portfolio experiment

The [source audit](../benchmarks/portfolio/SOURCES.md) describes the exclusions. The [benchmark protocol](../benchmarks/PORTFOLIO_PROTOCOL.md) defines the four arms, pairing, timing controller and decision thresholds. To reconstruct the distributed artifact from the [saved development scores](../results/portfolio/offline/scores.csv) without rerunning training, use a separate output file.

```sh
python -m benchmarks.portfolio_build --replay --artifact .cache/portfolio/replay.json
cmp benchmarks/portfolio/v1.json .cache/portfolio/replay.json
```

For a fresh offline build, run `python -m benchmarks.portfolio_data --audit` and `python -m benchmarks.portfolio_build --output .cache/portfolio/rebuild --artifact .cache/portfolio/rebuild/v1.json`. This evaluates 24 configurations on the training rows of each of three official folds per development dataset. Equal objectives are resolved by measured training cost and then by configuration ID. A new measurement can change the order. The main runner checks the frozen artifact and provenance before scoring.

To regenerate the tables from the committed fit records, run `python -m benchmarks.portfolio_report --matrix main`. A separate full rerun uses the frozen portfolio and regenerates all four methods. Keep new timings in their own directory.

```sh
python -m benchmarks.portfolio_run --matrix smoke --workers 1 \
    --portfolio benchmarks/portfolio/v1.json \
    --checkpoints .cache/portfolio/pilot/checkpoints --output .cache/portfolio/pilot/results
python -m benchmarks.portfolio_run --matrix main --workers 4 \
    --checkpoints .cache/portfolio/fresh/checkpoints --output .cache/portfolio/fresh/results
python -m benchmarks.portfolio_report --matrix main --input .cache/portfolio/fresh/results/runs.json
```

The benchmark uses Linux process RSS sampling and file locks. The run used four single-threaded workers with a four-CPU quota and a 16 GiB memory limit on an AMD EPYC 9V45 host. Repeating the runner command with identical settings resumes completed cases. Timed runs can change the number of trials, predictions and scores across machines. The report can be regenerated deterministically from the same raw records.
