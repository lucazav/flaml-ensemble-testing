# Cost-constrained warm starts with Caruana voting

This study follows the [fixed-trial ablation](../results/ablation/README.md). It tests whether cheaper learned starts retain predictive value under equal end-to-end time allowances. The same 29 tasks are reused for a controlled comparison with the earlier experiments.

## Development data and objective

Reuse the checked [offline observations](../results/portfolio/offline/scores.csv) on 15 development datasets. These 15 datasets were screened against all evaluation tasks before grid fitting. Use the same frozen grid and folds. The objective uses only the inner holdout loss and observed trial duration from those observations.

For each problem type enumerate the 64 triplets consisting of one point per tree family with at most 12 trees. Exclude configurations with invalid observations. For each task, average loss and trial seconds across the three development folds. Rank losses within the task against the entire eligible 24-point grid using average ranks for ties. The quality objective is the mean across tasks of the best rank among the three starts. The cost ratio is the geometric mean across tasks of total triplet seconds divided by total seconds of the current three starts. Minimize the rank objective subject to a cost ratio of at most 0.60. Break ties by lower cost ratio then the ordered configuration IDs. If no triplet is feasible, take the minimum-cost triplet. Report the trade-off frontier and the selections made with each development dataset held out. The 0.60 target is a design choice intended to create headroom for CFO and final refits after the first three trials. The runtime still depends on the evaluation data and the subsequent CFO proposals.

The resulting artifact exposes a three-point prefix for binary classification, multiclass classification and regression. Later positions preserve compatible points from the original artifact for format compatibility. The benchmark uses three starts only. Offline trial costs describe the initial search. They do not measure subsequent search, voting or refit time.

## Evaluation frozen before outer scoring

| Arm | First trials | Search tail and final predictor |
|---|---|---|
| CFO | FLAML's own starting points | CFO and the original local Azure-style Caruana vote |
| Current | First three points of v1, one per family | CFO and the same Caruana vote |
| Cost-constrained | First three points optimized on the development data | CFO and the same Caruana vote |

Use the same Caruana adapter with its default 15 selection positions and pool of at most 50 trials in all arms. Its raw vote is the primary response. The same full-data refits, retention of repeated trials and probability normalization apply throughout. Each arm searches independently. Reuse its native single estimate and validation-gated prediction only as diagnostics.

Use the 20 original tasks at their original time allowances and the nine later tasks at 1×, 2× and 4×. The nine tasks at 2× are primary and the 20 original tasks provide a separate comparison. Use OpenML repeat 0 and sample 0, folds 0–9, seeds 42, 137 and 2026 in the existing rotating order, and the same task-specific metrics. One process and one model thread per search, with up to four workers. Preserve RF, Extra Trees and LightGBM in round-robin order, 4–128 trees, a 20% internal holdout and full-data refits. Complete at least three trials in every arm so that both portfolios receive their entire first cycle. Ceilings remain 150 trials on the original panel and 300 on the later panel. This gives 4,230 independent fits.

Charge the estimator from receipt of outer training rows through a ready vote, including native retraining, selection, and extra full-data refits. Use the existing vote timing controller and cold-start pilot for all arms, with independent accounts and correction from earlier fit durations only. The stop check occurs after a completed trial. Whole trials and refits can exceed the nominal allowance. Measure the first and repeated prediction after fit on the same test batch. Neither inference nor outer scores enter the time account. Share data loading and startup warmup outside the fit clock. Save explicit fit and prediction errors and their observed time.

## Analysis

Evaluate each pair separately on the same task, fold and seed. Average seeds within folds and then folds within tasks. Keep panels and budget levels separate. Report the completed records and any excluded incomplete task blocks. A failure sensitivity uses class priors or the target mean calculated only on the training partition. Use raw ties within 1e-10, practical margins of 0.001 AUC and 1% relative loss, and sensitivity margins of 0.005 AUC and 5%. At zero reference loss report absolute changes. Estimate intervals for the net proportion of practical wins minus losses by resampling full task blocks within metric and panel 10,000 times with seed 701. Report per-seed sensitivity.

Check actual cumulative fit time. A pair meets the per-task time check if its longer arm used at most 5% more time than its shorter arm on that task. The analogous overall threshold is 2%. Show the full comparison and the subset of tasks meeting the pairwise time check. Report signed time ratios, overrun counts and time by phase. Interpret scores together with observed resources, including active members, model size and repeated prediction latency. Treat the study as explanatory because it reuses earlier evaluation tasks.

## Reproduction

Run from the root of the pinned checkout.

```sh
python -m benchmarks.cost_portfolio_build
python -m benchmarks.cost_portfolio_run --smoke --workers 1
python -m benchmarks.cost_portfolio_run --workers 4
python -m benchmarks.cost_portfolio_report
```

The first command verifies the offline artifact. Add `--build` with different `--artifact` and `--report` paths to rebuild from the saved development observations. The runner writes checkpoints atomically and resumes the same configuration. To start a new measurement, specify separate paths with `--checkpoints` and `--output`. The report regenerates tables from the saved fit records.
