# Matched-time FLAML tree portfolios

The primary comparison is the portfolio hybrid against independent raw Caruana voting at 2× on the nine-task later panel. Independent FLAML single and native stacking are paired controls. The 20-task original panel is a separate comparison. Evaluate binary classification with ROC AUC, multiclass with log loss, and regression with RMSE. The hybrid's shared single winner and the Caruana validation gate are diagnostics.

| Panel | Budgets | Tasks | Fits per method | Fits overall |
|---|---|---:|---:|---:|
| Original | Original matched-time allowance | 20 | 600 | 2,400 |
| Later | 1×, 2× primary, 4× | 9 | 810 | 3,240 |
| Total | Independent searches at each budget | 29 | 1,410 | 5,640 |

Use the pinned OpenML sources and their ten official folds with repeat and sample 0. Use all training rows. Each fold uses HPO seeds 42, 137 and 2026 in the rotating order of the matched-time controller. Freeze the portfolio artifact, data sources and split checksums, benchmark source hashes, environment and thresholds before any outer scoring. Each record identifies its data and split, panel, task, method, budget, fold and seed. The hashes identify the exact code, environment and portfolio for every fit.

## Fitting and timing

Run up to four local worker processes, each with one model thread and at most one fit in progress. Start with the primary cell. Run the longer task blocks first and rotate the method order across tasks. Initialize the workers outside the fit clock. Cap tree counts at 4–128 for RF, Extra Trees and LightGBM in all arms. Use 18–150 completed trials on the original panel and 9–300 on the later panel, with a 20% internal holdout and full-data refits. The hybrid dispatches three learned starts in the same family order before continuing CFO. It scores up to 50 distinct candidates, takes 15 greedy steps and caps the vote at three distinct members.

The three controls reuse the existing matched-time controller and the panel's original or later budget pilots. Each method, task and budget maintains an independent time account. The first target equals the nominal budget. Later targets use the controller's allowance formula with durations from earlier fits of the same block. Each search can stop at a completed-trial boundary after the minimum, using elapsed time plus half a mean trial and a reserve for work after search. The hybrid uses the vote pilot and estimates its reserve from its own last five timing records. Fit accounts contain durations, trial and candidate counts, and cost proxies. The full measured time through a ready predictor includes search, preprocessing, selection, final refits and any overrun.

Measure the first and one repeated prediction on the full outer test batch. Both calls happen after fitting. Record sampled process RSS during fit and the serialized size of the active estimator payload. Retain the native model when hybrid validation gives no numerical improvement or an extra refit fails and a valid native model is available. Record exceptions and charged time for failed fits. For failure sensitivity, score a constant prediction using class frequencies or the regression mean from the outer training rows.

## Paired decisions

Average seeds within each fold and then average the ten fold scores for each task. Use a numerical tie tolerance of 1e-10. Summarize task ranks with shared ties and raw and practical wins, ties and losses in each panel and budget. For AUC use absolute differences. For log loss and RMSE use relative loss reduction and handle zero reference loss using absolute differences. Report the prespecified 0.001 AUC and 1% relative loss margins, with a sensitivity at 0.005 and 5%. Draw 10,000 dataset bootstrap samples within panel and metric with seed 701. Report the 2.5th and 97.5th percentiles for practical wins minus losses as a proportion of tasks. Keep the nine-task primary panel separate from the original panel.

Compare total fit time at a 5% spread target per task and 2% overall per panel and budget. Report all fits and timing-matched subsets, and inspect car extremes and PhishingWebsites duplicates in the main results. For the primary pair, require both timing targets, all completed fits, more practical wins than losses against both vote and single, median warm latency at most vote's, and positive net practical wins against vote at two or more individual seeds before independent confirmation.

## Commands and checkpoints

From the repository root, `python -m benchmarks.portfolio_run --matrix smoke --workers 1` runs one training-only pilot with seed 701 and four short paired fits for each synthetic problem type. It uses a deterministic synthetic portfolio by default. Pass `--portfolio benchmarks/portfolio/v1.json` with separate smoke output and checkpoints to exercise the frozen artifact on the same scored fixtures and run the three training-only pilots on the fold-zero training partitions of phoneme, eucalyptus and Moneyball.

`python -m benchmarks.portfolio_run --matrix main --workers 4 --stage primary` runs the later 2× cell and writes `results/portfolio/main/primary-runs.json`. Run the same command with `--stage all` for the whole matrix and its combined `runs.json`. The stage does not change run identity. Use the same worker count, portfolio, source code and environment to resume a run. OpenML data are read from `.cache/openml`. The loader checks the cached bytes against the pinned metadata and checksums.

Checkpoints default to `.cache/portfolio/runs/main` and `.cache/portfolio/runs/smoke`. At each fit boundary the worker atomically replaces its block checkpoint. Each record contains a case key, a split fingerprint and a digest over its contents. Resume verifies the exact case prefix and reconstructs its time account. Fit failures stay in the block with their error and elapsed time. The smoke output defaults to `results/portfolio/diagnostics/smoke`, with its timing-only pilots separate from its scored blocks. Smoke checkpoints and outputs require a location outside the main result directory.
