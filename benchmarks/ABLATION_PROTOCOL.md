# Fixed-trial ablation of FLAML initialization and ensemble selection

This study implements follow-ups A and B of the [tree portfolio plan](../docs/superpowers/plans/2026-12-29-flaml-tree-portfolio.md). It was specified after inspecting the previous [time-budget study](../results/portfolio/main/REPORT.md). The same tasks are being reused to explain a result. They cannot provide an independent confirmation.

## Design frozen before scoring

Use FLAML 3.1.0, the frozen [development artifact](portfolio/v1.json), the original 20 and later nine OpenML tasks, repeat 0 and sample 0, official folds 0–9 and search seeds 42, 137 and 2026. Preserve both panels and also describe all 29 tasks with one vote per dataset. Use all training rows with the same 20% internal holdout, FLAML preprocessing, feature generation off, augmentation off, disjoint validation labels by row, sequential round-robin RF, Extra Trees, LightGBM and the same 4–128 tree domain. Up to four local workers each run one search at a time with one model thread.

Run **fresh independent searches** at 15 and 30 completed trials. No time-based stop. Each requested initial configuration consumes one trial. Check the exact number of completed trials and dispatched starts. Retain the best valid trial per learner and exact effective configuration, breaking ties by earlier trial. Log invalid trials and repeated configurations separately. At most 30 candidates fit in the 50-candidate pool.

| Prefix | Initialization | 15 trials | 30 trials |
|---|---|---|---|
| 0 | FLAML defaults and CFO | 15 regular trials | 30 regular trials |
| 3 | One learned point per family | 3 starts + 12 CFO | 3 starts + 27 CFO |
| 15 | Five learned points per family | Portfolio only | 15 starts + 15 CFO |

Each search supplies one matrix of validation predictions for all six replays, with the same candidate order, folds, row alignment and loss. Each selector sees the same deduplicated configurations. The Azure-style arm uses the local selector on that common pool. The previous benchmark's Azure-style adapter could keep repeated trials. Here we hold this difference constant. Predictors use weighted probabilities for classification and weighted predictions for regression. No remote service or neural model is used.

| Selector | Initialization of the vote | Distinct member limit | Selection positions |
|---|---|---|---|
| azure15, azure40 | Local Azure-style Caruana selection with its existing first group and tie policy | None | 15, 40 |
| greedy15, greedy40 | Single-start greedy selection with its existing tie and normalization rules | None | 15, 40 |
| cap15, cap40 | Same single-start greedy selection | 3 | 15, 40 |

Selection positions count picks with replacement and are independent of search trial counts. Preserve each full trajectory and the selected prefix. Member weights equal counts in that prefix divided by prefix length. The primary analysis uses raw votes. For sensitivity, also score the native single winner and apply the same validation gate to both selectors. A tie within relative tolerance 1e-14 and absolute tolerance 1e-15 keeps the single model. Never choose by outer score. All selection and full-data refitting finish before any outer scoring.

This gives 870 fold-seed cases, 5,220 searches, 117,450 scheduled trials and 31,320 raw selector scores plus 5,220 single-winner scores. The gated scores are deterministic choices from these scores. The 15-start portfolio can repeat identical predictions under different seeds. Neither repeated scores nor the six selectors create extra independent datasets.

## What the effects mean

At each budget the main comparison is a two-by-two factorial. Define A as CFO with azure15, B as prefix 3 with azure15, C as CFO with cap15, and D as prefix 3 with cap15. The primary candidate is D. Analyze the budgets separately. Hold the selector fixed for portfolio effects and hold both the search and validation predictions fixed for selector effects.

| Quantity | Contrast on an oriented common scale |
|---|---|
| Portfolio under each selector | B − A and D − C |
| New selector under each initialization | C − A and D − B |
| Portfolio main effect | ((B − A) + (D − C)) / 2 |
| Selector main effect | ((C − A) + (D − B)) / 2 |
| Interaction | (D − C) − (B − A) |
| Overall change | D − A, equal to the sum of the two main effects |

Compute scores outside the search using binary ROC AUC, multiclass log loss and regression RMSE. Average seeds within each fold and then average folds. For the common scale use AUC directly and negative loss divided by A's task-level loss. A positive interaction means the portfolio helps more under cap15 than under azure15. For zero baseline loss retain absolute differences and exclude undefined normalized effects from practical counts and intervals. For standalone pairwise comparisons normalize loss changes by the specific reference arm. At a zero pairwise reference, treat a positive loss beyond numerical tolerance as deterioration. Never average raw metrics with different units.

Report task wins, ties and losses using raw score tolerance 1e-10, practical margins of 0.001 AUC and 1% relative loss, and sensitivity margins of 0.005 AUC and 5%. For each primary effect, estimate uncertainty in the net practical win proportion with 10,000 paired dataset bootstrap draws, resampling whole tasks within metric and panel using seed 701. Report the 2.5th and 97.5th percentiles. Show per-seed sensitivity. Analyze only complete task blocks and disclose failures by case. The primary result covers all 29 tasks with panel-specific breakdowns. Secondary contrasts compare long versus short or absent starts, uncapped greedy versus Azure-style selection, the three-member cap, 40 versus 15 positions, the common gate and the single winner. Interpret these contrasts descriptively.

## Timing, evidence and reproduction

Record the search and native refit, each selector's replay time, and the extra refit time by trial. Fit the union of selected configurations once per search, reusing the native winner. Charge its full search and native refit plus each selector's own replay and every additional member it uses to that selector. Shared work is accounted for in each comparison. Do not sum those attributed times as actual elapsed time. The measured wall time includes all six replays. Within a search, cache validation scores by the SHA-256 digest of the exact prediction bytes. All matrices share a fixed shape and type. Replays run in the order azure15, greedy15, cap15, azure40, greedy40, cap40. Later selectors can reuse earlier scores. This design controls trial count and predictions. It cannot establish a wall-time advantage for a separately deployed system.

The runner checks the source, artifact and dataset hashes, writes its configuration before fitting, checkpoints each search atomically and resumes by exact identity. Smoke runs use synthetic data in separate directories. The report audits the schedule, split fingerprints, candidate identities, validation gates, weights and timings. Use these commands from the repository root in the pinned [environment](../README.md#install-from-this-checkout).

```sh
python -m benchmarks.ablation_run --smoke --workers 1
python -m benchmarks.ablation_run --workers 4
python -m benchmarks.ablation_report
```

For a new experiment use a separate results directory and checkpoint root via `--output` and `--checkpoints`, then use `python -m benchmarks.ablation_report --input PATH/runs.json.gz --output PATH`. Rebuilding reports uses the saved observations. New training may differ because FLAML can use measured costs when proposing configurations.
