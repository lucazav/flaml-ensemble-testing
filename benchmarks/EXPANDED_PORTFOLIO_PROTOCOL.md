# Six warm starts with the original Caruana vote

This study measures the effect of adding a second configuration per learner to the [cost-constrained portfolio](../results/cost_portfolio/README.md). The 29 previously studied OpenML tasks support a controlled comparison of starting policies.

## Development

Keep the first three configurations of [cost-v1](portfolio/cost-v1.json) exactly. Add one distinct configuration from each of RF, Extra Trees and LightGBM to form a second round. The added configuration can use different tree counts, leaf limits or other hyperparameters from the first configuration of its family. Use the same frozen grid and the 1,080 checked offline observations from 15 development datasets. The study considers up to 27 eligible second rounds per problem type. Each added point must have at most 12 trees and valid loss measurements on all three development folds.

Average each point's validation loss and trial seconds across folds. Rank losses within each development task against the entire valid 24-point grid with average ranks for ties. For each candidate prefix, minimize the mean best rank among its six configurations. Constrain total six-start trial time to at most the time of the **original v1 three-start prefix**, using the geometric mean of the per-task cost ratios. This ceiling uses the former v1 setup cost as a reference while allowing a second round of starts. Break objective ties by lower cost then canonical identifiers of the second round. If no extension meets the cost ceiling, take the cheapest and disclose it. The ordered artifact contains six optimized positions and compatible later positions for the existing portfolio format.

## Evaluation

| Arm | First trials | Search tail and final predictor |
|---|---|---|
| CFO | FLAML's own initial configurations | CFO and the original raw Azure-style local Caruana vote |
| Three starts | First cycle of cost-v1 | CFO and the same Caruana vote |
| Six starts | First cycle of cost-v1 plus a second learned cycle | CFO and the same Caruana vote |

Use the same Caruana adapter with 15 selection positions and at most 50 candidate trials. Duplicate effective searches are treated as in that adapter. When several different configurations of the same family contribute to the vote, each can receive its own weight. Reuse the native single winner and validation-gated output as diagnostics. Validate the starting queue before fitting and record the actual order and identities of warm starts.

Use all 20 original and nine later tasks, at the same per-task allowances as the previous matched-time studies. Run the nine later tasks at 1×, 2× and 4×. The primary comparison is six starts versus three at 2×. Use ten official folds with repeat 0 and sample 0, and seeds 42, 137 and 2026 in the same rotating order. All 4,230 fits use a 20% internal holdout, full-data refits, a 4–128 tree domain and sequential round-robin scheduling. Use up to four workers with one search and one model thread each.

Every arm completes at least six trials to ensure that the longest prefix is evaluated in full. Retain the 150-trial ceiling for the original tasks and 300 for the later tasks. Charge from the shared estimator call through a ready vote. Use the same cold-start pilot, time reserve and nominal allowance for each arm. Maintain a separate time account per task, budget and arm. Its controller uses only observed timings and trial or candidate counts. Time spent loading data and scoring outer predictions stays outside the charge. Individual fits can pass the nominal allowance because the stop check occurs at trial boundaries and final refits must finish.

## Analysis and reproduction

Match every task, fold and seed. Average seeds within folds and folds within tasks. Use binary ROC AUC, multiclass log loss and regression RMSE. Report complete task pairs and the sensitivity to training class priors or training regression means for failures. The numerical tie tolerance is 1e-10. The practical margins are 0.001 AUC and 1% relative loss, with a second view at 0.005 and 5%. Report per-seed results and intervals for the net proportion of practical wins over losses by resampling full task blocks 10,000 times within metric and panel with seed 701.

Check observed time equality using the prior thresholds of 5% per task and 2% pooled, for each pair and budget. Show all planned tasks and the subset within the task-level threshold. Report actual search, selection and refit time, minimum-trial counts, overruns, vote size and inference cost. Interpret results as an explanatory comparison on reused evaluation tasks. No outer scores inform the chosen prefix or the time controller.

```sh
python -m benchmarks.expanded_portfolio_build
python -m benchmarks.expanded_portfolio_run --smoke --workers 1
python -m benchmarks.expanded_portfolio_run --workers 4
python -m benchmarks.expanded_portfolio_report
```

The first command verifies the offline artifact. Add `--build` with different `--artifact` and `--report` paths to rebuild from the saved offline observations. Use separate `--checkpoints` and `--output` paths for a fresh measurement. The report can be regenerated from frozen fit records. Refitting against wall time can complete a different number of trials.
