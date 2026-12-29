# Does Caruana voting improve FLAML 3.1.0?

**The weighted vote improved the mean test score on 10 of 20 tasks, tied on five and lost on five.** Choosing between the vote and the single winner on inner validation improved that record to 11 wins, seven ties and two losses. Native FLAML stacking had the best mean rank. It beat the vote on 13 tasks and cost more training time on this machine.

The strongest result for voting came from binary classification. All six tasks gained ROC AUC, including all four in the separate extension. For a future FLAML contribution, these results support offering voting as an option alongside the existing stack. They provide little evidence for making voting the default.

[See all task means, paired deltas and ranks](TABLES.md) · [Reproduce the runs](../README.md#reproduce-the-benchmark) · [Read the prespecified plan](../IMPLEMENTATION_PLAN.md)

## Main results

Every count below compares scores on the same official outer folds. A task win means the first method has a better mean over its ten folds. Ties use absolute tolerance 1e-10. No raw scores were averaged across incompatible metrics.

| Comparison | Task wins | Ties | Losses | Fold wins | Ties | Losses |
|---|---:|---:|---:|---:|---:|---:|
| Vote vs standard FLAML, primary | 10 | 5 | 5 | 92 | 52 | 56 |
| Auto vs standard FLAML | 11 | 7 | 2 | 82 | 90 | 28 |
| Stack vs standard FLAML | 14 | 0 | 6 | 128 | 0 | 72 |
| Vote vs Stack | 7 | 0 | 13 | 81 | 0 | 119 |
| Auto vs Stack | 7 | 0 | 13 | 82 | 0 | 118 |

![Wins, ties and losses on paired folds for the vote, automatic choice and stacking against FLAML](folds.svg)

**Binary classification** — Voting won 50 of 60 folds. The average change across the six task means was +0.01208 ROC AUC, ranging from +0.00132 on kr-vs-kp to +0.02240 on blood-transfusion-service-center. Auto selected the vote on all 60 folds. Voting beat stacking on three of the six task means.

**Multiclass classification** — On five tasks the selected vote collapsed to a single member in every fold. On cmc, multiple candidates entered the initial prefix, which the greedy search can extend but cannot shrink. The resulting mean log loss increased from 0.918916 to 0.922135. Auto kept the single winner in all 60 multiclass folds. This behavior explains why raw voting and a validation gate need separate evaluation.

**Regression** — Voting improved mean RMSE on four tasks and worsened it on four. Auto improved five means, tied on wine_quality and regressed slightly on abalone and colleges. For example, on house_prices_nominal the mean RMSE fell from 36,296.68 to 35,425.70 with voting and to 32,942.15 with stacking. On colleges, Auto raised RMSE from 0.161863 to 0.162181. Stacking beat voting on seven of eight regression tasks.

**Stability across groups** — On the original eight tasks, Vote recorded 4/1/3 and Auto 5/3/0 in wins/ties/losses against the single winner. On the 12 additional tasks, both recorded 6/4/2. The extension includes the two regression losses for Auto. The original eight were evaluated before the extension was requested. The second group was fixed before scoring it and the same final code ran on both groups.

**Ranks** — Ranking the four distinct strategies on each task mean and splitting ties gives Stack 2.00, Auto 2.35, Vote 2.60 and standard FLAML 3.05. Lower is better. The per-run JSON files also contain fold ranks that include the adapter's own single winner as a diagnostic. Those ranks answer a different question.

## Protocol and checks

- Sources were the [OpenML AutoML Benchmark classification suite 271](https://www.openml.org/s/271) and [regression suite 269](https://www.openml.org/s/269). The [manifest](../benchmarks/manifest.json) identifies the 20 datasets and pins the row order, version, ignored attributes and official split files. We used repeat 0, sample 0, folds 0–9. No folds failed or required a second attempt.
- Each fit used only its outer training partition. The search used a 20% internal holdout, 15 trials in round-robin order over RF, Extra Trees and LightGBM, seed 42, one model thread and no time cutoff. Sampling, class augmentation and label overlap were disabled. This fixes search effort by trial count. Post-search computation varies by method.
- **Standard FLAML** ran the original `AutoML.fit(ensemble=False)` independently. The adapter's own single winner agreed in learner, best configuration and validation score on all 200 folds. The largest absolute difference across all corresponding test predictions was zero. This check isolates the effect of ensembling under the tested schedule.
- **Vote** ran Caruana selection with replacement for 15 total positions over the eligible candidates. Every search provided all 15 trials. It refitted distinct selected configurations on the full outer training data and reused FLAML's own refit where possible.
- **Auto** chose between the above outputs solely on inner validation. It picked the vote in 110 folds and the single winner in 90. The gate treats scores within absolute tolerance 1e-15 plus relative tolerance 1e-14 as a tie. This prevents a repeated copy of one model from winning on floating-point noise. The raw vote and its selection trajectory are unaffected.
- **Stack** ran a second independent FLAML control with `ensemble={"n_jobs": 1}`. All 200 fitted models were native scikit-learn stacks. The meta-learner was logistic regression on 120 classification folds and RidgeCV on 80 regression folds. FLAML included input features in 130 stacks. The other 70 used predictions alone. The search score recorded in that run belongs to the underlying single winner. Only outer predictions were used to evaluate the stack.
- The second experiment fitted the adapter again. Its selected members, trajectories, strategies and held-out scores matched across controls. The [report generator](../benchmarks/report.py) checks these conditions and the consistency of all weights and decisions. The two runs contain 200 distinct test partitions in total.

## Cost and size

Times are wall-clock seconds per fold averaged across all 200 folds on this machine. Three processes ran different folds in parallel, with one computational thread per model. The control always fitted first. Timing excludes downloading data and computing external scores.

| Paired experiment | Control fit | Adapter fit | Control prediction | Vote prediction | Auto prediction |
|---|---:|---:|---:|---:|---:|
| Standard FLAML | 0.327 | 0.528 | 0.0124 | 0.0187 | 0.0195 |
| Native stack | 0.940 | 0.510 | 0.0170 | 0.0183 | 0.0163 |

The adapter averaged **1.62×** the training time of standard FLAML in the primary run. Its search including the standard refit took 0.331 s, selection 0.132 s and additional refits 0.063 s. In the stacking experiment it took **54%** of the stack's fit time. These estimates depend on dataset size, machine load, library versions and call order. Auto fits both choices, so it pays the voting cost even when serving the single model.

The retained prefix averaged 11.01 selections, with 4.05 distinct trial IDs and 6.96 repeated positions. There were one to nine distinct members. Models from the same learner family with different configurations coexisted in 134 of 200 votes. Auto used 3.41 members per prediction on average. These counts describe the predictors used, without measuring model bytes or the extra objects retained for strategy switching.

## What matched Azure

The [optional parity diagnostic](../benchmarks/azure_parity.py) executed the selected methods of Microsoft's public `azureml-automl-runtime==1.62.0.post1` from a digest-verified wheel. Both selectors received the same held-out predictions, metric evaluator and candidate ranking. The cases included signed thresholds, ties, classification, regression, weights and CV.

All **58 synthetic matrices and 20 real matrices** matched exactly on the complete sequence of trial IDs, best prefix length, ID-to-weight mapping and best score. Each real matrix used the validation data from the search inside outer fold 0, yielding 300 trial predictions across tasks. The [parity artifact](azure-parity.json) records the package and input digests, sequences, scores and weights. Separate offline tests compare the final probability and regression averages against scikit-learn voting on the same refitted members.

This tests the selector in isolation. FLAML supplies models, metric evaluation, preprocessing and refits. Managed Azure training, deployment and service-side selection of the overall winner were outside the experiment.

## Limitations and next test

- This is a small, CPU-bounded subset of official tasks with a single search seed, three learner families and short searches. It is an exploratory comparison under fixed settings. The results are unsuitable for an official leaderboard claim or a conclusion about arbitrary FLAML defaults.
- Outer folds share training examples. Also, disjoint row IDs can have identical feature values. For example, 300 of 748 held-out rows on blood-transfusion-service-center and 1,976 of 6,497 on wine_quality had a matching input vector in the corresponding training partition. Vehicle and segment also include related observations. The official splits were retained. Scores do not estimate generalization to entirely new groups.
- FLAML's common input preprocessing is fitted on the outer training rows before its internal split. The same validation data guide search, ensemble selection and the automatic choice. An independent outer test limits evaluation bias. Inner scores remain optimistic.
- Stack performance varied substantially. On pc4 and steel-plates-fault, repeating fold 0 with `ensemble=True` gave exactly the reported stack scores. Both logistic meta-learners reached 100 iterations, their configured limit. This observation does not establish a cause for the performance differences.
- Before proposing a default change, compare larger search budgets and multiple seeds on additional untouched tasks. Include an equal-wall-time comparison, measure peak memory and repeat with inner CV. The current code supports CV, while the reported benchmark uses holdout throughout.

[Primary records](benchmark.json) · [Stacking records](stacking.json) · [Selector parity](azure-parity.json) · [Task tables](TABLES.md)
