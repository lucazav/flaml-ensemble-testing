# Which tabular AutoML method should we test next?

The [implementation plan](../../docs/superpowers/plans/2026-12-29-flaml-tree-portfolio.md) translates these findings into a tree-only FLAML experiment, with separate controls for initialization, adaptive search and selection.

**Recommendation for the next local experiment.** Test an ordered portfolio of inexpensive tree configurations followed by FLAML search and a small greedy weighted ensemble. Keep the existing single winner, native stacking and Azure-style vote as independent controls. Include an actual AutoGluon CPU run in a separate system comparison. These answer different questions. Can a change to FLAML improve its trade-off under the same constraints? How competitive would the resulting system be against another maintained implementation?

**Why start here?** Historical results favor AutoGluon on the exact OpenML tasks in this repository. Recent AutoGluon presets combine a portfolio with weighted selection even when they have zero stacking levels. Our timing data point to two costs we can actually change on CPU, the number of validation fits and the time spent scoring possible votes. The evidence supports testing the design. Its predictive performance remains unknown.

**Protect the comparison from dataset overlap.** The [full-paper review and source audit](PAPERS.md) found 28 of our 29 task IDs in TabRepo and six shared data sources in TabArena despite different identifiers. Keep those data out of portfolio training. The [screening table](overlap.csv) lists every TabArena v0.1 task and flags possible overlaps.

Research snapshot of 29 December 2026. Scope covers IID tabular binary and multiclass classification and single-output regression. This targeted technical review uses eleven full-text preprints, author reports, released implementations, public benchmark records and local measurements. The live TabArena leaderboard was inaccessible. All leaderboard comparisons use dated author snapshots.

## 1. What has worked on our actual datasets?

### Reanalysis of published results

The [AMLB project](https://github.com/openml/automlbenchmark/blob/dfe8d21871e2dec2b7cab6c9fbfe3575ce4dadc6/docs/website/papers.html) describes 71 classification and 33 regression tasks in its [JMLR study](https://jmlr.org/papers/v25/22-0493.html). We reprocessed the [maintainers' consolidated results](https://github.com/PGijsbers/amlb-results/blob/43a87ff4c44f847f5c785ca1c8714c8e9ddfb7f0/data/amlb_all.csv), selecting the 2023Q2 cohort. All 29 task IDs in the [original manifest](../../benchmarks/manifest.json) and [validation panel](../../benchmarks/validation_panel.json) matched, including names and metrics. The table compares five systems available at both [eight-core budgets](https://github.com/openml/automlbenchmark/blob/dfe8d21871e2dec2b7cab6c9fbfe3575ce4dadc6/resources/constraints.yaml).

| Historical system | 1 h mean rank ↓ | First | Wins / losses vs FLAML | 4 h mean rank ↓ | First | Wins / losses vs FLAML |
|---|---:|---:|---:|---:|---:|---:|
| AutoGluon 0.8.0 `best_quality` | **1.62** | **19** | **25 / 4** | **1.75** | **15** | **23 / 6** |
| LightAutoML 0.3.7.3 | 2.90 | 5 | 19 / 10 | 2.93 | 4 | 19 / 10 |
| H2O AutoML 3.40.0.4 | 2.93 | 1 | 18 / 11 | 3.04 | 1 | 19 / 10 |
| FLAML 1.2.4 | 3.59 | 3 | — | 3.61 | 5 | — |
| auto-sklearn 0.15.0 | 3.97 | 1 | 13 / 16 | 3.68 | 3 | 14 / 14 |

Each task contributes the mean of ten finite fold scores. Ranks use the common complete set of 29 tasks at one hour and 28 at four hours. At four hours auto-sklearn has only nine valid folds on socmob. Pairwise counts use every complete pair, including socmob for the other systems. Ties within 1e-10 split ranks. No pair against FLAML tied. The source uses upward-oriented scores, so [the derived table](historical_scores.csv) reverses the signs of both losses.

| AutoGluon vs FLAML | 1 h wins | Median improvement | 4 h wins | Median improvement |
|---|---:|---:|---:|---:|
| Binary ROC AUC | 7/9 | +0.003444 | 7/9 | +0.006546 |
| Multiclass log loss | 8/9 | 13.04% lower | 7/9 | 12.74% lower |
| Regression RMSE | 10/11 | 2.88% lower | 9/11 | 2.65% lower |

Improvements are paired by task before taking medians. Use AUC differences and `1 − AutoGluon loss / FLAML loss`. At one hour the original panel contributed 18/20 wins and the newer panel 7/9. Results range from an AUC increase of 0.00344 on bank-marketing to a drop in log loss from 0.21006 to 0.01172 on Jungle Chess. FLAML won on phoneme and PhishingWebsites at both budgets. On the **other 75 AMLB tasks**, AutoGluon won 52/72 complete pairs at one hour and 39/62 at four hours. Respectively three and thirteen pairs were incomplete. Differences in coverage can change this comparison.

**How many wins are substantial?** As an exploratory sensitivity check, count differences within ±0.001 AUC or ±1% of FLAML's loss as practically tied. AutoGluon's wins / ties / losses become 23 / 3 / 3 at one hour and 21 / 5 / 3 at four hours. Widen the margins to ±0.005 AUC or ±5% and the counts become 13 / 16 / 0 and 15 / 14 / 0. These illustrative margins were chosen after reviewing the data. A deployment decision needs thresholds based on actual costs.

**Serving cost changes the decision.** The same release also ran [`high_quality` with `optimize_for_deployment`](https://github.com/autogluon/autogluon/blob/v0.8.0/tabular/src/autogluon/tabular/configs/presets_configs.py). It sets full refitting and retains the best model for deployment. On our 29 tasks it beat FLAML 19 times at one hour and 21 at four hours. AutoGluon's `best_quality` beat that preset on 23 and 22 tasks respectively, while taking **35.26× and 61.57×** as long for prediction. These are medians of within-task ratios of mean fold `predict_duration`. They describe whole prediction jobs under the AMLB harness. Presets differ in multiple ways, so this is weak evidence about the effect of any one refit rule.

**Limits.** The historical budgets were allowances in hours. The repository uses FLAML 3.1.0, a restricted search space and measured fit budgets in seconds. Hardware, software versions and search seeds differ. Even with identical task IDs a historical score cannot be inserted into our matched-time ranking. The 29 tasks were selected for local feasibility. The broader comparison suggests the subset may favor AutoGluon.

## 2. Where the frontier has moved

[TabArena](https://github.com/autogluon/tabarena/tree/149be1ed1b9bb106bce5395423585945b0de04d4) distinguishes a **model** evaluated under a shared tuning protocol from a **system** that controls its own search, preprocessing and combination. Its [v0.1 suite](https://www.openml.org/s/457) has 51 IID datasets with 9–30 splits each. [Lite](https://github.com/autogluon/tabarena/blob/149be1ed1b9bb106bce5395423585945b0de04d4/examples/advanced/run_get_tabarena_datasets_from_openml.py) uses the first fold of the first repeat. Neither task IDs nor dataset IDs in the [OpenML metadata](https://www.openml.org/api/v1/json/study/tabarena-v0.1) overlap our 29. Derived copies can still share raw data. BeyondArena extends the question to grouped and temporal data, which require different validation rules.

The [source audit](PAPERS.md) matched all compared predictor rows for six datasets after accounting for column changes and duplicates. Exclude these six from an independent confirmation panel.

### A dated comparison with known coverage

The [AutoGluon 1.6.0 release report](https://github.com/autogluon/autogluon/blob/v1.6.0/docs/whats_new/v1.6.0.md#tabular) gives the following **author-reported** results on 51/51 TabArena-Lite tasks. This extract retains the original ranks among all entries and the reported timing columns.

| Entry | Elo ↑ | Rank ↓ | Improvability (%) ↓ | Train s | Infer s |
|---|---:|---:|---:|---:|---:|
| AutoGluon 1.6 `noncommercial` | 1821 | 6.2 | 5.8 | 159 | 7.0 |
| Google TabFM default | 1791 | 7.0 | 5.1 | 613 | 138.4 |
| AutoGluon 1.6 `extreme` | 1745 | 8.5 | 6.8 | 137 | 6.2 |
| AutoGluon 1.5 `extreme` 4 h | 1638 | 12.9 | 7.9 | 3758 | 27.4 |
| TabPFN-3 default | 1632 | 13.2 | 9.1 | 26 | 2.4 |
| AutoGluon 1.4 `best` 4 h | 1516 | 20.0 | 12.1 | 8869 | 33.8 |

The ranking depends on the measure. TabFM has the lowest reported improvability in this extract, while AutoGluon `noncommercial` leads on Elo. Elo depends on the comparison field. These numbers cannot be compared across benchmark editions or converted into expected AUC or RMSE gains here. The authors recommend a GPU for `extreme`. The available local machine has four CPU cores and no visible NVIDIA GPU.

The later [method registry](https://github.com/autogluon/tabarena/blob/149be1ed1b9bb106bce5395423585945b0de04d4/packages/tabarena/src/tabarena/contexts/tabarena/methods.py) includes additional systems. For example, [TabPFN-4-Plus](https://github.com/autogluon/tabarena/blob/149be1ed1b9bb106bce5395423585945b0de04d4/packages/tabarena/src/tabarena/systems/tabpfn_plus/info.py) uploads and preprocesses at fit time, then performs in-context learning at prediction. [Thinking mode](https://github.com/autogluon/tabarena/blob/149be1ed1b9bb106bce5395423585945b0de04d4/packages/tabarena/src/tabarena/systems/tabpfn_thinking/info.py) searches and ensembles on the provider's servers during fit. The [development audit](https://github.com/autogluon/tabarena/blob/149be1ed1b9bb106bce5395423585945b0de04d4/packages/tabarena/src/tabarena/contexts/tabarena_v0pt2/arena/REPORT.md) flags missing pretraining contamination checks for several entries. A missing check leaves overlap unresolved. These distinctions preclude declaring a universal current winner from the release table.

The [later full TabArena comparison](PAPERS.md#3-other-methods-that-could-change-the-result) in the TabPFN-3.5 technical report puts TabPFN-3.5-Thinking and TabPFN-3.5 ahead of AutoGluon by Elo on 816 splits. It uses GPU infrastructure. A separate GPU study would be needed to evaluate these systems locally.

### What the AutoGluon code actually does

- **Search before the target arrives.** [TabArena's portfolio algorithm](https://github.com/autogluon/tabarena/blob/149be1ed1b9bb106bce5395423585945b0de04d4/packages/tabarena/src/tabarena/portfolio/zeroshot_selection.py) ranks configurations within each meta-training task. It greedily adds the configuration that minimizes the mean best rank obtainable from the enlarged set. This rewards complementary coverage. [The generator](https://github.com/autogluon/tabarena/blob/149be1ed1b9bb106bce5395423585945b0de04d4/packages/tabarena/src/tabarena/portfolio/greedy_portfolio_generator.py) also supports cost and family constraints. Target validation still determines which models work together.
- **Different presets use different architectures.** In [1.6.4](https://github.com/autogluon/autogluon/blob/v1.6.4/tabular/src/autogluon/tabular/configs/presets_configs.py), `best_quality` uses a zero-shot portfolio with automatic and dynamic stacking settings. `extreme` configures one set of eight bag folds, **zero stacking levels**, dynamic stacking off, a model-count stopping callback and a 40-position weighted ensemble. The [commercial portfolio](https://github.com/autogluon/autogluon/blob/v1.6.4/tabular/src/autogluon/tabular/configs/zeroshot/zeroshot_portfolio_commercial_2026_08_05.py) orders Nori-30M, TabICLv2, TabDPT-Turbo, LightGBM with TabPrep, another LightGBM, CatBoost and RealMLP, with row-count limits. The [noncommercial portfolio](https://github.com/autogluon/autogluon/blob/v1.6.4/tabular/src/autogluon/tabular/configs/zeroshot/zeroshot_portfolio_noncommercial_2026_08_05.py) adds TabPFN-3.
- **Weight selection is separate from bagging.** [Greedy ensemble selection](https://github.com/autogluon/autogluon/blob/v1.6.4/core/src/autogluon/core/models/greedy_ensemble/ensemble_selection.py) starts empty, tests additions to a running average with replacement, prefers existing members on numerical ties and supports seeded or secondary-metric tie breaking. It can retain the earliest best prefix. Forty selections may represent very few distinct models. [Our Azure-style selector](../../flaml_ensemble/selection.py) initializes with one to five near-best candidates, uses individual performance and trial order for ties, and normally has 15 positions. [The adapter](../../flaml_ensemble/automl.py) refits distinct members on the full training data. A full-data refit and prediction by an average of fold models are different estimators.

## 3. Alternatives worth testing, and when

| Approach and primary implementation | Mechanism | Relevance to this repository |
|---|---|---|
| Cost-aware search in [FLAML 3.1.0](https://github.com/microsoft/FLAML/blob/5f950e814dcd1773e0fe0d4383c32da13586cdcd/flaml/automl/automl.py) | Spend trials adaptively on promising configurations, with support for cost-aware learner choice and sample sizes. | Our controlled runs fix round-robin scheduling and disable sampling. Also benchmark an unrestricted native configuration before drawing conclusions about FLAML defaults. |
| Portfolio warm starts and multi-fidelity search in [auto-sklearn 2](https://github.com/automl/auto-sklearn/blob/b7ff90c49c50d5b764713185edf62356415fd515/autosklearn/experimental/askl2.py) and [SMAC](https://github.com/automl/SMAC3/blob/841488796a82944b7c753c62eec3dfb74f72585e/smac/facade/multi_fidelity_facade.py) | The classifier selects among search and validation policies. Successive halving promotes promising configurations from cheaper evaluations. | The portfolio idea transfers to both task types. Measure cheap-to-full rank correlation before eliminating trials on partial data. Our existing baseline uses all rows. |
| Stacking in [H2O AutoML](https://github.com/h2oai/h2o-3/blob/41c9f34af4825c940643733c59bc6344fabf1a84/h2o-docs/src/product/automl.rst) | Train a [metalearner](https://github.com/h2oai/h2o-3/blob/41c9f34af4825c940643733c59bc6344fabf1a84/h2o-docs/src/product/data-science/stacked-ensembles.rst) on aligned out-of-fold predictions or a blending frame. AUTO supports a nonnegative GLM. | A regularized linear combiner is a useful control on the same prediction matrix. Native FLAML stacking has its own training and refit policy. |
| Continuous blending in [LightAutoML](https://github.com/sb-ai-lab/LightAutoML/blob/2757cfd4143d18a4afcf9ddc1125bd42e3db6b6a/lightautoml/automl/blend.py) | Start from uniform weights, optimize coordinates by bounded scalar search, renormalize and prune small weights. | Test as a second combiner. In regression, minimizing squared error over nonnegative weights summing to one gives a convex alternative with the same minimizer as pooled RMSE. |
| Resource constraints in [MLJAR](https://github.com/mljar/mljar-supervised/blob/2187ce363f706ab8a203b9c5f3be79bc20149f97/supervised/ensemble.py) | Greedy selection over 30 positions with optional limits on distinct members, prediction cost and minimum gain for a new member. | Repeating an existing model changes its weight at no additional refit cost. Limit distinct configurations separately from selection positions. |
| CPU boosting in [Hyperbox](https://github.com/wakamex/hyperbox/blob/f0694afd96c944a804af994361f8b01f7611824d/src/auto.rs) | Share feature binning across boosting chains within a fold. Combine out-of-fold predictions with task-specific rules, including greedy binary selection and multiclass logit aggregation with temperature fitting. | Useful CPU system comparator. Pooling logits changes calibration, so compare that step separately from probability averaging. |
| Strong defaults and efficient neural ensembles in [PyTabKit](https://github.com/dholzmueller/pytabkit/tree/d232eecd47b127b29da0378423cb475b88fb0e80) and [TabM](https://github.com/yandex-research/tabm/tree/b53fd7cf2d9be2d66b918ca6cf66e0365e4ce11c) | Ensemble-TD blends RealMLP, XGBoost, LightGBM and CatBoost. TabM shares parameters across multiple MLP predictions. | Test added learners in a separate experiment. Adding CatBoost or a neural model changes the candidate pool and can obscure the effect of selection. |
| In-context models in [TabICLv2](https://github.com/soda-inria/tabicl/tree/45026c212f5f9a8bdebfa9a052bee8356acf94c6), [TabPFN](https://github.com/PriorLabs/TabPFN/tree/9f2298842e30637dd90d0eb4b4c3c18e6bc73c6d) and [TabFM](https://github.com/google-research/tabfm/tree/e546c6c5305ca589091d3836947e2a8508b4b0ee) | Reuse pretrained priors, conditioning on the target training table. Some work occurs on the first prediction or each new batch. | Use a separate hardware and licensing track. TabPFN documents a 5,000-sample CPU limit for its 3/3.5 family. TabPFN-3/3.5 and TabFM v1 weights have separate use restrictions. Check exact checkpoints and training overlap. |

### Why defer more elaborate weight optimization?

The authors of [CMA-ES for post-hoc ensembling](https://github.com/LennartPurucker/CMA-ES-PostHocEnsemblingAutoML/tree/dd1977b44996df9217ae84c5025f90c152e41517) report metric-dependent results over 71 classification tasks. CMA-ES improved balanced accuracy but overfit ROC AUC, and normalizing weights helped. The [population-based quality-diversity study](https://github.com/LennartPurucker/PopulationBasedQDO-PostHocEnsembleSelectionAutoML/tree/b35206730885cafe766c53c7d7094ce2406c3efb) reports significant gains only on validation data. Neither establishes a regression gain here. More opportunities to optimize against a reused holdout can increase selection bias. Measure outer performance and validation optimism together.

## 4. What fits our budget?

### Reanalysis of the local three-way studies

On the [first 20 tasks](../../results/multiseed/REPORT.md), our vote beat an independent FLAML winner on 18. On the [next nine](../../results/validation/REPORT.md) it won 2/9 at 1× and 6/9 at both 2× and 4×. At 2× it won all three regressions. Crucially, the single winner from the voting search lost to the independently trained single model on all nine tasks. The latter averaged 43.94 trials against 32.28 for voting. Comparing only to the winner from the same search would hide the opportunity cost.

The [cost analysis](evidence.py) sums seconds for each step and divides by total elapsed vote fit seconds in the same group. The two measured steps are already included in fit time. Extra refitting excludes any reused FLAML winner.

| Panel | Metric | Greedy selection | Extra refitting |
|---|---|---:|---:|
| Original 20 | ROC AUC | 40.9% | 6.6% |
| Original 20 | Log loss | 16.3% | 13.9% |
| Original 20 | RMSE | 4.5% | 12.7% |
| Newer nine at 2× | ROC AUC | 26.8% | 14.3% |
| Newer nine at 2× | Log loss | 24.1% | 7.3% |
| Newer nine at 2× | RMSE | 3.0% | 14.4% |

For classification, first verify a faster metric path against the reference, including tied AUC scores, probability clipping and class order. [TabArena's log-loss implementation](https://github.com/autogluon/tabarena/blob/149be1ed1b9bb106bce5395423585945b0de04d4/packages/tabarena/src/tabarena/metrics/_fast_log_loss.py) uses true-class probabilities. Once probabilities sum to one per row, the probability of the true class in an average is just the average of those entries. Keep the full probability matrix for prediction. [Binary AUC](https://github.com/autogluon/tabarena/blob/149be1ed1b9bb106bce5395423585945b0de04d4/packages/tabarena/src/tabarena/metrics/_fast_roc_auc.py) needs the ordering of positive-class scores, including correct treatment of ties. For regression, refits offer more scope for savings than scoring.

### New experiment using training data only

[261 measured fits](validation_cost.csv) cover 29 tasks × three seeds × three validation methods. Each used the **outer fold 0 training partition only**, 18 FLAML 3.1.0 trials, RF, Extra Trees and LightGBM with 4–128 trees, one model thread and four concurrent workers. The [script](validation_cost.py) rotates method order over seeds 42, 137 and 2026. Timing spans the entire `CaruanaAutoML.fit` including selection and full-data refits. It makes no outer predictions. Changing validation can change the trial sequence even at fixed trial count.

| Panel and nominal budget | 20% holdout within budget | 3-fold CV within budget | 8-fold CV within budget |
|---|---:|---:|---:|
| Original 20 | 20/20 | 9/20 | 1/20 |
| Newer nine at 1× | 3/9 | 0/9 | 0/9 |
| Newer nine at 1.5× | 7/9 | 1/9 | 0/9 |
| Newer nine at 2× | 9/9 | 2/9 | 0/9 |
| Newer nine at 4× | 9/9 | 7/9 | 0/9 |

Use the median across seeds per task and method, then the median of task-level ratios to holdout. Three folds cost **2.66×** on the first panel and **2.53×** on the second. Eight folds cost **6.87×** and **6.78×**. Each row for the newer nine compares the same measurements with another allowance. The published controller balances 30 fits per task, so these one-fold counts are indicative. CV here generates out-of-fold predictions and refits selected models. AutoGluon's fold bagging can keep and average multiple fitted models. The pilot estimates validation cost in our adapter and gives no accuracy estimate for either system.

## 5. Proposed implementation and evaluation

### Local candidate

1. **Generate a portfolio offline.** Evaluate a prespecified grid from the existing RF, Extra Trees and LightGBM search spaces on separate meta-training tasks. Exclude all 29 target datasets, known variants and any future confirmation panel. Rank by inner validation loss within task. Greedily minimize the mean best rank described above, breaking ties by measured training cost and then configuration ID. Freeze the ordered configurations, task provenance and offline compute. If no qualifying meta-training data are available, report a hand-set list as a distinct baseline.
2. **Fit under the existing clock.** Try a short prefix of the list, then let FLAML spend the balance on adaptive search. Reserve time for selection and full refits from training-only timing estimates. Preserve the baseline's 20% internal holdout. Disallow access to outer labels, scores and fold-specific artifacts from other runs. Retain up to 50 valid, aligned validation predictions with unique configuration IDs.
3. **Select greedily.** Start with the best validation candidate. At position `k+1`, score `(k × current_average + candidate) / (k+1)` for every eligible candidate, including previous choices. Prefer existing members on numerical ties, then individual score and trial ID. Start with 15 total positions and at most three distinct members. Continue through temporary plateaus and keep the earliest best prefix, including the single model. The cap of three is a hypothesis about refit and prediction cost.
4. **Serve the retained prefix.** Refit each distinct member once, reuse a matching full-data winner and normalize counts by prefix length. Expose search, selection, refit times, candidate identifiers, trajectory, weights, validation improvement and actual fit overruns. Record a fallback if only one member survives. Keep the existing Azure-style defaults unchanged.

### How to attribute gains

| Comparison | Hold constant | Question |
|---|---|---|
| Reference selector vs faster metric code | Cached predictions, trial order, metric and tie rules | Do scores, trajectories and final weights agree before measuring speed? |
| Azure-style vs single-start greedy vs capped greedy | Same cached candidates, 15 positions | Do initialization and distinct-member limits change selection or prediction cost? |
| FLAML alone vs ordered portfolio alone vs portfolio followed by FLAML | Same selector, families, search bounds and time | How much does adaptive search add to the ordered list? |
| Holdout vs three-fold CV | Same portfolio and total time | Can better validation compensate for fewer trials? |
| Full refit vs averaging the three fold models at 4× | Same selected configurations and out-of-fold predictions | What is the effect of retaining fold models on quality and serving cost? |
| 15 vs 40 positions, continuous blending as a separate arm | Same validation predictions | Does finer weight resolution transfer to outer folds? |

Reuse cached predictions only for diagnostics. A faster implementation may buy more trials. Refit each independent procedure from scratch to measure that effect. Implement the changes as opt-in components in this repository before considering an upstream API.

### Benchmark contract to freeze before new runs

- **Primary comparison.** Run four independent procedures on the [original 20](../../benchmarks/TIME_PROTOCOL.md) and [newer nine](../../benchmarks/VALIDATION_PROTOCOL.md) separately, with the original budget and the 1×, 2× and 4× ladder respectively. Use 2× as the primary level on the second panel. Keep [1.5×](../../benchmarks/VALIDATION_SUPPLEMENT.md) exploratory. Primary contrast is the proposed procedure against the existing vote. Also compare against independent FLAML single and stack.
- **Pairing and timing.** Use ten official folds, repeat and sample zero, seeds 42, 137 and 2026, identical fingerprints and one CPU thread per model. Repeat all controls in the same environment. Charge full fit time, including preprocessing, selection, refitting and any time overrun. Retain the 5% per-task and 2% overall timing checks for totals over all fits. Flag mismatches and failures. At 1× stacking already missed the task tolerance on seven of nine datasets.
- **System control.** Run real AutoGluon 1.6.4 with [`best_quality_v150` and its CPU portfolio](https://github.com/autogluon/autogluon/blob/v1.6.4/tabular/src/autogluon/tabular/configs/zeroshot/zeroshot_portfolio_cpu_2025_12_18.py) and native FLAML with its ordinary search policy. [AutoGluon's dependencies](https://pypi.org/pypi/autogluon.tabular/1.6.4/json) conflict with [our NumPy, pandas and scikit-learn pins](../../benchmark-constraints.txt). Use a separate compatible environment and rerun controls there. Log skipped models, startup cost, coverage and memory. If seconds are insufficient, give every system the same separately reported longer budget.
- **Analysis.** Maximize binary ROC AUC, minimize multiclass log loss and regression RMSE. Average seeds within fold, then folds within dataset. Report ranks, wins/ties/losses, absolute AUC and relative loss changes, per-seed sensitivity and paired bootstrap intervals resampling datasets within each panel. Keep failures visible and publish denominators. Inspect extreme log loss on car and the repeated-feature sensitivity for PhishingWebsites. Report cold and warm prediction times on identical batches, artifact size and peak RAM. For in-context models include time to first predictions as well as fit time.
- **Decision.** Define the smallest worthwhile metric gains and deployment limits before collecting new scores. Advance only if the primary gain survives the cost controls and sensitivity analyses. These 29 tasks have already influenced design. Reserve a separate, provenance-checked panel for confirmation before recommending a change to defaults. Up to 45 TabArena tasks remain after excluding the six shared sources. Screen the remaining candidates for aliases and overlap with any meta-training and pretraining data.

## Research references

See the [paper-by-paper evidence and audit](PAPERS.md) for versioned sources, methods, limitations and the sensitivity check using AMLB's constant-predictor imputation.

- Benchmark design and cross-dataset portfolios — [AMLB](https://jmlr.org/papers/v25/22-0493.html), [TabRepo](https://arxiv.org/abs/2311.02971), [TabArena](https://arxiv.org/abs/2506.16791) and [BeyondArena](https://arxiv.org/abs/2606.30410).
- Post-hoc ensemble optimization — [CMA-ES and normalization](https://arxiv.org/abs/2307.00286) and [population-based quality-diversity optimization](https://arxiv.org/abs/2307.08364).
- Neural models and feature generation — [TabM](https://arxiv.org/abs/2410.24210), [TabPFN v2](https://doi.org/10.1038/s41586-024-08328-6), [TabICLv2](https://arxiv.org/abs/2602.11139), [TabPrep](https://arxiv.org/abs/2606.02384) and [TabPFN-3.5](https://arxiv.org/abs/2609.17895).

## Reproduce the evidence

Run from the repository root. The [historical analysis](evidence.py) needs only standard Python 3.10+ and the checked-in local results. It verifies the SHA-256 of the pinned source file. Pass `--source /path/to/amlb_all.csv` to use a local copy. [Historical scores](historical_scores.csv) include both budgets for all 104 tasks. The `other` panel is used for the coverage check. Empty cells indicate missing complete results. The two `_seconds` columns are means of the historical prediction durations.

```sh
python research/automl/evidence.py --output /tmp/amlb-replay.csv
cmp research/automl/historical_scores.csv /tmp/amlb-replay.csv
python -m research.automl.validation_cost --summarize
```

To remeasure costs, follow the [installation and benchmark instructions](../../README.md), use the same local OpenML cache and run the command below. The measurements vary with hardware and process contention. The saved observations are sufficient for regenerating the timing table.

```sh
python -m research.automl.validation_cost --output /tmp/validation-cost.csv
```
