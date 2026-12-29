# Evidence from the full papers and an overlap audit

**Keep the FLAML portfolio experiment, with two changes.** Build the portfolio outside both evaluation panels and include a portfolio-only control. Reserve a separate test of averaging fold models. These changes let us distinguish gains from prior knowledge, adaptive search and the deployment rule.

This supplement to the [main review](README.md) examines methods, results and limitations in eleven versioned preprints. The literature tables reproduce selected author-reported values. The checks against our OpenML manifests and the comparison of predictor rows are new calculations. No fourth method has been trained.

## 1. Which datasets are actually new?

### TabRepo shares 28 task IDs with the 29 in this repository

[TabRepo v3, Tables 4–6](https://arxiv.org/pdf/2311.02971v3#page=19) lists 200 OpenML tasks. The exact matches comprise **19/20** on the first panel and **9/9** on the second. Only `kr-vs-kp` (359965) lacks an exact task-ID match. This finding concerns the data available to construct a portfolio. It does not show which tasks influenced any particular released model.

TabRepo's own portfolio experiment (§5) leaves the test dataset out of meta-training. Importing an ordered list learned on the full collection would forfeit that protection. Exclude both local panels and their derivatives from **all** offline scoring, configuration selection and stopping-policy development. Freeze the resulting list before running the comparisons. If a third-party preset's provenance is unknown, record that uncertainty in the external system comparison.

### TabArena shares six source datasets despite different IDs

[TabArena v4, Table B.2](https://arxiv.org/pdf/2506.16791v4#page=40) contains 51 tasks. All 51 have different task and dataset IDs from ours. Six have identical dataset names. For these six, the [audit](overlap.py) downloaded the two versions of each ARFF file and removed the target. It compared multisets of aligned predictors, so changing row order has no effect and one repeated row cannot cover multiple rows in the other file. Numbers are compared as floats without rounding. Text is stripped and case-folded.

| Dataset | Our OpenML task | TabArena OpenML task | Compared predictors | Matched / TabArena rows | Our rows |
|---|---:|---:|---:|---:|---:|
| [bank-marketing](https://www.openml.org/d/46910) | 359982 | 363618 | 5 | 45,211 / 45,211 | 45,211 |
| [blood-transfusion-service-center](https://www.openml.org/d/46913) | 359955 | 363621 | 4 | 748 / 748 | 748 |
| [credit-g](https://www.openml.org/d/46918) | 168757 | 363626 | 7 | 1,000 / 1,000 | 1,000 |
| [diamonds](https://www.openml.org/d/46923) | 233211 | 363631 | 9 | 53,940 / 53,940 | 53,940 |
| [qsar-biodeg](https://www.openml.org/d/46952) | 359956 | 363696 | 41 | 1,054 / 1,054 | 1,055 |
| [wine_quality](https://www.openml.org/d/46964) | 359935 | 363708 | 11 | 6,497 / 6,497 | 6,497 |

For blood transfusion, diamonds and QSAR the comparison uses every predictor. For wine it uses all eleven original predictors and omits the added wine color. For bank marketing it uses age, balance, campaign, pdays and previous. TabArena removed several contact-related fields, including call duration. For German credit it uses seven numeric fields shared across the two encodings. The OpenML descriptions document these sources and transformations. Matching projected rows is evidence of shared data, without establishing identity of targets or individual people.

**Reserve at most 45 TabArena candidates for new evaluation** after excluding those six. The [51-row audit](overlap.csv) also flags 16 names against TabRepo, including the six. The screen compares case-insensitive names truncated to the 20 characters shown in TabRepo. If using the remaining TabRepo data for meta-training, either remove all flagged source families from meta-training or quarantine those 16 TabArena entries, leaving at most 35 candidates. Name matches can be ambiguous and aliases can escape detection. Check upstream sources, variants and pretraining provenance before treating any remaining entry as independent.

## 2. What the portfolio studies establish

### Portfolio construction and greedy voting solve different problems

[TabRepo v3, §5, Figure 5 and Appendix A](https://arxiv.org/pdf/2311.02971v3#page=7) learns the sequence of configurations across other datasets. At deployment, it evaluates that sequence until time runs out. The ensemble then learns weights on the target's validation predictions. The paper simulates these decisions from stored outcomes and model timings. Its budget accounting differs from our measurement of a complete fit.

| CPU method | Normalized error at 1 h ↓ | At 4 h ↓ |
|---|---:|---:|
| Portfolio with greedy ensemble | **0.376** | **0.365** |
| AutoGluon | 0.393 | 0.389 |
| Portfolio with single validation winner | 0.444 | 0.434 |
| FLAML | 0.530 | 0.513 |

Source tables 15 and 1. Normalization uses the best and median loss in the comparison field and clips scores to [0, 1]. These are dimensionless scores, independent of the historical reanalysis in this repository. The authors report a statistical tie between portfolio ensembling and AutoGluon in their critical-difference analysis. The numeric ordering alone does not establish superiority.

Three quantities deserve separate controls.

- **Portfolio length.** TabRepo allowed up to 200 configurations. Figure 5c reports that a portfolio of 15 already surpassed AutoGluon numerically under the four-hour setup. In our shorter regime compare short prefixes of lengths 3 and 15 and report how many actually finish.
- **Selection steps.** The main experiment used 40. The best observed normalized error in Figure 5d occurred at 15, with little benefit from additional steps. Keep our existing 15-step budget primary and compare 40 as a sensitivity check.
- **Distinct members.** Repeated selections change weights without adding another refit. The proposed cap of three distinct members has no direct support from the above ablation. Compare it to uncapped selection on exactly the same predictions.

[TabArena v4, §3.2 and Appendices C.3–C.5](https://arxiv.org/pdf/2506.16791v4#page=47) also simulates a leave-one-dataset-out portfolio of size 200 and 40 selection steps in Figure 7. Its ordinary tuning experiment ensembles configurations **within** a model family. The cross-family simulation and the original paper's leaderboard answer different questions. Our added FLAML search after the portfolio is a new hypothesis. Compare the frozen portfolio alone, the original FLAML search alone and their combination under the same clock and selection rule.

### Validation and deployment both matter

[TabArena Figure 6](https://arxiv.org/pdf/2506.16791v4#page=8) finds that a holdout can underestimate peak quality and favor already ensembled models. Its eight-fold procedure averages fold-model predictions at inference. The cost pilot here generated out-of-fold predictions and refit the selected configurations. It cannot determine which final predictor wins. Even the [original AutoGluon paper, §4.3 and Table S5](https://arxiv.org/pdf/2003.06505v1) found real benefits from stacking and repeated bagging in its setting. A recent zero-stack preset gives no general reason to drop our stacking control.

Start with holdout to preserve comparability at short budgets. At 4×, add a three-fold experiment using the same out-of-fold prediction matrix for selection. Compare refitting once per selected configuration with retaining and averaging the three fold models. Report training cost, memory, artifact size and inference for both. Charge refits to one arm and storage and prediction of multiple estimators to the other. When comparing complete procedures, let each use its remaining time for search and rerun independently.

## 3. Other methods that could change the result

- **Feature engineering.** [TabPrep v1, §4 and Appendix B.3](https://arxiv.org/pdf/2606.02384v1#page=22) reports an 85% win rate for PrepLightGBM over LightGBM on TabArena. The augmented search applied TabPrep to 25% of 200 configurations. This motivates a later arm that includes a transformed LightGBM alongside plain LightGBM. Fit transforms inside each inner training split and cross-fit target encodings there. Measure the transformation cost separately.
- **Optimizing more weights.** [CMA-ES v1, Table 6](https://arxiv.org/pdf/2307.00286v1) reports 10.97 active members for unnormalized CMA-ES versus 4.76 for greedy selection on binary AUC. The explicit normalization variant used 5.26. The study used AutoGluon pools of 2–24 models. [Q(D)O-ES v2, §§5–6](https://arxiv.org/pdf/2307.08364v2) used auto-sklearn with a 33% holdout. Its significant validation advantage over greedy selection did not persist on test. Neither study directly validates optimizing regression weights in our setup.
- **Internal ensembles.** [TabM v3, §5.2](https://arxiv.org/pdf/2410.24210v3) investigates pruning shared-parameter submodels after training. [TabICLv2 v2](https://arxiv.org/pdf/2602.11139v2) uses eight estimators with permutations and preprocessing changes on TabArena. One such candidate can already be an ensemble. Record forward passes and actual prediction time in addition to the number of outer members.

### A stronger accuracy reference on GPU

The [TabPFN-3.5 technical report v4, Table 2](https://arxiv.org/pdf/2609.17895v4#page=19) provides a later **author-reported** full TabArena comparison with 51 datasets and 816 evaluation splits. Selected entries follow. The full benchmark and the AutoGluon Lite snapshot in the main report have different fields and split counts. Compare Elo only within each table.

| Method | Elo ↑ | Improvability ↓ | Median prediction seconds per 1,000 rows |
|---|---:|---:|---:|
| TabPFN-3.5-Thinking | 1910 | 4.8% | 1.47 |
| TabPFN-3.5 | 1866 | 7.0% | 0.44 |
| TabFM+ | 1823 | 5.8% | 7.63 |
| AutoGluon 1.6 noncommercial, 4 h | 1786 | 8.2% | 0.82 |
| AutoGluon 1.6 extreme, 4 h | 1737 | 8.8% | 0.61 |

Section C.1.4 describes 24 CPU cores and an RTX Pro 6000 GPU, different execution paths for complete systems and individual models, and refitted-model prediction times. The report shows substantial uncertainty in Elo. Keep AutoGluon as a practical local CPU control. If GPU access and checkpoint licenses permit, add a separate foundation-model comparison. The hosted Thinking service falls outside the local experiment.

[BeyondArena v2, Figures 5–7 and Appendix D.4](https://arxiv.org/pdf/2606.30410v2) studies 142 datasets. In its adjusted analysis, more than 100,000 training rows and grouped splits remained associated with weaker relative foundation-model ranks. It evaluated a different generation of models. All our tasks have fewer than 54,000 total rows. The current panel cannot support claims for those larger tasks or grouped deployment.

## 4. A reporting difference that affects ranks

[AMLB v2, §5.1.3](https://arxiv.org/pdf/2207.12560v2#page=16) imputes missing results with a training-only constant predictor. Our [historical analysis](evidence.py) instead requires all ten folds for a given system and reports pair-specific coverage. The complete-case ranking can be biased when failures concentrate on harder datasets.

On our 29 tasks the sole missing score among the five systems is auto-sklearn on socmob, fold 9, at four hours. Predicting the training mean of 18.540346 on the 115 held-out rows gives RMSE 42.357015. Adding this to the nine published fold scores (sum 109.38623) yields a task RMSE of 15.174325 versus FLAML's 14.501009. This changes auto-sklearn's four-hour record from 14 wins and 14 losses to **14 wins and 15 losses**. The AutoGluon versus FLAML comparison stays at 23 wins and 6 losses. Preserve the observed table and report failure sensitivity separately.

## Reproduce the audit

Use the repository's [benchmark environment](../../README.md) and Poppler's `pdftotext`, then run from the project root.

```sh
python -m research.automl.overlap --output /tmp/overlap.csv
cmp research/automl/overlap.csv /tmp/overlap.csv
```

The script checks SHA-256 digests of the versioned TabRepo and TabArena papers and the twelve OpenML files, downloads missing inputs and writes only aggregate counts and public identifiers. It reads the local data cache under `.cache/openml` and stores the other inputs under `.cache/automl-research`. No paper or individual dataset row is included in this repository change.
