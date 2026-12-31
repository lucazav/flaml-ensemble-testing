# Independent classification validation

## Decision to test

The earlier [69-task ablation](../../results/study69/REPORT.md) suggested that accelerated Caruana voting often reduces multiclass log loss. Test that observation on previously unused datasets. Use the existing implementation from repository revision `7b79337`. There is no further optimization of the ensemble, portfolio, thresholds, or search space on the new tasks.

The primary comparisons are accelerated voting against each of two stacking controls on **multiclass** classification, once at a fixed trial count and once at matched total training time. Binary classification provides a separate secondary check. Regression has no logistic regression control and is outside this design.

## Eligibility and lock

Seek a panel with at least twice as many multiclass as binary tasks, targeting about two dozen multiclass tasks from varied public sources. Curate by provenance, usable class counts, task meaning, data quality and feasibility on four cores. The panel is a purposive sample. It is not a complete benchmark suite or a random sample of all possible applications.

- Review public source descriptions, the historical manifests and reserved identifiers. Exclude known aliases, alternate targets of previously used sources, examples from this repository, deterministic copies of labels, artificial discretizations of continuous outcomes and known identifiers. Use at most one task per underlying collection. State feature exclusions, target definitions and row filtering. Prefer natural one-observation-per-unit tables.
- Require at least 12 rows per class and full class coverage on every outer test fold. Use ten disjoint folds, either the official partitions when available and valid or a shuffled stratified partition with seed 701. Exclude an input if more than 10% of its test rows have an exact predictor match in the train partition over the ten folds. Do not remove individual duplicates to alter this rate.
- Cross-check earlier development and test inputs using identifiers, origins, byte digests, row hashes and order-independent marginal fingerprints. Review possible derivations manually. Duplicate detection cannot rule out every partial overlap or re-encoding.
- Commit source definitions, names, targets, exclusions, checksums, split identities, screening results and the code lock before fitting. Include the eligible reviewed panel in full. Resolve source conflicts and any panel balancing before locking. No trial fits on the panel before the lock. Test code on synthetic inputs only. Never remove a task for poor results.
- If a method fails, retain the failure information, investigate it and document any necessary technical repair. No model or protocol selection using outer performance. Report incomplete coverage and timing misses.

## Methods and pairing

Each dataset contributes the same six cases used in the earlier design. Combine outer fold 0 or 5 with seed 42, 137 or 2026. A case gives all methods the exact same train and test rows. Fit the label encoder using the training partition only. Keep the 20% internal holdout and use local sequential FLAML 3.1.0, round-robin CFO, the original three prepared starts and the 4–128 tree search range. Count the starts against the limit. Use a single numerical thread per process and four training workers. Randomize method order reproducibly within each 15-trial block.

| Arm | Fitting rule |
| --- | --- |
| fast | The existing accelerated Caruana vote, up to 15 selections and 50 candidates. Default global weights, no bootstrap, correction, conditional rule, cost policy or CFO guidance. Score full class probabilities. |
| stack | Native FLAML stacking with one worker and default handling of the original features. |
| scaled | Same stack with a final pipeline of StandardScaler and logistic regression allowing 2,000 iterations. This changes two settings at once. |

Verify equal prepared starts for all arms, identical complete search dispatch for both stacks at 15 trials and the actual final learners. Record convergence warnings, passthrough, timings and weight evidence. No pooling of rows across outer folds for training.

## Resources and deferred scoring

1. Fixed trials use exactly 15 completed trials per fit.
2. Matched time uses the sum of the six 15-trial native stack fitting times for each dataset. Reuse those measured fits and apply the existing [duration-only scheduler](../study69/schedule.py) to scaled stacking and fast voting. Additional complete fits may use 3–96 trials. The 0.8% target, proposal rule, cap of 18 additional probes per method and dataset, and tie rules are unchanged. Only the trial counts and measured stage durations enter the allocation. No delays, estimated charges or interpolated outcomes.
3. The timer wraps the complete fit, including preprocessing, model search, validation, selection and final training. Exclude input loading, test predictions, storage and scoring. Record the overhead of unused calibration fits separately. Check the ratio of larger to smaller total minus one for every actual pair. Require at most 5% per dataset and at most 2% pooled for matched claims. Show all pairs separately if any fail. Report individual-case dispersion because the budget equalizes six-run totals, not each request.
4. Save unscored predictions and their digests after fitting. Seal the identities, durations and chosen trial counts before evaluating any test predictions. The scoring stage must verify that the allocation can be reconstructed from timing information alone. Retain all selected per-case scores and the material needed to audit them.

## Analysis specified before fitting

Average each method's test score across the six paired cases of each dataset. One dataset gets one vote. Lower log loss is better on multiclass tasks. A reduction exceeding 1% of the comparator's mean loss counts as a practical win. Higher ROC AUC is better on binary tasks. Use an absolute margin of 0.001. Apply the opposite thresholds for losses, with other changes counted as ties. Report metric-specific means and median paired differences, wins, ties and losses, each seed's results across the two folds, and reversals across seeds. Never average raw AUC and log loss together.

For each of the **four** primary contrasts use a two-sided paired Wilcoxon signed-rank test on the dataset-level differences in mean log loss (comparator minus vote). Adjust across these four tests with Holm at 0.05. Also report percentile 95% confidence intervals from 10,000 paired dataset resamples with seed 2026 for the mean difference and net win fraction (wins minus losses divided by datasets). Keep folds and seeds of the same dataset together. Require a positive mean difference, a positive lower bound for the net win fraction, adjusted p below 0.05 and complete applicable coverage with any required time checks to claim superiority in a primary contrast. Do not infer equivalence from a nonsignificant difference.

Report comparisons between the two stacks, binary and combined win counts, per-seed consistency, source groups, effects of convergence warnings and sensitivity to individual datasets as descriptive evidence. These checks do not change the primary hypotheses. Interpret generalization within this new panel and its sampling limitations.
