# Matched total wall time on the OpenML subset

The earlier 15-trial experiment measured fixed search counts. This follow-up compares the three training procedures at a shared **total wall-time target per dataset**, including their unequal finalization costs. The unit of accounting is a complete dataset run with 30 fits per procedure. The target is soft because trials, full refits and stack construction finish atomically. No unfinished model is scored. No deliberate waiting, discarded slow fits or retries to improve scores are allowed.

## Paired design

- Retain the same 20 tasks, all ten official outer folds (repeat and sample 0), learner list, inner 20% holdout, class handling, preprocessing and primary metrics. Freeze this set to isolate the effect of compute and seed changes. Use FLAML's HPO seeds 42, 137 and 2026 on every fold. These are search seeds. They do not resample the external folds or override each learner's random state.
- Run 600 independent fits each for FLAML without an ensemble, native FLAML stacking with one worker, and Caruana voting. Also score the validation choice between voting and its underlying single winner from the same fitted object. This is a secondary prediction rule with no extra search budget. The primary comparison remains the raw vote against independent FLAML.
- Use one model thread per worker and four worker processes. Warm imports and libraries before measuring. Schedule the larger tasks first and run the three methods independently, rotating method order across tasks. Within each task use identical fold and seed order, cycling the starting seed across folds. Each method has its own time account. A fresh estimator sees only the outer training rows on every fit. Outer predictions, scoring, downloads, process initialization, raw data copies and file I/O are outside the training budget. Log inference time separately.
- Increase the allowed search range from 15 to 18–150 **completed trials** per fit. Keep the Azure selection defaults of 15 positions and up to 50 eligible candidates. The number of completed search trials can vary with hardware, search history and ensemble costs. Use standard FLAML trial evaluation without partially timed or interrupted tree fits. End search between completed trials using the same stopping rule on all three paths.

## Timing policy

A separate training-only pilot measured 30 trials with HPO seed 701 on fold 0 of each task for all three procedures. It made no outer predictions. The frozen [budget table](time_budgets.json) contains the observations in seconds, rounded to milliseconds. The nominal allowance per fit is 110% of the slowest pilot on that dataset, rounded up to 0.1 seconds with a floor of 0.8 seconds. Each method receives 30 times this amount. Pilot costs are separate from the comparison.

Charge wall time from entry into fit through preprocessing, search, validation, final selection, any full-data refits, and construction of the ready-to-predict model. FLAML's ordinary search time limit by itself omits part of this work. Estimate finalization cost using the pilot, then the method's own observed elapsed times. Amortize excess or unused wall time over the following fits, with faster correction as the block approaches completion. Never use a test score, a test label or a rival's performance to set a stopping condition. Finish the current trial and all required model training. Record the full time, including overshoots, for every fit.

Report the realized total per method, by-task spread (slowest divided by fastest minus one), trial counts and budget deviations. Target a three-way spread at most 5% per dataset and 2% overall. Show a sensitivity analysis restricted to tasks meeting the 5% criterion, even if all qualify. Include the distribution of individual differences. Equality of time applies to the dataset totals, with no promise of equal latency on a particular fold. Keep all tasks in the primary report and explicitly flag misses.

## Analysis

Compute scores separately for every official test fold and seed. Average the three scores within a fold and average the ten fold means within each task. Use natural units and a tolerance of 1e-10. Rank the three training procedures by the task means with averaged ties. Compare task wins, ties and losses for each seed and for the pooled means, including comparisons against stacking. Show per-task dispersion of the three seed means. Do not mix raw metrics across datasets. Fold and seed repetitions share data, so keep task-level interpretation descriptive. Check cache consistency, timing reconstruction, completed trial counts, member weights, proper stack fitting, validation-only decisions and completeness of the full crossed design.

### Timing guard added after the smoke test

Before the main run, a two-case timing smoke test exposed an indivisible late trial on quake. A voting fit took 2.75 seconds against a nominal 0.8 seconds. To bound individual tree ensembles, use the same `custom_hp` domain of 4–128 estimators (log-uniform integers, starting at four) for all three learner families in all procedures. Keep the pilot budgets fixed and exclude smoke runs from all reported comparisons. This controlled search range differs from the original FLAML defaults. The original 15-trial results serve as context only.

## Implementation details

The [runner](timed.py) creates one independent block for each dataset and method. The scheduler sorts datasets by decreasing nominal allowance and rotates the order of methods. The visits within each block start with fold 0 and seeds 42, 137 and 2026. Each subsequent fold rotates the first seed by one place. A single worker owns a block. Calls to `fit` within it run sequentially.

Let **B** be nominal seconds per fit, **D** be seconds spent on previous fits minus their combined nominal allowance, and **r** be the number of fits left, including the next one. Its target is `clip(B - D / min(3, r), 0.35 B, 1.75 B)`. A slow fit can reduce the time allocated to a later seed or fold. Each method pays its own costs. This makes the dataset the appropriate unit for assessing compute parity.

In FLAML 3.1.0, `AutoML._select_estimator` returns the next learner or signals that the sequential search should end. The runner temporarily intercepts this call inside each worker. Once 18 trials complete, it stops if elapsed time plus half the mean trial duration plus an estimate of finalization time reaches the target. Otherwise it delegates the next choice to FLAML. The outer limit is 150 trials. FLAML still handles fitting, hyperparameter proposals and the full retraining or stack. A second hook timestamps the end of `_search_sequential`. Both hooks are restored on exit, including on exceptions. The instrumentation is confined to the benchmark.

The estimated time after search comes from up to five preceding fits of the same block.

- For the single winner use median finalization time. Initially estimate it as one thirtieth of the single-model pilot time.
- For voting estimate median selection time per candidate times the candidate count, capped at 50. Add median remaining finalization time. Initialize these estimates from the pilot's selection time per trial and its extra refit time plus the estimate for a single winner.
- For the stack start with the difference between the stack and single-model pilots, floored at 0.01 seconds. Subsequent estimates use median finalization time adjusted for the sum of the three learner families' best-trial evaluation times. Divide this sum by the recent median of such sums, clip the ratio to [0.5, 2] and average that ratio with 1 to obtain the multiplier.

The clock starts immediately before `fit` and stops on its return. There is no sleep to fill slack. Timing-dependent stopping can change the number of trials across machines and reruns. The [report generator](timed_report.py) verifies the complete design and charged allowances against each block's history. A strict subset check also counts individual paired fits whose slowest training time is within 10% of the fastest. That subset is descriptive because restricting on runtime can change the dataset mix.
