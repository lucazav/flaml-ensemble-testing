# Fixed-trial FLAML ablation

This ablation reuses the 29 OpenML tasks from the matched-time study to explain its results. Each trial budget uses fresh searches. CFO handles all trials in prefix 0, follows three learned starts in prefix 3, and follows 15 learned starts in prefix 15 if trials remain. The two budgets are analyzed independently. [Protocol](../../benchmarks/ABLATION_PROTOCOL.md)

## Results at a glance

The first two columns of effects isolate three learned starts and the capped greedy selector. Each averages over both settings of the other factor. Counts are practical wins/ties/losses. For interaction they count positive, negligible and negative differences. The search time ratio compares total search seconds for prefix 3 with CFO, before replay and refits.

| Trials | Portfolio | Selector | Combined | Interaction | Search time ratio |
| --- | --- | --- | --- | --- | --- |
| 15 | 27/1/1 | 0/24/5 | 27/1/1 | 2/23/4 | 4.20× |
| 30 | 25/3/1 | 0/23/6 | 25/3/1 | 1/25/3 | 4.10× |

## Reading the comparisons

All six selectors replay the same validation predictions for each search. They share a pool with one candidate per learner and effective configuration. The earlier matched-time Azure-style vote could keep repeated configurations. Azure uses the local Azure-style first group and tie policy. Greedy uses a single starting model, and cap uses the same greedy rule with at most three distinct members. The 15 and 40 suffixes are the numbers of selection positions with replacement. Raw voting uses the selected prefix of that trajectory. The validation gate uses the native single winner when a vote fails to improve its inner score within the protocol's tolerance.

The audit verified 1,740 paired fold–seed–budget cases and 5,220 searches, including 0 failed searches. Each factorial contrast uses tasks with complete scores for all four arms at every fold and seed. Standalone pairwise contrasts require complete scores for both arms. [Audited input](runs.json.gz) · [Paired cases](paired.csv) · [Task-level effects](TASKS.md) · [Numeric summary](summary.json)

Task scores average seeds within each fold, then average the folds. A positive simple effect indicates higher AUC or lower loss. All eight primary contrasts share a scale within a task. They use absolute AUC differences or loss reductions divided by the CFO azure15 loss. The two main effects average their corresponding conditional effects. The interaction subtracts the portfolio effect under azure15 from the effect under cap15. A positive interaction means the portfolio helps more under cap15. The main effects sum to the overall change. Standalone pairwise diagnostics divide loss reductions by the named reference arm's loss.

Raw counts use a score tolerance of 1e-10. Practical counts use 0.001 absolute AUC and 1% relative loss. Larger margins use 0.005 and 5%. At zero reference loss, pairwise counts treat a positive loss beyond numerical tolerance as deterioration. Factorial effects retain absolute changes when their common loss baseline is zero. Those tasks contribute to raw counts. The relative summaries, practical counts and bootstrap intervals use tasks whose effects are defined on the threshold scale.

The net practical win proportion is wins minus losses divided by the number of classified tasks. Intervals show the 2.5th and 97.5th percentiles over 10,000 draws that resample whole tasks within panel and metric using seed 701. The later panel has nine tasks and can yield wide intervals.

## 15 completed trials

| Panel | Contrast | Tasks | Raw W/T/L | Practical W/T/L | Net and 95% interval | Larger W/T/L | Larger 95% interval |
| --- | --- | --- | --- | --- | --- | --- | --- |
| all | Prefix 3 cap15 vs CFO azure15 | 29/29 | 28/0/1 | 27/1/1 | +89.7% [+75.9%, +100.0%] | 23/5/1 | [+58.6%, +89.7%] |
| all | Prefix 3 vs CFO with azure15 | 29/29 | 28/0/1 | 27/1/1 | +89.7% [+75.9%, +100.0%] | 24/4/1 | [+62.1%, +93.1%] |
| all | Prefix 3 vs CFO with cap15 | 29/29 | 28/0/1 | 27/1/1 | +89.7% [+75.9%, +100.0%] | 23/5/1 | [+58.6%, +89.7%] |
| all | cap15 vs azure15 with CFO | 29/29 | 14/6/9 | 0/25/4 | -13.8% [-20.7%, -6.9%] | 0/28/1 | [-10.3%, 0.0%] |
| all | cap15 vs azure15 with prefix 3 | 29/29 | 12/2/15 | 1/25/3 | -6.9% [-20.7%, +6.9%] | 0/29/0 | [0.0%, 0.0%] |
| all | Portfolio main effect | 29/29 | 28/0/1 | 27/1/1 | +89.7% [+75.9%, +100.0%] | 23/5/1 | [+58.6%, +89.7%] |
| all | Selector main effect | 29/29 | 13/2/14 | 0/24/5 | -17.2% [-20.7%, -10.3%] | 0/29/0 | [0.0%, 0.0%] |
| all | Difference in differences | 29/29 | 13/2/14 | 2/23/4 | -6.9% [-20.7%, +10.3%] | 1/28/0 | [0.0%, +10.3%] |
| original | Prefix 3 cap15 vs CFO azure15 | 20/20 | 19/0/1 | 18/1/1 | +85.0% [+65.0%, +100.0%] | 14/5/1 | [+40.0%, +90.0%] |
| original | Prefix 3 vs CFO with azure15 | 20/20 | 19/0/1 | 18/1/1 | +85.0% [+65.0%, +100.0%] | 15/4/1 | [+45.0%, +90.0%] |
| original | Prefix 3 vs CFO with cap15 | 20/20 | 19/0/1 | 18/1/1 | +85.0% [+65.0%, +100.0%] | 14/5/1 | [+40.0%, +90.0%] |
| original | cap15 vs azure15 with CFO | 20/20 | 10/3/7 | 0/16/4 | -20.0% [-30.0%, -10.0%] | 0/19/1 | [-15.0%, 0.0%] |
| original | cap15 vs azure15 with prefix 3 | 20/20 | 8/0/12 | 1/17/2 | -5.0% [-20.0%, +10.0%] | 0/20/0 | [0.0%, 0.0%] |
| original | Portfolio main effect | 20/20 | 19/0/1 | 18/1/1 | +85.0% [+65.0%, +100.0%] | 14/5/1 | [+40.0%, +90.0%] |
| original | Selector main effect | 20/20 | 9/0/11 | 0/15/5 | -25.0% [-30.0%, -15.0%] | 0/20/0 | [0.0%, 0.0%] |
| original | Difference in differences | 20/20 | 10/0/10 | 2/15/3 | -5.0% [-25.0%, +15.0%] | 1/19/0 | [0.0%, +15.0%] |
| later | Prefix 3 cap15 vs CFO azure15 | 9/9 | 9/0/0 | 9/0/0 | +100.0% [+100.0%, +100.0%] | 9/0/0 | [+100.0%, +100.0%] |
| later | Prefix 3 vs CFO with azure15 | 9/9 | 9/0/0 | 9/0/0 | +100.0% [+100.0%, +100.0%] | 9/0/0 | [+100.0%, +100.0%] |
| later | Prefix 3 vs CFO with cap15 | 9/9 | 9/0/0 | 9/0/0 | +100.0% [+100.0%, +100.0%] | 9/0/0 | [+100.0%, +100.0%] |
| later | cap15 vs azure15 with CFO | 9/9 | 4/3/2 | 0/9/0 | 0.0% [0.0%, 0.0%] | 0/9/0 | [0.0%, 0.0%] |
| later | cap15 vs azure15 with prefix 3 | 9/9 | 4/2/3 | 0/8/1 | -11.1% [-33.3%, 0.0%] | 0/9/0 | [0.0%, 0.0%] |
| later | Portfolio main effect | 9/9 | 9/0/0 | 9/0/0 | +100.0% [+100.0%, +100.0%] | 9/0/0 | [+100.0%, +100.0%] |
| later | Selector main effect | 9/9 | 4/2/3 | 0/9/0 | 0.0% [0.0%, 0.0%] | 0/9/0 | [0.0%, 0.0%] |
| later | Difference in differences | 9/9 | 3/2/4 | 0/8/1 | -11.1% [-33.3%, 0.0%] | 0/9/0 | [0.0%, 0.0%] |

### Effects by metric across panels

| Metric | Contrast | Mean change | Median change | Practical W/T/L | Zero loss references |
| --- | --- | --- | --- | --- | --- |
| AUC | Prefix 3 cap15 vs CFO azure15 | +0.014142 | +0.0130959 | 8/0/1 | 0 |
| AUC | Prefix 3 vs CFO with azure15 | +0.0150722 | +0.0130074 | 8/0/1 | 0 |
| AUC | Prefix 3 vs CFO with cap15 | +0.0154658 | +0.0136754 | 8/0/1 | 0 |
| AUC | cap15 vs azure15 with CFO | -0.00132379 | -0.000579507 | 0/5/4 | 0 |
| AUC | cap15 vs azure15 with prefix 3 | -0.000930267 | -0.000639821 | 1/6/2 | 0 |
| AUC | Portfolio main effect | +0.015269 | +0.0133414 | 8/0/1 | 0 |
| AUC | Selector main effect | -0.00112703 | -0.00127964 | 0/4/5 | 0 |
| AUC | Difference in differences | +0.000393527 | -8.24917e-05 | 2/4/3 | 0 |
| Log loss | Prefix 3 cap15 vs CFO azure15 | +26.683% | +22.597% | 9/0/0 | 0 |
| Log loss | Prefix 3 vs CFO with azure15 | +26.943% | +22.811% | 9/0/0 | 0 |
| Log loss | Prefix 3 vs CFO with cap15 | +26.628% | +22.597% | 9/0/0 | 0 |
| Log loss | cap15 vs azure15 with CFO | +0.055% | +0.026% | 0/9/0 | 0 |
| Log loss | cap15 vs azure15 with prefix 3 | -0.260% | -0.024% | 0/8/1 | 0 |
| Log loss | Portfolio main effect | +26.786% | +22.704% | 9/0/0 | 0 |
| Log loss | Selector main effect | -0.102% | 0.000% | 0/9/0 | 0 |
| Log loss | Difference in differences | -0.315% | -0.160% | 0/8/1 | 0 |
| RMSE | Prefix 3 cap15 vs CFO azure15 | +9.133% | +6.637% | 10/1/0 | 0 |
| RMSE | Prefix 3 vs CFO with azure15 | +9.041% | +6.478% | 10/1/0 | 0 |
| RMSE | Prefix 3 vs CFO with cap15 | +9.086% | +6.563% | 10/1/0 | 0 |
| RMSE | cap15 vs azure15 with CFO | +0.047% | +0.038% | 0/11/0 | 0 |
| RMSE | cap15 vs azure15 with prefix 3 | +0.092% | +0.061% | 0/11/0 | 0 |
| RMSE | Portfolio main effect | +9.063% | +6.520% | 10/1/0 | 0 |
| RMSE | Selector main effect | +0.070% | +0.023% | 0/11/0 | 0 |
| RMSE | Difference in differences | +0.045% | +0.034% | 0/11/0 | 0 |

### Practical counts by seed

| Panel | Seed | Overall | Portfolio at Azure | Portfolio at cap | Selector at CFO | Selector at prefix 3 | Portfolio main | Selector main | Interaction |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| all | 42 | 27/1/1 | 27/1/1 | 27/1/1 | 2/22/5 | 1/23/5 | 27/1/1 | 0/23/6 | 4/22/3 |
| all | 137 | 27/1/1 | 27/1/1 | 27/1/1 | 1/25/3 | 2/24/3 | 27/1/1 | 1/26/2 | 2/25/2 |
| all | 2026 | 27/1/1 | 27/1/1 | 27/1/1 | 1/24/4 | 1/24/4 | 27/1/1 | 0/24/5 | 2/25/2 |
| original | 42 | 18/1/1 | 18/1/1 | 18/1/1 | 2/14/4 | 1/15/4 | 18/1/1 | 0/15/5 | 3/15/2 |
| original | 137 | 18/1/1 | 18/1/1 | 18/1/1 | 1/16/3 | 2/15/3 | 18/1/1 | 1/17/2 | 2/16/2 |
| original | 2026 | 18/1/1 | 18/1/1 | 18/1/1 | 1/15/4 | 1/15/4 | 18/1/1 | 0/15/5 | 2/17/1 |
| later | 42 | 9/0/0 | 9/0/0 | 9/0/0 | 0/8/1 | 0/8/1 | 9/0/0 | 0/8/1 | 1/7/1 |
| later | 137 | 9/0/0 | 9/0/0 | 9/0/0 | 0/9/0 | 0/9/0 | 9/0/0 | 0/9/0 | 0/9/0 |
| later | 2026 | 9/0/0 | 9/0/0 | 9/0/0 | 0/9/0 | 0/9/0 | 9/0/0 | 0/9/0 | 0/8/1 |

### Repeated inputs across search seeds

Each fold counts once when all seeds succeeded. Identical pools have exactly the same ordered candidate identifiers, validation losses and prediction bytes. At 15 trials the longest prefix leaves no adaptive proposals. The last two columns count individual trials across all successful searches. Repeated effective configurations are removed before selection.

| Prefix | Complete folds | Identical holdouts | Identical pools | Duplicate trials | Invalid trials |
| --- | --- | --- | --- | --- | --- |
| 0 | 290 | 290 | 0 | 0 | 0 |
| 3 | 290 | 290 | 0 | 0 | 0 |
| 15 | 290 | 290 | 290 | 0 | 0 |

### Secondary pairwise contrasts

| Contrast | Tasks overall | Raw W/T/L overall | Larger W/T/L overall | Practical W/T/L all | Practical W/T/L original | Practical W/T/L later |
| --- | --- | --- | --- | --- | --- | --- |
| Prefix 3 cap15 vs CFO azure15 | 29/29 | 28/0/1 | 23/5/1 | 27/1/1 | 18/1/1 | 9/0/0 |
| Prefix 3 vs CFO with azure15 | 29/29 | 28/0/1 | 24/4/1 | 27/1/1 | 18/1/1 | 9/0/0 |
| Prefix 3 vs CFO with cap15 | 29/29 | 28/0/1 | 23/5/1 | 27/1/1 | 18/1/1 | 9/0/0 |
| cap15 vs azure15 with CFO | 29/29 | 14/6/9 | 0/28/1 | 0/25/4 | 0/16/4 | 0/9/0 |
| cap15 vs azure15 with prefix 3 | 29/29 | 12/2/15 | 0/29/0 | 1/25/3 | 1/17/2 | 0/8/1 |
| Portfolio only vs CFO with cap15 | 29/29 | 29/0/0 | 24/5/0 | 27/2/0 | 18/2/0 | 9/0/0 |
| Portfolio only vs prefix 3 with cap15 | 29/29 | 23/0/6 | 7/21/1 | 16/9/4 | 11/6/3 | 5/3/1 |
| Prefix 3 vs CFO with native single | 29/29 | 27/0/2 | 22/7/0 | 27/2/0 | 18/2/0 | 9/0/0 |
| Portfolio only vs CFO with native single | 29/29 | 29/0/0 | 25/4/0 | 28/1/0 | 19/1/0 | 9/0/0 |
| Portfolio only vs prefix 3 with native single | 29/29 | 25/0/4 | 12/16/1 | 22/4/3 | 14/4/2 | 8/0/1 |
| Prefix 3 gated cap15 vs CFO gated azure15 | 29/29 | 28/0/1 | 23/5/1 | 27/1/1 | 18/1/1 | 9/0/0 |
| greedy15 vs azure15 with CFO | 29/29 | 14/7/8 | 0/29/0 | 0/26/3 | 0/17/3 | 0/9/0 |
| cap15 vs greedy15 with CFO | 29/29 | 7/12/10 | 0/29/0 | 0/26/3 | 0/17/3 | 0/9/0 |
| greedy40 vs azure40 with CFO | 29/29 | 13/8/8 | 0/29/0 | 0/27/2 | 0/18/2 | 0/9/0 |
| cap40 vs greedy40 with CFO | 29/29 | 9/10/10 | 0/29/0 | 0/26/3 | 0/17/3 | 0/9/0 |
| azure40 vs azure15 with CFO | 29/29 | 20/0/9 | 0/29/0 | 0/29/0 | 0/20/0 | 0/9/0 |
| greedy40 vs greedy15 with CFO | 29/29 | 14/0/15 | 0/29/0 | 2/27/0 | 2/18/0 | 0/9/0 |
| cap40 vs cap15 with CFO | 29/29 | 15/0/14 | 0/29/0 | 0/29/0 | 0/20/0 | 0/9/0 |
| azure15 vs single with CFO | 29/29 | 24/0/5 | 6/23/0 | 11/18/0 | 8/12/0 | 3/6/0 |
| cap15 vs single with CFO | 29/29 | 27/0/2 | 5/24/0 | 12/17/0 | 8/12/0 | 4/5/0 |
| azure15_gated vs azure15 with CFO | 29/29 | 8/13/8 | 0/29/0 | 0/29/0 | 0/20/0 | 0/9/0 |
| greedy15_gated vs greedy15 with CFO | 29/29 | 0/29/0 | 0/29/0 | 0/29/0 | 0/20/0 | 0/9/0 |
| cap15_gated vs cap15 with CFO | 29/29 | 0/29/0 | 0/29/0 | 0/29/0 | 0/20/0 | 0/9/0 |
| azure40_gated vs azure40 with CFO | 29/29 | 6/17/6 | 0/29/0 | 0/29/0 | 0/20/0 | 0/9/0 |
| greedy40_gated vs greedy40 with CFO | 29/29 | 0/29/0 | 0/29/0 | 0/29/0 | 0/20/0 | 0/9/0 |
| cap40_gated vs cap40 with CFO | 29/29 | 0/29/0 | 0/29/0 | 0/29/0 | 0/20/0 | 0/9/0 |
| greedy15 vs azure15 with prefix 3 | 29/29 | 15/2/12 | 0/29/0 | 0/26/3 | 0/18/2 | 0/8/1 |
| cap15 vs greedy15 with prefix 3 | 29/29 | 10/5/14 | 0/29/0 | 0/27/2 | 0/18/2 | 0/9/0 |
| greedy40 vs azure40 with prefix 3 | 29/29 | 17/2/10 | 0/29/0 | 0/27/2 | 0/19/1 | 0/8/1 |
| cap40 vs greedy40 with prefix 3 | 29/29 | 8/5/16 | 0/29/0 | 0/26/3 | 0/17/3 | 0/9/0 |
| azure40 vs azure15 with prefix 3 | 29/29 | 18/0/11 | 0/29/0 | 0/29/0 | 0/20/0 | 0/9/0 |
| greedy40 vs greedy15 with prefix 3 | 29/29 | 16/1/12 | 0/29/0 | 0/29/0 | 0/20/0 | 0/9/0 |
| cap40 vs cap15 with prefix 3 | 29/29 | 9/1/19 | 0/29/0 | 0/29/0 | 0/20/0 | 0/9/0 |
| azure15 vs single with prefix 3 | 29/29 | 28/0/1 | 9/20/0 | 21/8/0 | 14/6/0 | 7/2/0 |
| cap15 vs single with prefix 3 | 29/29 | 28/0/1 | 8/21/0 | 20/9/0 | 13/7/0 | 7/2/0 |
| azure15_gated vs azure15 with prefix 3 | 29/29 | 9/12/8 | 0/29/0 | 0/28/1 | 0/19/1 | 0/9/0 |
| greedy15_gated vs greedy15 with prefix 3 | 29/29 | 0/29/0 | 0/29/0 | 0/29/0 | 0/20/0 | 0/9/0 |
| cap15_gated vs cap15 with prefix 3 | 29/29 | 0/29/0 | 0/29/0 | 0/29/0 | 0/20/0 | 0/9/0 |
| azure40_gated vs azure40 with prefix 3 | 29/29 | 5/14/10 | 0/29/0 | 0/29/0 | 0/20/0 | 0/9/0 |
| greedy40_gated vs greedy40 with prefix 3 | 29/29 | 0/29/0 | 0/29/0 | 0/29/0 | 0/20/0 | 0/9/0 |
| cap40_gated vs cap40 with prefix 3 | 29/29 | 0/29/0 | 0/29/0 | 0/29/0 | 0/20/0 | 0/9/0 |
| greedy15 vs azure15 with prefix 15 | 29/29 | 8/12/9 | 0/29/0 | 2/24/3 | 1/16/3 | 1/8/0 |
| cap15 vs greedy15 with prefix 15 | 29/29 | 5/15/9 | 0/29/0 | 0/25/4 | 0/16/4 | 0/9/0 |
| greedy40 vs azure40 with prefix 15 | 29/29 | 8/12/9 | 0/29/0 | 1/26/2 | 1/17/2 | 0/9/0 |
| cap40 vs greedy40 with prefix 15 | 29/29 | 7/12/10 | 0/29/0 | 0/26/3 | 0/17/3 | 0/9/0 |
| azure40 vs azure15 with prefix 15 | 29/29 | 12/7/10 | 0/29/0 | 1/28/0 | 0/20/0 | 1/8/0 |
| greedy40 vs greedy15 with prefix 15 | 29/29 | 13/7/9 | 0/29/0 | 1/28/0 | 1/19/0 | 0/9/0 |
| cap40 vs cap15 with prefix 15 | 29/29 | 11/7/11 | 0/29/0 | 0/29/0 | 0/20/0 | 0/9/0 |
| azure15 vs single with prefix 15 | 29/29 | 15/7/7 | 4/25/0 | 9/19/1 | 8/12/0 | 1/7/1 |
| cap15 vs single with prefix 15 | 29/29 | 13/8/8 | 3/26/0 | 7/22/0 | 6/14/0 | 1/8/0 |
| azure15_gated vs azure15 with prefix 15 | 29/29 | 5/19/5 | 0/29/0 | 1/27/1 | 0/19/1 | 1/8/0 |
| greedy15_gated vs greedy15 with prefix 15 | 29/29 | 0/29/0 | 0/29/0 | 0/29/0 | 0/20/0 | 0/9/0 |
| cap15_gated vs cap15 with prefix 15 | 29/29 | 0/29/0 | 0/29/0 | 0/29/0 | 0/20/0 | 0/9/0 |
| azure40_gated vs azure40 with prefix 15 | 29/29 | 4/23/2 | 0/29/0 | 0/28/1 | 0/19/1 | 0/9/0 |
| greedy40_gated vs greedy40 with prefix 15 | 29/29 | 0/29/0 | 0/29/0 | 0/29/0 | 0/20/0 | 0/9/0 |
| cap40_gated vs cap40 with prefix 15 | 29/29 | 0/29/0 | 0/29/0 | 0/29/0 | 0/20/0 | 0/9/0 |

### Fit-time and selection diagnostics

| Panel | Prefix | Searches | Search only | Native single | Azure15 | Cap15 | Replay wall time | Greedy15 uses >3 members | Cap15 gate keeps single |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| all | 0 | 870/870 | 0.188 / 0.810 | 0.201 / 0.878 | 0.367 / 1.134 | 0.223 / 0.988 | 0.918 / 1.987 | 193 | 276 |
| all | 3 | 870/870 | 0.507 / 4.102 | 0.546 / 4.719 | 0.877 / 5.695 | 0.625 / 5.038 | 1.551 / 6.596 | 294 | 108 |
| all | 15 | 870/870 | 0.679 / 6.355 | 0.744 / 6.883 | 1.223 / 8.342 | 0.866 / 7.182 | 1.799 / 8.762 | 186 | 327 |
| original | 0 | 600/600 | 0.170 / 0.488 | 0.178 / 0.541 | 0.325 / 0.714 | 0.198 / 0.564 | 0.733 / 1.452 | 158 | 192 |
| original | 3 | 600/600 | 0.420 / 1.697 | 0.449 / 1.979 | 0.704 / 2.475 | 0.504 / 2.126 | 1.303 / 3.476 | 204 | 51 |
| original | 15 | 600/600 | 0.588 / 2.047 | 0.631 / 2.333 | 0.991 / 3.484 | 0.677 / 3.329 | 1.460 / 3.829 | 162 | 183 |
| later | 0 | 270/270 | 0.525 / 1.006 | 0.591 / 1.088 | 0.727 / 1.598 | 0.624 / 1.176 | 1.549 / 4.363 | 35 | 84 |
| later | 3 | 270/270 | 1.642 / 6.711 | 1.920 / 6.939 | 2.323 / 8.749 | 2.037 / 7.542 | 3.140 / 10.897 | 90 | 57 |
| later | 15 | 270/270 | 2.554 / 8.762 | 2.667 / 10.169 | 2.809 / 10.673 | 2.672 / 10.403 | 3.992 / 12.414 | 24 | 144 |

## 30 completed trials

| Panel | Contrast | Tasks | Raw W/T/L | Practical W/T/L | Net and 95% interval | Larger W/T/L | Larger 95% interval |
| --- | --- | --- | --- | --- | --- | --- | --- |
| all | Prefix 3 cap15 vs CFO azure15 | 29/29 | 28/0/1 | 25/3/1 | +82.8% [+65.5%, +96.6%] | 18/10/1 | [+41.4%, +75.9%] |
| all | Prefix 3 vs CFO with azure15 | 29/29 | 28/0/1 | 25/3/1 | +82.8% [+65.5%, +96.6%] | 21/7/1 | [+51.7%, +86.2%] |
| all | Prefix 3 vs CFO with cap15 | 29/29 | 28/0/1 | 25/3/1 | +82.8% [+65.5%, +96.6%] | 20/8/1 | [+48.3%, +82.8%] |
| all | cap15 vs azure15 with CFO | 29/29 | 14/0/15 | 0/25/4 | -13.8% [-20.7%, -6.9%] | 0/28/1 | [-10.3%, 0.0%] |
| all | cap15 vs azure15 with prefix 3 | 29/29 | 5/0/24 | 0/23/6 | -20.7% [-27.6%, -13.8%] | 0/28/1 | [-10.3%, 0.0%] |
| all | Portfolio main effect | 29/29 | 28/0/1 | 25/3/1 | +82.8% [+65.5%, +96.6%] | 21/7/1 | [+51.7%, +86.2%] |
| all | Selector main effect | 29/29 | 8/0/21 | 0/23/6 | -20.7% [-27.6%, -13.8%] | 0/28/1 | [-10.3%, 0.0%] |
| all | Difference in differences | 29/29 | 7/0/22 | 1/25/3 | -6.9% [-20.7%, +6.9%] | 0/29/0 | [0.0%, 0.0%] |
| original | Prefix 3 cap15 vs CFO azure15 | 20/20 | 19/0/1 | 16/3/1 | +75.0% [+50.0%, +95.0%] | 11/8/1 | [+25.0%, +75.0%] |
| original | Prefix 3 vs CFO with azure15 | 20/20 | 19/0/1 | 16/3/1 | +75.0% [+50.0%, +95.0%] | 12/7/1 | [+30.0%, +80.0%] |
| original | Prefix 3 vs CFO with cap15 | 20/20 | 19/0/1 | 16/3/1 | +75.0% [+50.0%, +95.0%] | 12/7/1 | [+30.0%, +80.0%] |
| original | cap15 vs azure15 with CFO | 20/20 | 10/0/10 | 0/16/4 | -20.0% [-30.0%, -10.0%] | 0/19/1 | [-15.0%, 0.0%] |
| original | cap15 vs azure15 with prefix 3 | 20/20 | 2/0/18 | 0/15/5 | -25.0% [-30.0%, -15.0%] | 0/19/1 | [-15.0%, 0.0%] |
| original | Portfolio main effect | 20/20 | 19/0/1 | 16/3/1 | +75.0% [+50.0%, +95.0%] | 12/7/1 | [+30.0%, +80.0%] |
| original | Selector main effect | 20/20 | 3/0/17 | 0/15/5 | -25.0% [-30.0%, -15.0%] | 0/19/1 | [-15.0%, 0.0%] |
| original | Difference in differences | 20/20 | 4/0/16 | 1/17/2 | -5.0% [-20.0%, +10.0%] | 0/20/0 | [0.0%, 0.0%] |
| later | Prefix 3 cap15 vs CFO azure15 | 9/9 | 9/0/0 | 9/0/0 | +100.0% [+100.0%, +100.0%] | 7/2/0 | [+55.6%, +100.0%] |
| later | Prefix 3 vs CFO with azure15 | 9/9 | 9/0/0 | 9/0/0 | +100.0% [+100.0%, +100.0%] | 9/0/0 | [+100.0%, +100.0%] |
| later | Prefix 3 vs CFO with cap15 | 9/9 | 9/0/0 | 9/0/0 | +100.0% [+100.0%, +100.0%] | 8/1/0 | [+66.7%, +100.0%] |
| later | cap15 vs azure15 with CFO | 9/9 | 4/0/5 | 0/9/0 | 0.0% [0.0%, 0.0%] | 0/9/0 | [0.0%, 0.0%] |
| later | cap15 vs azure15 with prefix 3 | 9/9 | 3/0/6 | 0/8/1 | -11.1% [-33.3%, 0.0%] | 0/9/0 | [0.0%, 0.0%] |
| later | Portfolio main effect | 9/9 | 9/0/0 | 9/0/0 | +100.0% [+100.0%, +100.0%] | 9/0/0 | [+100.0%, +100.0%] |
| later | Selector main effect | 9/9 | 5/0/4 | 0/8/1 | -11.1% [-33.3%, 0.0%] | 0/9/0 | [0.0%, 0.0%] |
| later | Difference in differences | 9/9 | 3/0/6 | 0/8/1 | -11.1% [-33.3%, 0.0%] | 0/9/0 | [0.0%, 0.0%] |

### Effects by metric across panels

| Metric | Contrast | Mean change | Median change | Practical W/T/L | Zero loss references |
| --- | --- | --- | --- | --- | --- |
| AUC | Prefix 3 cap15 vs CFO azure15 | +0.00908772 | +0.00756286 | 8/0/1 | 0 |
| AUC | Prefix 3 vs CFO with azure15 | +0.0113091 | +0.00789432 | 8/0/1 | 0 |
| AUC | Prefix 3 vs CFO with cap15 | +0.0104241 | +0.00826687 | 8/0/1 | 0 |
| AUC | cap15 vs azure15 with CFO | -0.00133633 | -0.000704003 | 0/5/4 | 0 |
| AUC | cap15 vs azure15 with prefix 3 | -0.00222139 | -0.00164928 | 0/4/5 | 0 |
| AUC | Portfolio main effect | +0.0108666 | +0.00808059 | 8/0/1 | 0 |
| AUC | Selector main effect | -0.00177886 | -0.00157235 | 0/4/5 | 0 |
| AUC | Difference in differences | -0.000885054 | -0.000327732 | 1/6/2 | 0 |
| Log loss | Prefix 3 cap15 vs CFO azure15 | +18.951% | +14.201% | 8/1/0 | 0 |
| Log loss | Prefix 3 vs CFO with azure15 | +19.337% | +14.507% | 8/1/0 | 0 |
| Log loss | Prefix 3 vs CFO with cap15 | +18.918% | +14.236% | 8/1/0 | 0 |
| Log loss | cap15 vs azure15 with CFO | +0.033% | +0.014% | 0/9/0 | 0 |
| Log loss | cap15 vs azure15 with prefix 3 | -0.386% | -0.170% | 0/8/1 | 0 |
| Log loss | Portfolio main effect | +19.127% | +14.371% | 8/1/0 | 0 |
| Log loss | Selector main effect | -0.177% | -0.017% | 0/8/1 | 0 |
| Log loss | Difference in differences | -0.419% | -0.227% | 0/8/1 | 0 |
| RMSE | Prefix 3 cap15 vs CFO azure15 | +5.945% | +4.776% | 9/2/0 | 0 |
| RMSE | Prefix 3 vs CFO with azure15 | +6.169% | +5.212% | 9/2/0 | 0 |
| RMSE | Prefix 3 vs CFO with cap15 | +6.026% | +5.482% | 9/2/0 | 0 |
| RMSE | cap15 vs azure15 with CFO | -0.081% | -0.049% | 0/11/0 | 0 |
| RMSE | cap15 vs azure15 with prefix 3 | -0.224% | -0.236% | 0/11/0 | 0 |
| RMSE | Portfolio main effect | +6.097% | +5.347% | 9/2/0 | 0 |
| RMSE | Selector main effect | -0.152% | -0.117% | 0/11/0 | 0 |
| RMSE | Difference in differences | -0.143% | -0.062% | 0/11/0 | 0 |

### Practical counts by seed

| Panel | Seed | Overall | Portfolio at Azure | Portfolio at cap | Selector at CFO | Selector at prefix 3 | Portfolio main | Selector main | Interaction |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| all | 42 | 25/3/1 | 25/3/1 | 26/2/1 | 1/24/4 | 0/22/7 | 26/2/1 | 0/24/5 | 3/19/7 |
| all | 137 | 26/2/1 | 26/2/1 | 26/2/1 | 0/25/4 | 0/24/5 | 26/2/1 | 0/24/5 | 2/24/3 |
| all | 2026 | 22/7/0 | 26/2/1 | 24/4/1 | 1/24/4 | 1/23/5 | 26/2/1 | 1/23/5 | 1/24/4 |
| original | 42 | 16/3/1 | 16/3/1 | 17/2/1 | 1/16/3 | 0/14/6 | 17/2/1 | 0/16/4 | 2/13/5 |
| original | 137 | 17/2/1 | 17/2/1 | 17/2/1 | 0/16/4 | 0/15/5 | 17/2/1 | 0/15/5 | 2/15/3 |
| original | 2026 | 14/6/0 | 17/2/1 | 15/4/1 | 1/15/4 | 1/15/4 | 17/2/1 | 1/15/4 | 1/17/2 |
| later | 42 | 9/0/0 | 9/0/0 | 9/0/0 | 0/8/1 | 0/8/1 | 9/0/0 | 0/8/1 | 1/6/2 |
| later | 137 | 9/0/0 | 9/0/0 | 9/0/0 | 0/9/0 | 0/9/0 | 9/0/0 | 0/9/0 | 0/9/0 |
| later | 2026 | 8/1/0 | 9/0/0 | 9/0/0 | 0/9/0 | 0/8/1 | 9/0/0 | 0/8/1 | 0/7/2 |

### Repeated inputs across search seeds

Each fold counts once when all seeds succeeded. Identical pools have exactly the same ordered candidate identifiers, validation losses and prediction bytes. At 15 trials the longest prefix leaves no adaptive proposals. The last two columns count individual trials across all successful searches. Repeated effective configurations are removed before selection.

| Prefix | Complete folds | Identical holdouts | Identical pools | Duplicate trials | Invalid trials |
| --- | --- | --- | --- | --- | --- |
| 0 | 290 | 290 | 0 | 0 | 0 |
| 3 | 290 | 290 | 0 | 0 | 0 |
| 15 | 290 | 290 | 0 | 0 | 0 |

### Secondary pairwise contrasts

| Contrast | Tasks overall | Raw W/T/L overall | Larger W/T/L overall | Practical W/T/L all | Practical W/T/L original | Practical W/T/L later |
| --- | --- | --- | --- | --- | --- | --- |
| Prefix 3 cap15 vs CFO azure15 | 29/29 | 28/0/1 | 18/10/1 | 25/3/1 | 16/3/1 | 9/0/0 |
| Prefix 3 vs CFO with azure15 | 29/29 | 28/0/1 | 21/7/1 | 25/3/1 | 16/3/1 | 9/0/0 |
| Prefix 3 vs CFO with cap15 | 29/29 | 28/0/1 | 20/8/1 | 25/3/1 | 16/3/1 | 9/0/0 |
| cap15 vs azure15 with CFO | 29/29 | 14/0/15 | 0/28/1 | 0/25/4 | 0/16/4 | 0/9/0 |
| cap15 vs azure15 with prefix 3 | 29/29 | 5/0/24 | 0/28/1 | 0/23/6 | 0/15/5 | 0/8/1 |
| Prefix 15 vs CFO with cap15 | 29/29 | 28/0/1 | 22/7/0 | 26/2/1 | 17/2/1 | 9/0/0 |
| Prefix 15 vs prefix 3 with cap15 | 29/29 | 28/0/1 | 12/17/0 | 21/7/1 | 13/6/1 | 8/1/0 |
| Prefix 3 vs CFO with native single | 29/29 | 26/0/3 | 19/9/1 | 24/3/2 | 16/3/1 | 8/0/1 |
| Prefix 15 vs CFO with native single | 29/29 | 29/0/0 | 23/6/0 | 27/2/0 | 18/2/0 | 9/0/0 |
| Prefix 15 vs prefix 3 with native single | 29/29 | 27/0/2 | 16/13/0 | 23/4/2 | 14/4/2 | 9/0/0 |
| Prefix 3 gated cap15 vs CFO gated azure15 | 29/29 | 28/0/1 | 18/10/1 | 25/3/1 | 16/3/1 | 9/0/0 |
| greedy15 vs azure15 with CFO | 29/29 | 17/0/12 | 0/29/0 | 0/27/2 | 0/18/2 | 0/9/0 |
| cap15 vs greedy15 with CFO | 29/29 | 9/2/18 | 0/29/0 | 0/27/2 | 0/18/2 | 0/9/0 |
| greedy40 vs azure40 with CFO | 29/29 | 15/0/14 | 0/29/0 | 0/28/1 | 0/19/1 | 0/9/0 |
| cap40 vs greedy40 with CFO | 29/29 | 8/0/21 | 0/28/1 | 0/27/2 | 0/18/2 | 0/9/0 |
| azure40 vs azure15 with CFO | 29/29 | 19/0/10 | 0/29/0 | 0/29/0 | 0/20/0 | 0/9/0 |
| greedy40 vs greedy15 with CFO | 29/29 | 15/0/14 | 0/29/0 | 2/27/0 | 2/18/0 | 0/9/0 |
| cap40 vs cap15 with CFO | 29/29 | 18/0/11 | 0/29/0 | 0/29/0 | 0/20/0 | 0/9/0 |
| azure15 vs single with CFO | 29/29 | 29/0/0 | 7/22/0 | 23/6/0 | 16/4/0 | 7/2/0 |
| cap15 vs single with CFO | 29/29 | 29/0/0 | 6/23/0 | 24/5/0 | 16/4/0 | 8/1/0 |
| azure15_gated vs azure15 with CFO | 29/29 | 9/13/7 | 0/29/0 | 0/28/1 | 0/19/1 | 0/9/0 |
| greedy15_gated vs greedy15 with CFO | 29/29 | 0/29/0 | 0/29/0 | 0/29/0 | 0/20/0 | 0/9/0 |
| cap15_gated vs cap15 with CFO | 29/29 | 0/29/0 | 0/29/0 | 0/29/0 | 0/20/0 | 0/9/0 |
| azure40_gated vs azure40 with CFO | 29/29 | 6/18/5 | 0/29/0 | 0/28/1 | 0/19/1 | 0/9/0 |
| greedy40_gated vs greedy40 with CFO | 29/29 | 0/29/0 | 0/29/0 | 0/29/0 | 0/20/0 | 0/9/0 |
| cap40_gated vs cap40 with CFO | 29/29 | 0/29/0 | 0/29/0 | 0/29/0 | 0/20/0 | 0/9/0 |
| greedy15 vs azure15 with prefix 3 | 29/29 | 16/0/13 | 0/29/0 | 0/25/4 | 0/16/4 | 0/9/0 |
| cap15 vs greedy15 with prefix 3 | 29/29 | 4/0/25 | 0/28/1 | 0/24/5 | 0/16/4 | 0/8/1 |
| greedy40 vs azure40 with prefix 3 | 29/29 | 13/0/16 | 0/29/0 | 0/26/3 | 0/17/3 | 0/9/0 |
| cap40 vs greedy40 with prefix 3 | 29/29 | 4/0/25 | 0/28/1 | 1/23/5 | 1/15/4 | 0/8/1 |
| azure40 vs azure15 with prefix 3 | 29/29 | 19/0/10 | 1/28/0 | 2/27/0 | 1/19/0 | 1/8/0 |
| greedy40 vs greedy15 with prefix 3 | 29/29 | 15/1/13 | 1/28/0 | 2/27/0 | 1/19/0 | 1/8/0 |
| cap40 vs cap15 with prefix 3 | 29/29 | 17/1/11 | 1/28/0 | 2/27/0 | 1/19/0 | 1/8/0 |
| azure15 vs single with prefix 3 | 29/29 | 29/0/0 | 10/19/0 | 26/3/0 | 17/3/0 | 9/0/0 |
| cap15 vs single with prefix 3 | 29/29 | 29/0/0 | 10/19/0 | 25/4/0 | 16/4/0 | 9/0/0 |
| azure15_gated vs azure15 with prefix 3 | 29/29 | 4/17/8 | 0/29/0 | 0/28/1 | 0/19/1 | 0/9/0 |
| greedy15_gated vs greedy15 with prefix 3 | 29/29 | 0/29/0 | 0/29/0 | 0/29/0 | 0/20/0 | 0/9/0 |
| cap15_gated vs cap15 with prefix 3 | 29/29 | 0/29/0 | 0/29/0 | 0/29/0 | 0/20/0 | 0/9/0 |
| azure40_gated vs azure40 with prefix 3 | 29/29 | 2/20/7 | 0/28/1 | 0/27/2 | 0/18/2 | 0/9/0 |
| greedy40_gated vs greedy40 with prefix 3 | 29/29 | 0/29/0 | 0/29/0 | 0/29/0 | 0/20/0 | 0/9/0 |
| cap40_gated vs cap40 with prefix 3 | 29/29 | 0/29/0 | 0/29/0 | 0/29/0 | 0/20/0 | 0/9/0 |
| greedy15 vs azure15 with prefix 15 | 29/29 | 15/2/12 | 0/29/0 | 0/27/2 | 0/18/2 | 0/9/0 |
| cap15 vs greedy15 with prefix 15 | 29/29 | 11/4/14 | 0/29/0 | 0/28/1 | 0/19/1 | 0/9/0 |
| greedy40 vs azure40 with prefix 15 | 29/29 | 10/2/17 | 0/29/0 | 0/28/1 | 0/19/1 | 0/9/0 |
| cap40 vs greedy40 with prefix 15 | 29/29 | 10/4/15 | 0/29/0 | 1/26/2 | 1/17/2 | 0/9/0 |
| azure40 vs azure15 with prefix 15 | 29/29 | 21/0/8 | 0/29/0 | 0/29/0 | 0/20/0 | 0/9/0 |
| greedy40 vs greedy15 with prefix 15 | 29/29 | 13/2/14 | 0/29/0 | 1/28/0 | 1/19/0 | 0/9/0 |
| cap40 vs cap15 with prefix 15 | 29/29 | 12/2/15 | 0/29/0 | 0/29/0 | 0/20/0 | 0/9/0 |
| azure15 vs single with prefix 15 | 29/29 | 28/0/1 | 6/23/0 | 18/11/0 | 13/7/0 | 5/4/0 |
| cap15 vs single with prefix 15 | 29/29 | 27/1/1 | 6/23/0 | 20/9/0 | 14/6/0 | 6/3/0 |
| azure15_gated vs azure15 with prefix 15 | 29/29 | 4/16/9 | 0/29/0 | 0/28/1 | 0/19/1 | 0/9/0 |
| greedy15_gated vs greedy15 with prefix 15 | 29/29 | 0/29/0 | 0/29/0 | 0/29/0 | 0/20/0 | 0/9/0 |
| cap15_gated vs cap15 with prefix 15 | 29/29 | 0/29/0 | 0/29/0 | 0/29/0 | 0/20/0 | 0/9/0 |
| azure40_gated vs azure40 with prefix 15 | 29/29 | 4/20/5 | 0/29/0 | 0/28/1 | 0/19/1 | 0/9/0 |
| greedy40_gated vs greedy40 with prefix 15 | 29/29 | 0/29/0 | 0/29/0 | 0/29/0 | 0/20/0 | 0/9/0 |
| cap40_gated vs cap40 with prefix 15 | 29/29 | 0/29/0 | 0/29/0 | 0/29/0 | 0/20/0 | 0/9/0 |

### Fit-time and selection diagnostics

| Panel | Prefix | Searches | Search only | Native single | Azure15 | Cap15 | Replay wall time | Greedy15 uses >3 members | Cap15 gate keeps single |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| all | 0 | 870/870 | 0.411 / 1.932 | 0.429 / 2.016 | 0.734 / 2.745 | 0.462 / 2.189 | 2.039 / 4.155 | 429 | 31 |
| all | 3 | 870/870 | 1.097 / 8.673 | 1.141 / 9.172 | 1.632 / 11.696 | 1.238 / 9.838 | 3.110 / 13.843 | 577 | 38 |
| all | 15 | 870/870 | 2.601 / 27.187 | 2.730 / 27.538 | 3.465 / 33.718 | 2.969 / 29.205 | 4.777 / 39.194 | 460 | 87 |
| original | 0 | 600/600 | 0.351 / 1.009 | 0.360 / 1.046 | 0.647 / 1.249 | 0.394 / 1.119 | 1.695 / 2.976 | 311 | 22 |
| original | 3 | 600/600 | 0.899 / 3.834 | 0.945 / 4.014 | 1.367 / 5.177 | 1.015 / 4.538 | 2.685 / 6.782 | 405 | 27 |
| original | 15 | 600/600 | 1.770 / 10.028 | 1.842 / 10.347 | 2.390 / 13.353 | 1.982 / 12.661 | 3.859 / 14.109 | 361 | 31 |
| later | 0 | 270/270 | 1.226 / 2.646 | 1.275 / 2.830 | 1.649 / 3.583 | 1.421 / 3.031 | 3.386 / 8.850 | 118 | 9 |
| later | 3 | 270/270 | 3.992 / 13.690 | 4.224 / 13.908 | 5.267 / 16.152 | 4.525 / 15.416 | 7.022 / 20.008 | 172 | 11 |
| later | 15 | 270/270 | 11.309 / 43.258 | 11.700 / 45.015 | 12.121 / 53.551 | 11.817 / 52.515 | 12.758 / 55.876 | 99 | 56 |

Timing cells show median and 90th percentile seconds. The final two columns count successful searches. Each attributed selector time includes the shared search and native refit, its replay and the additional full-data refits of the members it uses. A gated vote that retains the single model receives the replay charge and the native cost. The replay wall time covers all six selectors and the shared refits. Replay evaluates selectors in the fixed order azure15, greedy15, cap15, azure40, greedy40, cap40 and shares a validation score cache keyed by SHA-256 digests of the predictions. These pooled replay timings describe accounted work. Relative wall-time performance would require independent full runs.

The archive reproduces these tables from the saved scores and retains candidate counts, configuration identifiers and prediction hashes. Repeating the six selection algorithms on newly captured predictions requires another training run.

The archive preserves 3 validation AUC scores of 1.0000000000000002. The audit accepts one floating-point step above one for the internal integration result. Outer scores still require AUC in [0, 1]. No stored score was clipped.
