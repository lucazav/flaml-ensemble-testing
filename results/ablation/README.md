# Which change helped FLAML?

**At a fixed number of trials, the three learned starts accounted for the gain.** They also made search substantially more expensive. The new selector with a three-model limit had no practical wins on its main effect at either budget. For a strict training deadline, the [earlier matched-time results](../portfolio/main/REPORT.md) remain the relevant evidence.

[Full report](REPORT.md) · [Task scores and effects](TASKS.md) · [Interactive effects](effects.html) · [Protocol](../../benchmarks/ABLATION_PROTOCOL.md) · [Paired cases](paired.csv)

## The controlled comparison

Each of 29 OpenML tasks contributed ten official folds and three search seeds. At 15 and 30 trials we crossed ordinary FLAML CFO starts and a three-point prefix with two selectors. The existing Azure-style selector and the new capped greedy selector shared precisely the same held-out predictions within each search. We also ran a 15-point prefix and four additional selector variants. All 5,220 searches completed, covering 117,450 trials and 31,320 raw votes. No trial was dropped as invalid or deduplicated.

| Effect | 15 trials | 30 trials |
|---|---:|---:|
| Three learned starts, averaged over selectors | 27 / 1 / 1 | 25 / 3 / 1 |
| New selector, averaged over initializations | 0 / 24 / 5 | 0 / 23 / 6 |
| Both changes together | 27 / 1 / 1 | 25 / 3 / 1 |
| Interaction, positive / negligible / negative | 2 / 23 / 4 | 1 / 25 / 3 |

Counts are task wins / ties / losses. A tie means the difference is within 0.001 absolute ROC AUC or 1% of the loss of CFO with the Azure-style vote. Effects add on this common scale before conversion into counts. Averaging over the second factor separates the contribution of the first factor. The interaction measures how much the effect of initialization changes with the selector.

The portfolio's net practical win proportion was +89.7 percentage points at 15 trials and +82.8 at 30. The respective 95% stratified bootstrap intervals were +75.9 to +100.0 and +65.5 to +96.6 points. Both interaction intervals included zero. These intervals resample complete dataset blocks. This explanatory study reuses the 29 previous tasks and has no independent confirmation panel.

| Median portfolio main effect by metric | 15 trials | 30 trials |
|---|---:|---:|
| Binary classification, 9 tasks | +0.01334 AUC | +0.00808 AUC |
| Multiclass classification, 9 tasks | 22.70% lower log loss | 14.37% lower log loss |
| Regression, 11 tasks | 6.52% lower RMSE | 5.35% lower RMSE |

The portfolio effect exceeded the practical margin on all nine later tasks at both budgets. Resampling those nine positive outcomes can only yield positive outcomes, so the resulting 100% to 100% interval describes this particular sample. The original panel recorded 18 / 1 / 1 and 16 / 3 / 1. The only clear deterioration in both panels combined was on blood-transfusion-service-center. The AUC change there was −0.00949 at 15 trials and −0.00739 at 30. At 30 trials the portfolio main effect had 26 practical wins for each individual seed. The aggregate had 25 because the margin applies after averaging scores.

## What the controls tell us

- **Holding the original selector fixed** gave 27 / 1 / 1 and 25 / 3 / 1 for the short portfolio versus default starts. A single model selected by FLAML also benefited from the short prefix, with 27 / 2 / 0 and 24 / 3 / 2 against its default-start counterpart.
- **Holding the short portfolio fixed** gave 0 / 26 / 3 and 0 / 25 / 4 for uncapped single-start greedy versus Azure-style voting. Adding the three-member limit to greedy yielded 0 / 27 / 2 and 0 / 24 / 5. These are separate pairwise comparisons with their own reference losses. At 30 trials, 577 of 870 uncapped greedy votes used more than three members.
- **Increasing the vote length** from 15 to 40 positions with the short portfolio and capped selector yielded 0 / 29 / 0 and 2 / 27 / 0. A validation gate left the combined practical counts unchanged at each budget.
- **Using all 15 portfolio points** with the capped vote beat the three-point prefix on 16 tasks at 15 trials and 21 at 30. At the shorter budget those 15 starts consume every trial. The candidate pools were byte-identical across the three seeds on all 290 folds. Treat this as a deterministic portfolio control.

## The cost of the gain

| Search time summed over 870 searches per cell | 15 trials | 30 trials |
|---|---:|---:|
| Default starts | 281.9 s | 651.3 s |
| Three learned starts | 1,185.0 s | 2,673.0 s |
| Fifteen learned starts | 1,548.7 s | 7,003.7 s |

The short prefix used **4.20× and 4.10×** the aggregate search time of the default starts. Taking the median of the 29 per-task ratios instead gives 2.95× and 2.90×. These figures exclude final refits, selector replay and the one-time offline portfolio build. The search arms share a tree count domain, but the learned starts and later CFO proposals can train more expensive models. This experiment isolates the initialization policy as a whole. It does not distinguish the value of learning the prefix from the effect of larger starting configurations.

**Recommendation.** Under a trial-count limit, test the short prefix with the existing Azure-style vote. Under a wall-clock limit, keep the current reference and measure any cheaper initialization policy under the same end-to-end time budget. Reserve a three-member limit for an explicit inference constraint. An upstream change in the default selector is unsupported by this study.

## Reproduction

The [archive](runs.json.gz) stores the measured scores, trial identities, candidate and prediction hashes, trajectories and timings. Rebuild the tables and the offline chart from the repository root.

```sh
python -m benchmarks.ablation_report
python -m benchmarks.ablation_view
```

Open `effects.html` locally to switch trial counts. The [frozen configuration](frozen.json) identifies the training code and environment. The [protocol](../../benchmarks/ABLATION_PROTOCOL.md) includes the command for full retraining. The report retains three validation values of 1.0000000000000002 on kr-vs-kp, from two searches where ROC integration rounded one floating-point step above one. The audit checks that boundary explicitly. No outer AUC exceeded one.
