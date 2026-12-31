# Matched-start ablation tables

Read the [main report](REPORT.md) for conclusions and the [research guide](../../benchmarks/specialists/README.md) for definitions. Counts are wins / practical ties / losses for the candidate named in the row, one vote per dataset. A win requires more than 0.001 additional binary ROC AUC or more than 1% relative reduction in log loss or RMSE. The reverse changes are losses. Calibration only applies to classification.

Results include the full planned comparisons. A parenthesis flags an incomplete time match. The [development](dev-summary.json) and [external](large-summary.json) summaries also give counts on the matched subset, aggregate timing differences and the individual components of each statistical test.

## Development on 60 datasets

### 15 trials

**Compared with Native stack**

| Candidate | CFO | Three starts | Six starts |
| --- | --- | --- | --- |
| B · Original vote | 24/6/30 | 29/8/23 | 26/12/22 |
| C · Three-fold validation | 24/10/26 | 31/12/17 | 32/12/16 |
| D · Static specialists | 24/7/29 | 29/9/22 | 27/11/22 |
| E · Regional routing | 24/6/30 | 29/8/23 | 27/10/23 |
| F · Calibration | 15/5/20 | 17/6/17 | 17/6/17 |
| G · Continuous weights | 22/9/29 | 28/9/23 | 24/13/23 |
| H · Frozen combination | 26/9/25 | 32/12/16 | 33/10/17 |

**Compared with Original vote**

| Candidate | CFO | Three starts | Six starts |
| --- | --- | --- | --- |
| C · Three-fold validation | 24/25/11 | 19/26/15 | 22/24/14 |
| D · Static specialists | 1/59/0 | 1/59/0 | 1/59/0 |
| E · Regional routing | 2/58/0 | 1/57/2 | 1/58/1 |
| F · Calibration | 14/17/9 | 12/17/11 | 12/18/10 |
| G · Continuous weights | 3/54/3 | 1/57/2 | 3/54/3 |
| H · Frozen combination | 27/22/11 | 21/26/13 | 23/26/11 |

**Individual changes compared with the original vote, by task type**

| Task | Candidate | CFO | Three starts | Six starts |
| --- | --- | --- | --- | --- |
| Regression | C · Three-fold validation | 9/7/4 | 7/9/4 | 7/9/4 |
| Regression | D · Static specialists | 1/19/0 | 1/19/0 | 1/19/0 |
| Regression | E · Regional routing | 1/19/0 | 1/18/1 | 1/19/0 |
| Regression | G · Continuous weights | 0/19/1 | 0/20/0 | 0/20/0 |
| Regression | H · Frozen combination | 9/7/4 | 7/10/3 | 7/11/2 |
| Binary | C · Three-fold validation | 8/7/5 | 6/8/6 | 10/7/3 |
| Binary | D · Static specialists | 0/20/0 | 0/20/0 | 0/20/0 |
| Binary | E · Regional routing | 1/19/0 | 0/19/1 | 0/19/1 |
| Binary | F · Calibration | 5/7/8 | 4/7/9 | 5/9/6 |
| Binary | G · Continuous weights | 3/15/2 | 1/17/2 | 3/14/3 |
| Binary | H · Frozen combination | 8/7/5 | 6/8/6 | 10/7/3 |
| Multiclass | C · Three-fold validation | 7/11/2 | 6/9/5 | 5/8/7 |
| Multiclass | D · Static specialists | 0/20/0 | 0/20/0 | 0/20/0 |
| Multiclass | E · Regional routing | 0/20/0 | 0/20/0 | 0/20/0 |
| Multiclass | F · Calibration | 9/10/1 | 8/10/2 | 7/9/4 |
| Multiclass | G · Continuous weights | 0/20/0 | 0/20/0 | 0/20/0 |
| Multiclass | H · Frozen combination | 10/8/2 | 8/8/4 | 6/8/6 |

**Frozen combination compared with native stacking, by task type**

Each entry gives wins, ties and losses followed by the median change across datasets. Positive changes favor the vote. Binary changes are absolute AUC differences. Other changes are relative reductions in error.

| Task | CFO | Three starts | Six starts |
| --- | --- | --- | --- |
| Regression | 11/3/6 · +1.93% | 11/5/4 · +1.69% | 11/4/5 · +1.28% |
| Binary | 6/3/11 · -0.00304 | 9/2/9 · -0.00034 | 10/2/8 · +0.00106 |
| Multiclass | 9/3/8 · +0.47% | 12/5/3 · +3.34% | 12/4/4 · +4.28% |

**Frozen combination compared with native stacking, by seed**

These are sensitivity checks using the two outer folds for each seed. Time was balanced across all six cases together.

| Start | Seed 42 | Seed 137 | Seed 2026 | All seeds |
| --- | --- | --- | --- | --- |
| CFO | 23/11/26 | 29/7/24 | 25/10/25 | 26/9/25 |
| Three starts | 29/7/24 | 30/13/17 | 33/9/18 | 32/12/16 |
| Six starts | 31/13/16 | 33/12/15 | 32/12/16 | 33/10/17 |

### Time matching

**Compared with Native stack**

| Candidate | CFO | Three starts | Six starts |
| --- | --- | --- | --- |
| B · Original vote | 35/6/19 | 29/10/21 | 31/8/21 |
| C · Three-fold validation | 23/8/29 | 27/11/22 | 31/11/18 |
| D · Static specialists | 35/6/19 | 28/10/22 | 31/8/21 |
| E · Regional routing | 35/6/19 | 29/10/21 | 31/8/21 |
| F · Calibration | 19/6/15 | 17/4/19 | 19/4/17 |
| G · Continuous weights | 32/6/22 | 27/11/22 | 30/9/21 |
| H · Frozen combination | 23/8/29 | 28/9/23 | 31/11/18 |

**Compared with Original vote**

| Candidate | CFO | Three starts | Six starts |
| --- | --- | --- | --- |
| C · Three-fold validation | 8/15/37 | 18/16/26 | 14/21/25 |
| D · Static specialists | 4/49/7 | 2/53/5 | 2/56/2 |
| E · Regional routing | 2/50/8 | 2/53/5 | 1/55/4 |
| F · Calibration | 12/17/11 | 10/17/13 | 7/19/14 |
| G · Continuous weights | 4/45/11 | 4/50/6 | 9/47/4 |
| H · Frozen combination | 7/17/36 | 17/18/25 | 14/21/25 |

**Individual changes compared with the original vote, by task type**

| Task | Candidate | CFO | Three starts | Six starts |
| --- | --- | --- | --- | --- |
| Regression | C · Three-fold validation | 3/7/10 | 5/7/8 | 4/9/7 |
| Regression | D · Static specialists | 1/18/1 | 1/19/0 | 1/19/0 |
| Regression | E · Regional routing | 0/19/1 | 1/19/0 | 1/19/0 |
| Regression | G · Continuous weights | 1/17/2 | 2/18/0 | 3/16/1 |
| Regression | H · Frozen combination | 2/8/10 | 5/7/8 | 4/9/7 |
| Binary | C · Three-fold validation | 4/3/13 | 7/2/11 | 8/3/9 |
| Binary | D · Static specialists | 0/15/5 | 1/15/4 | 1/17/2 |
| Binary | E · Regional routing | 1/13/6 | 1/14/5 | 0/16/4 |
| Binary | F · Calibration | 6/8/6 | 6/8/6 | 4/9/7 |
| Binary | G · Continuous weights | 2/13/5 | 2/14/4 | 5/14/1 |
| Binary | H · Frozen combination | 4/3/13 | 7/2/11 | 8/3/9 |
| Multiclass | C · Three-fold validation | 1/5/14 | 6/7/7 | 2/9/9 |
| Multiclass | D · Static specialists | 3/16/1 | 0/19/1 | 0/20/0 |
| Multiclass | E · Regional routing | 1/18/1 | 0/20/0 | 0/20/0 |
| Multiclass | F · Calibration | 6/9/5 | 4/9/7 | 3/10/7 |
| Multiclass | G · Continuous weights | 1/15/4 | 0/18/2 | 1/17/2 |
| Multiclass | H · Frozen combination | 1/6/13 | 5/9/6 | 2/9/9 |

**Frozen combination compared with native stacking, by task type**

Each entry gives wins, ties and losses followed by the median change across datasets. Positive changes favor the vote. Binary changes are absolute AUC differences. Other changes are relative reductions in error.

| Task | CFO | Three starts | Six starts |
| --- | --- | --- | --- |
| Regression | 11/2/7 · +1.66% | 11/5/4 · +1.78% | 10/5/5 · +0.85% |
| Binary | 4/2/14 · -0.00754 | 5/1/14 · -0.00280 | 8/3/9 · -0.00051 |
| Multiclass | 8/4/8 · -0.05% | 12/3/5 · +2.52% | 13/3/4 · +3.82% |

**Frozen combination compared with native stacking, by seed**

These are sensitivity checks using the two outer folds for each seed. Time was balanced across all six cases together.

| Start | Seed 42 | Seed 137 | Seed 2026 | All seeds |
| --- | --- | --- | --- | --- |
| CFO | 23/9/28 | 24/10/26 | 22/11/27 | 23/8/29 |
| Three starts | 29/7/24 | 27/11/22 | 30/9/21 | 28/9/23 |
| Six starts | 28/13/19 | 30/11/19 | 29/10/21 | 31/11/18 |

### Effect of the portfolio with 15 trials

These rows change the starting points while keeping the ensemble method fixed. The cost ratio divides total candidate training time by total reference training time. In the time experiment each initialization has its own stack allowance, so comparing different starts there would also change the budget.

| Method | Candidate | Reference | Wins / ties / losses | Cost ratio |
| --- | --- | --- | --- | --- |
| A · Native stack | Three starts | CFO | 29/21/10 | 1.486× |
| A · Native stack | Six starts | CFO | 33/16/11 | 1.545× |
| A · Native stack | Six starts | Three starts | 18/28/14 | 1.040× |
| B · Original vote | Three starts | CFO | 34/11/15 | 1.557× |
| B · Original vote | Six starts | CFO | 35/11/14 | 1.625× |
| B · Original vote | Six starts | Three starts | 22/23/15 | 1.044× |
| H · Frozen combination | Three starts | CFO | 38/12/10 | 1.472× |
| H · Frozen combination | Six starts | CFO | 39/11/10 | 1.500× |
| H · Frozen combination | Six starts | Three starts | 20/25/15 | 1.019× |

### Resource use

Training seconds and trials are means over individual cases. Members and latency are medians. Time ratios use the total cost divided by the stack allowance on the same eligible cases. The last column counts individual cases within the 5% timing margin. The protocol checks the sum per dataset across six cases and the panel total.

| Start | Arm | 15 trials, s | 15 trials, ratio | Timed trials | Timed s | Timed ratio | Timed members | Timed ms¹ | Cases within 5% |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| CFO | A · Native stack | 0.312 | 1.00× | 15.0 | 0.312 | 1.000× | 3 | 4.78 | 360/360 |
| CFO | B · Original vote | 0.151 | 0.48× | 32.6 | 0.312 | 1.000× | 6 | 6.33 | 326/360 |
| CFO | C · Three-fold validation | 0.376 | 1.21× | 12.4 | 0.312 | 0.999× | 5 | 5.55 | 288/360 |
| CFO | D · Static specialists | 0.156 | 0.50× | 31.8 | 0.312 | 1.000× | 6 | 6.72 | 315/360 |
| CFO | E · Regional routing | 0.158 | 0.51× | 31.5 | 0.312 | 1.000× | 6 | 6.66 | 312/360 |
| CFO | F · Calibration | 0.162 | 0.52× | 30.1 | 0.309 | 1.000× | 5 | 5.69 | 214/240 |
| CFO | G · Continuous weights | 0.144 | 0.46× | 33.2 | 0.311 | 0.999× | 4 | 5.46 | 325/360 |
| CFO | H · Frozen combination | 0.384 | 1.23× | 12.3 | 0.312 | 1.000× | 5 | 5.75 | 286/360 |
| Three starts | A · Native stack | 0.463 | 1.00× | 15.0 | 0.463 | 1.000× | 3 | 4.96 | 360/360 |
| Three starts | B · Original vote | 0.235 | 0.51× | 32.0 | 0.463 | 1.000× | 6 | 7.48 | 325/360 |
| Three starts | C · Three-fold validation | 0.555 | 1.20× | 12.3 | 0.463 | 1.000× | 5 | 6.19 | 302/360 |
| Three starts | D · Static specialists | 0.244 | 0.53× | 31.3 | 0.463 | 1.000× | 6 | 7.72 | 317/360 |
| Three starts | E · Regional routing | 0.246 | 0.53× | 31.1 | 0.463 | 1.000× | 6 | 7.59 | 308/360 |
| Three starts | F · Calibration | 0.261 | 0.53× | 29.8 | 0.492 | 1.001× | 5 | 6.12 | 210/240 |
| Three starts | G · Continuous weights | 0.220 | 0.48× | 33.0 | 0.463 | 1.000× | 4 | 5.75 | 328/360 |
| Three starts | H · Frozen combination | 0.565 | 1.22× | 12.2 | 0.463 | 1.000× | 5 | 6.61 | 292/360 |
| Six starts | A · Native stack | 0.482 | 1.00× | 15.0 | 0.482 | 1.000× | 3 | 4.80 | 360/360 |
| Six starts | B · Original vote | 0.245 | 0.51× | 32.1 | 0.482 | 1.000× | 6 | 6.95 | 337/360 |
| Six starts | C · Three-fold validation | 0.570 | 1.18× | 12.4 | 0.482 | 1.000× | 5 | 6.34 | 296/360 |
| Six starts | D · Static specialists | 0.257 | 0.53× | 31.2 | 0.482 | 1.000× | 6 | 7.34 | 327/360 |
| Six starts | E · Regional routing | 0.262 | 0.54× | 31.1 | 0.482 | 1.001× | 6 | 7.21 | 314/360 |
| Six starts | F · Calibration | 0.273 | 0.53× | 29.6 | 0.513 | 1.000× | 5 | 5.89 | 219/240 |
| Six starts | G · Continuous weights | 0.235 | 0.49× | 33.0 | 0.482 | 1.000× | 4 | 5.57 | 334/360 |
| Six starts | H · Frozen combination | 0.576 | 1.20× | 12.2 | 0.482 | 1.000× | 5 | 6.63 | 289/360 |

¹ Single-row prediction time is a sum of measured components for the votes and a direct measurement for stacking.

### Additional check on individual timing

Here we discard individual H versus A pairs outside 5%, average the remaining folds within seed and keep a dataset only if all three seeds remain. Selection is based on time alone. This changes which cases contribute and is exploratory.

| Start | Cases kept | Datasets kept | H vs A |
| --- | --- | --- | --- |
| CFO | 286/360 | 48 | 19/7/22 |
| Three starts | 292/360 | 49 | 20/9/20 |
| Six starts | 289/360 | 53 | 29/9/15 |

### What happened when routing was available

For E a partition must pass the inner validation screen. The method can still set both local weights to zero. A case is active if at least one of the two regions has positive local weight. The last column gives the median of the positive shares only.

| Limit | Start | Cases | Screen passed | Active cases | Positive share |
| --- | --- | --- | --- | --- | --- |
| 15 trials | CFO | 360 | 66 | 62 | 51.9% |
| 15 trials | Three starts | 360 | 76 | 69 | 63.2% |
| 15 trials | Six starts | 360 | 87 | 79 | 63.2% |
| Time matching | CFO | 360 | 88 | 81 | 53.9% |
| Time matching | Three starts | 360 | 83 | 78 | 53.8% |
| Time matching | Six starts | 360 | 87 | 80 | 54.0% |

## Validation on nine new datasets

### 15 trials

**Compared with Native stack**

| Candidate | CFO | Three starts | Six starts |
| --- | --- | --- | --- |
| B · Original vote | 2/3/4 | 4/3/2 | 4/4/1 |
| C · Three-fold validation | 3/4/2 | 5/4/0 | 5/4/0 |
| D · Static specialists | 2/4/3 | 3/4/2 | 4/4/1 |
| E · Regional routing | 2/3/4 | 3/3/3 | 4/3/2 |
| F · Calibration | 3/0/3 | 4/0/2 | 4/2/0 |
| G · Continuous weights | 2/3/4 | 4/3/2 | 4/4/1 |
| H · Frozen combination | 4/4/1 | 5/4/0 | 5/4/0 |

**Compared with Original vote**

| Candidate | CFO | Three starts | Six starts |
| --- | --- | --- | --- |
| C · Three-fold validation | 4/5/0 | 3/6/0 | 1/6/2 |
| D · Static specialists | 1/8/0 | 1/7/1 | 1/8/0 |
| E · Regional routing | 0/9/0 | 0/8/1 | 2/5/2 |
| F · Calibration | 2/3/1 | 1/4/1 | 2/3/1 |
| G · Continuous weights | 0/9/0 | 0/9/0 | 0/9/0 |
| H · Frozen combination | 4/5/0 | 4/5/0 | 2/6/1 |

**Individual changes compared with the original vote, by task type**

| Task | Candidate | CFO | Three starts | Six starts |
| --- | --- | --- | --- | --- |
| Regression | C · Three-fold validation | 0/3/0 | 0/3/0 | 0/3/0 |
| Regression | D · Static specialists | 0/3/0 | 0/3/0 | 0/3/0 |
| Regression | E · Regional routing | 0/3/0 | 0/3/0 | 0/3/0 |
| Regression | G · Continuous weights | 0/3/0 | 0/3/0 | 0/3/0 |
| Regression | H · Frozen combination | 0/3/0 | 0/3/0 | 0/3/0 |
| Binary | C · Three-fold validation | 3/0/0 | 3/0/0 | 1/1/1 |
| Binary | D · Static specialists | 1/2/0 | 1/1/1 | 1/2/0 |
| Binary | E · Regional routing | 0/3/0 | 0/2/1 | 1/0/2 |
| Binary | F · Calibration | 1/1/1 | 0/2/1 | 1/1/1 |
| Binary | G · Continuous weights | 0/3/0 | 0/3/0 | 0/3/0 |
| Binary | H · Frozen combination | 3/0/0 | 3/0/0 | 1/1/1 |
| Multiclass | C · Three-fold validation | 1/2/0 | 0/3/0 | 0/2/1 |
| Multiclass | D · Static specialists | 0/3/0 | 0/3/0 | 0/3/0 |
| Multiclass | E · Regional routing | 0/3/0 | 0/3/0 | 1/2/0 |
| Multiclass | F · Calibration | 1/2/0 | 1/2/0 | 1/2/0 |
| Multiclass | G · Continuous weights | 0/3/0 | 0/3/0 | 0/3/0 |
| Multiclass | H · Frozen combination | 1/2/0 | 1/2/0 | 1/2/0 |

**Frozen combination compared with native stacking, by task type**

Each entry gives wins, ties and losses followed by the median change across datasets. Positive changes favor the vote. Binary changes are absolute AUC differences. Other changes are relative reductions in error.

| Task | CFO | Three starts | Six starts |
| --- | --- | --- | --- |
| Regression | 0/3/0 · -0.02% | 0/3/0 · -0.00% | 0/3/0 · +0.04% |
| Binary | 1/1/1 · -0.00077 | 2/1/0 · +0.00124 | 2/1/0 · +0.00225 |
| Multiclass | 3/0/0 · +7.60% | 3/0/0 · +12.10% | 3/0/0 · +10.02% |

**Frozen combination compared with native stacking, by seed**

These are sensitivity checks using the two outer folds for each seed. Time was balanced across all six cases together.

| Start | Seed 42 | Seed 137 | Seed 2026 | All seeds |
| --- | --- | --- | --- | --- |
| CFO | 3/4/2 | 5/3/1 | 4/3/2 | 4/4/1 |
| Three starts | 4/3/2 | 5/4/0 | 5/3/1 | 5/4/0 |
| Six starts | 6/3/0 | 5/4/0 | 5/3/1 | 5/4/0 |

### Time matching

**Compared with Native stack**

| Candidate | CFO | Three starts | Six starts |
| --- | --- | --- | --- |
| B · Original vote | 3/5/1 | 4/3/2 | 4/4/1 |
| C · Three-fold validation | 3/4/2 | 4/5/0 | 5/3/1 |
| D · Static specialists | 4/4/1 | 4/3/2 | 4/4/1 |
| E · Regional routing | 4/4/1 | 4/3/2 | 4/4/1 |
| F · Calibration | 5/0/1 | 4/0/2 | 3/2/1 |
| G · Continuous weights | 3/5/1 | 4/3/2 | 4/4/1 |
| H · Frozen combination | 3/4/2 | 4/5/0 | 5/3/1 |

**Compared with Original vote**

| Candidate | CFO | Three starts | Six starts |
| --- | --- | --- | --- |
| C · Three-fold validation | 1/5/3 | 2/6/1 | 1/6/2 |
| D · Static specialists | 1/7/1 | 2/7/0 | 2/5/2 |
| E · Regional routing | 1/6/2 | 2/7/0 | 0/5/4 |
| F · Calibration | 3/2/1 | 2/3/1 | 0/3/3 |
| G · Continuous weights | 0/9/0 | 0/8/1 | 0/9/0 |
| H · Frozen combination | 1/5/3 | 2/6/1 | 1/6/2 |

**Individual changes compared with the original vote, by task type**

| Task | Candidate | CFO | Three starts | Six starts |
| --- | --- | --- | --- | --- |
| Regression | C · Three-fold validation | 0/3/0 | 0/3/0 | 0/3/0 |
| Regression | D · Static specialists | 0/3/0 | 0/3/0 | 0/3/0 |
| Regression | E · Regional routing | 0/3/0 | 0/3/0 | 0/3/0 |
| Regression | G · Continuous weights | 0/3/0 | 0/3/0 | 0/3/0 |
| Regression | H · Frozen combination | 0/3/0 | 0/3/0 | 0/3/0 |
| Binary | C · Three-fold validation | 1/1/1 | 2/1/0 | 1/1/1 |
| Binary | D · Static specialists | 1/1/1 | 2/1/0 | 2/0/1 |
| Binary | E · Regional routing | 1/1/1 | 2/1/0 | 0/0/3 |
| Binary | F · Calibration | 2/0/1 | 2/1/0 | 0/1/2 |
| Binary | G · Continuous weights | 0/3/0 | 0/2/1 | 0/3/0 |
| Binary | H · Frozen combination | 1/1/1 | 2/1/0 | 1/1/1 |
| Multiclass | C · Three-fold validation | 0/1/2 | 0/2/1 | 0/2/1 |
| Multiclass | D · Static specialists | 0/3/0 | 0/3/0 | 0/2/1 |
| Multiclass | E · Regional routing | 0/2/1 | 0/3/0 | 0/2/1 |
| Multiclass | F · Calibration | 1/2/0 | 0/2/1 | 0/2/1 |
| Multiclass | G · Continuous weights | 0/3/0 | 0/3/0 | 0/3/0 |
| Multiclass | H · Frozen combination | 0/1/2 | 0/2/1 | 0/2/1 |

**Frozen combination compared with native stacking, by task type**

Each entry gives wins, ties and losses followed by the median change across datasets. Positive changes favor the vote. Binary changes are absolute AUC differences. Other changes are relative reductions in error.

| Task | CFO | Three starts | Six starts |
| --- | --- | --- | --- |
| Regression | 0/3/0 · -0.00% | 0/3/0 · -0.00% | 0/3/0 · +0.13% |
| Binary | 1/1/1 · -0.00050 | 1/2/0 · +0.00078 | 2/0/1 · +0.00126 |
| Multiclass | 2/0/1 · +2.32% | 3/0/0 · +12.10% | 3/0/0 · +10.37% |

**Frozen combination compared with native stacking, by seed**

These are sensitivity checks using the two outer folds for each seed. Time was balanced across all six cases together.

| Start | Seed 42 | Seed 137 | Seed 2026 | All seeds |
| --- | --- | --- | --- | --- |
| CFO | 2/4/3 | 4/3/2 | 3/3/3 | 3/4/2 |
| Three starts | 4/4/1 | 4/4/1 | 5/3/1 | 4/5/0 |
| Six starts | 5/4/0 | 4/4/1 | 5/3/1 | 5/3/1 |

### Effect of the portfolio with 15 trials

These rows change the starting points while keeping the ensemble method fixed. The cost ratio divides total candidate training time by total reference training time. In the time experiment each initialization has its own stack allowance, so comparing different starts there would also change the budget.

| Method | Candidate | Reference | Wins / ties / losses | Cost ratio |
| --- | --- | --- | --- | --- |
| A · Native stack | Three starts | CFO | 3/5/1 | 1.715× |
| A · Native stack | Six starts | CFO | 3/4/2 | 1.794× |
| A · Native stack | Six starts | Three starts | 2/5/2 | 1.046× |
| B · Original vote | Three starts | CFO | 5/4/0 | 2.001× |
| B · Original vote | Six starts | CFO | 5/4/0 | 1.915× |
| B · Original vote | Six starts | Three starts | 1/6/2 | 0.957× |
| H · Frozen combination | Three starts | CFO | 4/5/0 | 1.809× |
| H · Frozen combination | Six starts | CFO | 4/5/0 | 1.716× |
| H · Frozen combination | Six starts | Three starts | 1/6/2 | 0.949× |

### Resource use

Training seconds and trials are means over individual cases. Members and latency are medians. Time ratios use the total cost divided by the stack allowance on the same eligible cases. The last column counts individual cases within the 5% timing margin. The protocol checks the sum per dataset across six cases and the panel total.

| Start | Arm | 15 trials, s | 15 trials, ratio | Timed trials | Timed s | Timed ratio | Timed members | Timed ms¹ | Cases within 5% |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| CFO | A · Native stack | 0.829 | 1.00× | 15.0 | 0.829 | 1.000× | 3 | 6.58 | 54/54 |
| CFO | B · Original vote | 0.332 | 0.40× | 35.7 | 0.828 | 0.999× | 7 | 9.70 | 46/54 |
| CFO | C · Three-fold validation | 0.795 | 0.96× | 15.8 | 0.829 | 1.000× | 5 | 8.93 | 44/54 |
| CFO | D · Static specialists | 0.349 | 0.42× | 33.2 | 0.829 | 1.001× | 9 | 12.74 | 36/54 |
| CFO | E · Regional routing | 0.367 | 0.44× | 31.7 | 0.829 | 1.000× | 7 | 10.67 | 34/54 |
| CFO | F · Calibration | 0.306 | 0.43× | 32.2 | 0.709 | 1.000× | 5 | 7.09 | 33/36 |
| CFO | G · Continuous weights | 0.304 | 0.37× | 36.9 | 0.829 | 1.001× | 5.5 | 8.34 | 44/54 |
| CFO | H · Frozen combination | 0.864 | 1.04× | 15.1 | 0.828 | 0.999× | 5.5 | 7.78 | 37/54 |
| Three starts | A · Native stack | 1.421 | 1.00× | 15.0 | 1.421 | 1.000× | 3 | 6.22 | 54/54 |
| Three starts | B · Original vote | 0.664 | 0.47× | 35.1 | 1.422 | 1.001× | 8 | 10.64 | 46/54 |
| Three starts | C · Three-fold validation | 1.501 | 1.06× | 14.5 | 1.422 | 1.000× | 6 | 9.35 | 42/54 |
| Three starts | D · Static specialists | 0.695 | 0.49× | 32.2 | 1.422 | 1.001× | 10 | 13.18 | 34/54 |
| Three starts | E · Regional routing | 0.711 | 0.50× | 30.6 | 1.422 | 1.000× | 9 | 11.31 | 29/54 |
| Three starts | F · Calibration | 0.644 | 0.48× | 31.7 | 1.354 | 1.000× | 6.5 | 7.96 | 32/36 |
| Three starts | G · Continuous weights | 0.593 | 0.42× | 36.7 | 1.422 | 1.000× | 6.5 | 9.49 | 49/54 |
| Three starts | H · Frozen combination | 1.562 | 1.10× | 14.2 | 1.421 | 1.000× | 6 | 9.51 | 41/54 |
| Six starts | A · Native stack | 1.487 | 1.00× | 15.0 | 1.487 | 1.000× | 3 | 6.09 | 54/54 |
| Six starts | B · Original vote | 0.635 | 0.43× | 36.8 | 1.488 | 1.000× | 8 | 10.35 | 50/54 |
| Six starts | C · Three-fold validation | 1.425 | 0.96× | 15.5 | 1.486 | 0.999× | 6 | 9.33 | 41/54 |
| Six starts | D · Static specialists | 0.676 | 0.45× | 33.6 | 1.488 | 1.001× | 10.5 | 13.68 | 35/54 |
| Six starts | E · Regional routing | 0.696 | 0.47× | 33.1 | 1.488 | 1.001× | 9 | 11.33 | 26/54 |
| Six starts | F · Calibration | 0.616 | 0.44× | 33.3 | 1.389 | 1.001× | 6.5 | 7.59 | 36/36 |
| Six starts | G · Continuous weights | 0.593 | 0.40× | 38.3 | 1.489 | 1.001× | 6 | 9.42 | 48/54 |
| Six starts | H · Frozen combination | 1.482 | 1.00× | 15.2 | 1.487 | 1.000× | 6 | 9.45 | 43/54 |

¹ Single-row prediction time is a sum of measured components for the votes and a direct measurement for stacking.

### Additional check on individual timing

Here we discard individual H versus A pairs outside 5%, average the remaining folds within seed and keep a dataset only if all three seeds remain. Selection is based on time alone. This changes which cases contribute and is exploratory.

| Start | Cases kept | Datasets kept | H vs A |
| --- | --- | --- | --- |
| CFO | 37/54 | 6 | 1/4/1 |
| Three starts | 41/54 | 6 | 3/3/0 |
| Six starts | 43/54 | 9 | 5/4/0 |

### What happened when routing was available

For E a partition must pass the inner validation screen. The method can still set both local weights to zero. A case is active if at least one of the two regions has positive local weight. The last column gives the median of the positive shares only.

| Limit | Start | Cases | Screen passed | Active cases | Positive share |
| --- | --- | --- | --- | --- | --- |
| 15 trials | CFO | 54 | 21 | 18 | 82.6% |
| 15 trials | Three starts | 54 | 24 | 22 | 90.0% |
| 15 trials | Six starts | 54 | 30 | 28 | 85.8% |
| Time matching | CFO | 54 | 29 | 26 | 84.8% |
| Time matching | Three starts | 54 | 36 | 32 | 72.4% |
| Time matching | Six starts | 54 | 31 | 29 | 84.7% |

## Individual external scores

Each score is a mean over the two folds and three seeds. For each dataset the three rows correspond to three different starting conditions. Higher AUC is better and lower log loss or RMSE is better. The full precision values for every arm are in [large-datasets.csv](large-datasets.csv).

### External scores under 15 trials

| Dataset | Start | Metric | A stack | B vote | H frozen | H gain vs A | H vs A |
| --- | --- | --- | --- | --- | --- | --- | --- |
| [Workplace smoking survey](https://vincentarelbundock.github.io/Rdatasets/doc/AER/SmokeBan.html) | CFO | roc_auc | 0.643084 | 0.641776 | 0.649173 | +0.00609 | Win |
| [Workplace smoking survey](https://vincentarelbundock.github.io/Rdatasets/doc/AER/SmokeBan.html) | Three starts | roc_auc | 0.648894 | 0.646960 | 0.649554 | +0.00066 | Tie |
| [Workplace smoking survey](https://vincentarelbundock.github.io/Rdatasets/doc/AER/SmokeBan.html) | Six starts | roc_auc | 0.647573 | 0.645582 | 0.649826 | +0.00225 | Win |
| [Simulated credit default](https://vincentarelbundock.github.io/Rdatasets/doc/ISLR/Default.html) | CFO | roc_auc | 0.933187 | 0.930131 | 0.932416 | -0.00077 | Tie |
| [Simulated credit default](https://vincentarelbundock.github.io/Rdatasets/doc/ISLR/Default.html) | Three starts | roc_auc | 0.932664 | 0.934017 | 0.935072 | +0.00241 | Win |
| [Simulated credit default](https://vincentarelbundock.github.io/Rdatasets/doc/ISLR/Default.html) | Six starts | roc_auc | 0.937070 | 0.937062 | 0.936373 | -0.00070 | Tie |
| [Chicago taxi tips](https://vincentarelbundock.github.io/Rdatasets/doc/modeldata/taxi.html) | CFO | roc_auc | 0.647469 | 0.630596 | 0.635317 | -0.01215 | Loss |
| [Chicago taxi tips](https://vincentarelbundock.github.io/Rdatasets/doc/modeldata/taxi.html) | Three starts | roc_auc | 0.650224 | 0.645221 | 0.651464 | +0.00124 | Win |
| [Chicago taxi tips](https://vincentarelbundock.github.io/Rdatasets/doc/modeldata/taxi.html) | Six starts | roc_auc | 0.636919 | 0.644793 | 0.642973 | +0.00605 | Win |
| [Pen digits](https://www.openml.org/d/32) | CFO | log_loss | 0.211876 | 0.245595 | 0.149572 | +29.41% | Win |
| [Pen digits](https://www.openml.org/d/32) | Three starts | log_loss | 0.205836 | 0.070733 | 0.056258 | +72.67% | Win |
| [Pen digits](https://www.openml.org/d/32) | Six starts | log_loss | 0.205489 | 0.113228 | 0.068504 | +66.66% | Win |
| [National Health Interview Survey health rating](https://vincentarelbundock.github.io/Rdatasets/doc/stevedata/mm_nhis.html) | CFO | log_loss | 1.257884 | 1.223144 | 1.222486 | +2.81% | Win |
| [National Health Interview Survey health rating](https://vincentarelbundock.github.io/Rdatasets/doc/stevedata/mm_nhis.html) | Three starts | log_loss | 1.258123 | 1.217484 | 1.217744 | +3.21% | Win |
| [National Health Interview Survey health rating](https://vincentarelbundock.github.io/Rdatasets/doc/stevedata/mm_nhis.html) | Six starts | log_loss | 1.258755 | 1.217966 | 1.217873 | +3.25% | Win |
| [Comic character alignment](https://vincentarelbundock.github.io/Rdatasets/doc/openintro/comics.html) | CFO | log_loss | 0.980005 | 0.907930 | 0.905553 | +7.60% | Win |
| [Comic character alignment](https://vincentarelbundock.github.io/Rdatasets/doc/openintro/comics.html) | Three starts | log_loss | 1.011646 | 0.889625 | 0.889228 | +12.10% | Win |
| [Comic character alignment](https://vincentarelbundock.github.io/Rdatasets/doc/openintro/comics.html) | Six starts | log_loss | 0.992159 | 0.892997 | 0.892776 | +10.02% | Win |
| [General Social Survey vocabulary](https://vincentarelbundock.github.io/Rdatasets/doc/carData/GSSvocab.html) | CFO | rmse | 1.790221 | 1.791357 | 1.793467 | -0.18% | Tie |
| [General Social Survey vocabulary](https://vincentarelbundock.github.io/Rdatasets/doc/carData/GSSvocab.html) | Three starts | rmse | 1.783805 | 1.782771 | 1.781837 | +0.11% | Tie |
| [General Social Survey vocabulary](https://vincentarelbundock.github.io/Rdatasets/doc/carData/GSSvocab.html) | Six starts | rmse | 1.781918 | 1.781596 | 1.780972 | +0.05% | Tie |
| [Youth survey body weight](https://vincentarelbundock.github.io/Rdatasets/doc/openintro/yrbss.html) | CFO | rmse | 14.461010 | 14.468051 | 14.461464 | -0.00% | Tie |
| [Youth survey body weight](https://vincentarelbundock.github.io/Rdatasets/doc/openintro/yrbss.html) | Three starts | rmse | 14.436513 | 14.450708 | 14.445268 | -0.06% | Tie |
| [Youth survey body weight](https://vincentarelbundock.github.io/Rdatasets/doc/openintro/yrbss.html) | Six starts | rmse | 14.421845 | 14.436110 | 14.415742 | +0.04% | Tie |
| [Weeks worked by mothers](https://vincentarelbundock.github.io/Rdatasets/doc/AER/Fertility2.html) | CFO | rmse | 21.345050 | 21.348571 | 21.348442 | -0.02% | Tie |
| [Weeks worked by mothers](https://vincentarelbundock.github.io/Rdatasets/doc/AER/Fertility2.html) | Three starts | rmse | 21.343242 | 21.343989 | 21.343960 | -0.00% | Tie |
| [Weeks worked by mothers](https://vincentarelbundock.github.io/Rdatasets/doc/AER/Fertility2.html) | Six starts | rmse | 21.341591 | 21.340623 | 21.341295 | +0.00% | Tie |

### External scores under time matching

| Dataset | Start | Metric | A stack | B vote | H frozen | H gain vs A | H vs A |
| --- | --- | --- | --- | --- | --- | --- | --- |
| [Workplace smoking survey](https://vincentarelbundock.github.io/Rdatasets/doc/AER/SmokeBan.html) | CFO | roc_auc | 0.643084 | 0.643220 | 0.647176 | +0.00409 | Win |
| [Workplace smoking survey](https://vincentarelbundock.github.io/Rdatasets/doc/AER/SmokeBan.html) | Three starts | roc_auc | 0.648894 | 0.642389 | 0.648996 | +0.00010 | Tie |
| [Workplace smoking survey](https://vincentarelbundock.github.io/Rdatasets/doc/AER/SmokeBan.html) | Six starts | roc_auc | 0.647573 | 0.646403 | 0.648830 | +0.00126 | Win |
| [Simulated credit default](https://vincentarelbundock.github.io/Rdatasets/doc/ISLR/Default.html) | CFO | roc_auc | 0.933187 | 0.932970 | 0.932683 | -0.00050 | Tie |
| [Simulated credit default](https://vincentarelbundock.github.io/Rdatasets/doc/ISLR/Default.html) | Three starts | roc_auc | 0.932664 | 0.934777 | 0.934524 | +0.00186 | Win |
| [Simulated credit default](https://vincentarelbundock.github.io/Rdatasets/doc/ISLR/Default.html) | Six starts | roc_auc | 0.937070 | 0.937869 | 0.935916 | -0.00115 | Loss |
| [Chicago taxi tips](https://vincentarelbundock.github.io/Rdatasets/doc/modeldata/taxi.html) | CFO | roc_auc | 0.647469 | 0.637254 | 0.631829 | -0.01564 | Loss |
| [Chicago taxi tips](https://vincentarelbundock.github.io/Rdatasets/doc/modeldata/taxi.html) | Three starts | roc_auc | 0.650224 | 0.640505 | 0.651009 | +0.00078 | Tie |
| [Chicago taxi tips](https://vincentarelbundock.github.io/Rdatasets/doc/modeldata/taxi.html) | Six starts | roc_auc | 0.636919 | 0.642246 | 0.641994 | +0.00507 | Win |
| [Pen digits](https://www.openml.org/d/32) | CFO | log_loss | 0.211876 | 0.088370 | 0.272145 | -28.45% | Loss |
| [Pen digits](https://www.openml.org/d/32) | Three starts | log_loss | 0.205836 | 0.045516 | 0.074877 | +63.62% | Win |
| [Pen digits](https://www.openml.org/d/32) | Six starts | log_loss | 0.205489 | 0.046032 | 0.091745 | +55.35% | Win |
| [National Health Interview Survey health rating](https://vincentarelbundock.github.io/Rdatasets/doc/stevedata/mm_nhis.html) | CFO | log_loss | 1.257884 | 1.218489 | 1.228727 | +2.32% | Win |
| [National Health Interview Survey health rating](https://vincentarelbundock.github.io/Rdatasets/doc/stevedata/mm_nhis.html) | Three starts | log_loss | 1.258123 | 1.216984 | 1.218927 | +3.12% | Win |
| [National Health Interview Survey health rating](https://vincentarelbundock.github.io/Rdatasets/doc/stevedata/mm_nhis.html) | Six starts | log_loss | 1.258755 | 1.216871 | 1.218456 | +3.20% | Win |
| [Comic character alignment](https://vincentarelbundock.github.io/Rdatasets/doc/openintro/comics.html) | CFO | log_loss | 0.980005 | 0.888071 | 0.911813 | +6.96% | Win |
| [Comic character alignment](https://vincentarelbundock.github.io/Rdatasets/doc/openintro/comics.html) | Three starts | log_loss | 1.011646 | 0.885085 | 0.889282 | +12.10% | Win |
| [Comic character alignment](https://vincentarelbundock.github.io/Rdatasets/doc/openintro/comics.html) | Six starts | log_loss | 0.992159 | 0.884677 | 0.889301 | +10.37% | Win |
| [General Social Survey vocabulary](https://vincentarelbundock.github.io/Rdatasets/doc/carData/GSSvocab.html) | CFO | rmse | 1.790221 | 1.778572 | 1.787699 | +0.14% | Tie |
| [General Social Survey vocabulary](https://vincentarelbundock.github.io/Rdatasets/doc/carData/GSSvocab.html) | Three starts | rmse | 1.783805 | 1.778146 | 1.781033 | +0.16% | Tie |
| [General Social Survey vocabulary](https://vincentarelbundock.github.io/Rdatasets/doc/carData/GSSvocab.html) | Six starts | rmse | 1.781918 | 1.776828 | 1.779440 | +0.14% | Tie |
| [Youth survey body weight](https://vincentarelbundock.github.io/Rdatasets/doc/openintro/yrbss.html) | CFO | rmse | 14.461010 | 14.429325 | 14.491696 | -0.21% | Tie |
| [Youth survey body weight](https://vincentarelbundock.github.io/Rdatasets/doc/openintro/yrbss.html) | Three starts | rmse | 14.436513 | 14.424047 | 14.440032 | -0.02% | Tie |
| [Youth survey body weight](https://vincentarelbundock.github.io/Rdatasets/doc/openintro/yrbss.html) | Six starts | rmse | 14.421845 | 14.391188 | 14.403351 | +0.13% | Tie |
| [Weeks worked by mothers](https://vincentarelbundock.github.io/Rdatasets/doc/AER/Fertility2.html) | CFO | rmse | 21.345050 | 21.344445 | 21.345757 | -0.00% | Tie |
| [Weeks worked by mothers](https://vincentarelbundock.github.io/Rdatasets/doc/AER/Fertility2.html) | Three starts | rmse | 21.343242 | 21.344458 | 21.343850 | -0.00% | Tie |
| [Weeks worked by mothers](https://vincentarelbundock.github.io/Rdatasets/doc/AER/Fertility2.html) | Six starts | rmse | 21.341591 | 21.341721 | 21.341754 | -0.00% | Tie |
