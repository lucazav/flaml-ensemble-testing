# Choosing warm starts by task type

This exploratory replay uses the [1,410 saved cases](../expanded_portfolio/main/paired.csv) from the [six-start comparison](../expanded_portfolio/README.md). We formulated the rule after inspecting those tasks. It chooses the three-start vote for both classification metrics and the six-start vote for RMSE. All arms use CFO and the original Caruana vote.

Each cell counts task wins / ties / losses for the first method after averaging seeds within folds and folds within tasks. The practical margins are 0.001 AUC and 1% relative loss. The larger margins are 0.005 and 5%. The last column shows each search seed separately.

| Panel | Rule vs CFO | vs three | vs six | vs CFO, larger margins | vs CFO at 42, 137, 2026 |
| --- | --- | --- | --- | --- | --- |
| Original | 13/7/0 | 3/16/1 | 3/15/2 | 4/16/0 | 10/8/2 · 11/9/0 · 12/6/2 |
| Later 1× | 8/1/0 | 2/6/1 | 2/6/1 | 4/5/0 | 7/1/1 · 6/2/1 · 7/2/0 |
| Later 2× | 8/1/0 | 3/6/0 | 4/5/0 | 1/8/0 | 6/0/3 · 8/0/1 · 8/1/0 |
| Later 4× | 3/4/2 | 2/7/0 | 2/6/1 | 0/8/1 | 6/2/1 · 4/4/1 · 1/4/4 |

## What an inner score can decide

Auto uses the chosen arm's validation gate between its own single winner and its vote. Pick fits all three arms on each fold and seed and keeps the vote with the best inner validation score. Exact ties favor CFO, then three, then six. Both are evaluated using the corresponding outer predictions. Pick costs approximately three times as much. The training pilot in the [decision guide](../../docs/decision-guide.md) uses additional held-out training folds and is a separate procedure.

Fit seconds sum complete fits, including selection and refits. Rule and CFO each pay for one search per case. The spread is the largest task-level ratio of longer to shorter cumulative fit time minus one for Rule versus CFO.

| Panel | Rule s | CFO s | Max spread | Auto vs Rule | Pick vs Rule | Pick s |
| --- | --- | --- | --- | --- | --- | --- |
| Original | 1153.75 | 1151.78 | 0.58% | 0/20/0 | 3/12/5 | 3459.78 |
| Later 1× | 321.50 | 321.89 | 0.65% | 0/9/0 | 6/3/0 | 965.47 |
| Later 2× | 643.73 | 641.60 | 1.00% | 0/9/0 | 4/5/0 | 1928.48 |
| Later 4× | 1284.15 | 1286.02 | 0.46% | 0/9/0 | 4/5/0 | 3853.85 |

Regenerate from the checkout with `python -m benchmarks.advisor_replay`.
