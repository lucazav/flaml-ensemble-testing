# Selective repeated validation on 105 previously studied datasets

## Question

Can we recover some of the benefit of three validation partitions while keeping enough time to search for useful configurations? The earlier study found that repeating validation on every candidate helped with a fixed set of 15 trials and became expensive with a fixed total training time. This follow-up reuses those same tasks. It is a development study. Results from the first study were already known when we chose these hypotheses.

## Frozen design

Use the 105 task keys, input bytes and fold identities from the [previous study](../study105/PROTOCOL.md) with outer folds 0 and 5, each with seeds 42, 137 and 2026. Preserve the same three starting configurations, learners, internal 20% holdout, FLAML 3.1.0 CFO configuration and full-data refits. Keep the 13 earlier procedures unchanged. Reuse the sealed measurements for their searches, predictions, costs and decisions. Check every shared trace, input and split against the previous study. Only after freezing all new timing decisions may scoring read the new outer test predictions and use outer answers.

The primary method is **top5**. Rank configurations by the loss on the original search holdout, resolving ties by the earlier trial. Retain the five best, or all if fewer exist. Five is one third of the 15-trial panel and allows several configurations of the same family. Refit only the retained candidates on each of the same two additional 80/20 partitions used in the previous study. Use the same accelerated Caruana rule on the three validation partitions, weighting each partition equally. Only the retained trials can receive weight. Preserve original trial order, the maximum of 50 candidates and the selection length of the unfiltered vote, namely the smaller of 15 and the number of completed search trials. Repeated selections of the same model are permitted. Refit each distinct final configuration once on the full outer training portion.

| Method | Question |
| --- | --- |
| top3 and top8 | Does the balance between search and repeated validation change with a shorter or longer list? |
| vote5 | Can we retain complementary candidates by ranking the first holdout's accelerated vote weights from largest to smallest, breaking ties by individual loss and then trial position? Fill any open places using the same ordering for zero weights. Charge the first vote as well. |
| screen5 | What does the five-candidate restriction do on its own? Use exactly the top5 shortlist, then apply Caruana on the original holdout alone. |

All new methods use the same search prefixes and receive no extra feedback during search. They differ in which candidates are eligible for the vote, which predictions are collected after search, and how much training time this leaves available.

## Time accounting and outcomes

Use exactly 15 completed trials per case for the fixed-trial comparison. For matched time, target the sum of the six measured native 15-trial stack fit times for each dataset. Reuse the previous scheduler and record complete measured prefixes from three trials up to the available library length. Use the previous search and full refit clocks for those exact configurations. Measure new screening and selection work, both extra partitions' preparation and each requested pair of fits including validation. Share measurements across identical work in different probes. Charge each procedure for all of its own work even on cache hits. Keep test prediction, scoring, evidence storage and unused probes outside the budget. Recheck overlapping internal predictions against the earlier cache. Compare the cost of the same extra fits against the archived measurements wherever the original clock permits a like-for-like comparison. There is no guarantee for a single fit. Require at most 5% spread on each dataset and at most 2% pooled, computed as the larger divided by the smaller total minus one. Publish all rows and flag any misses.

Average the six test scores per dataset. Use a practical margin of 0.001 ROC AUC or 1% of the comparator's multiclass log loss or regression RMSE. Report wins, ties and losses for each new method against every other method. The ten primary comparisons are top5 against the best single, original Caruana, accelerated Caruana, native stacking and validation repeated on every candidate, each under both budgets. Use the earlier two-sided signed-rank procedure on improvements in practical margin units with Holm adjustment over those ten tests. Use 10,000 stratified bootstrap draws of whole datasets with seed 2026 for 95% net win intervals. Claim directional improvement only with a positive lower bound, adjusted p below 0.05 and complete qualifying coverage. Other comparisons are descriptive. A tie count or nonsignificant test cannot establish equivalence.

Report the cost of validation, final model count, trial count, per-metric outcomes and seed sensitivity. Inspect how often top5 excluded a candidate that had received weight in the unrestricted repeated vote, and how often that coincided with practical losses. Preserve a clear distinction between diagnosis after scoring and the data available to the decision rule.
