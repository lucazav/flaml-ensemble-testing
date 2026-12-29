# Exploratory 1.5× budget

The [prespecified study](VALIDATION_PROTOCOL.md) finished before this supplement was designed. At 1× only two of nine tasks met the three-way 5% timing threshold. Native stacking ran out of time even at the nine-trial minimum. The 2× and 4× comparisons met the threshold on all tasks. This raises a practical question. At the arithmetic midpoint of 1× and 2×, do the procedures complete in comparable times, and how do their scores rank?

Run a single additional level at **1.5×** on all nine tasks, with the original 30 fold and seed combinations and independent fresh fits for all methods. Set each allowance to 1.5 times the frozen base with no tuning to individual overruns. Assign 481.5 seconds per method in total. Keep the same controller, four workers, trial limits, learners, validation rule and metrics. Check the original 5% per-task and 2% aggregate tolerances and keep every result even if the tolerances are missed. Make no further adjustments based on these results.

Report the 810 additional fits separately. This post hoc diagnostic reuses the same test partitions. It does not change the primary 2× comparison, the three-level tables or any fit from the original study.
