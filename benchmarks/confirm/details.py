"""Generate a human-readable source and score register from the final tables."""

import csv

from .panel import LOCK, OUT, read

LABELS = {"fast": "Accelerated vote", "stack": "Native stack", "scaled": "Scaled stack"}
ORIGINS = {"uci": "UCI", "openml": "OpenML", "rdata": "Rdatasets"}


def register():
    manifest = read(LOCK)["manifest"]
    with (OUT / "datasets.csv").open(newline="", encoding="utf-8") as handle:
        pairs = {(r["key"], r["regime"], r["arm"], r["comparator"]): r for r in csv.DictReader(handle)}
    lines = [
        "# What was predicted and how each method performed",
        "",
        "[Study findings](REPORT.md) · [Interactive comparison](explore.html) · [Full source manifest](frozen.json)",
        "",
        "Each entry links to the source documentation. The number of rows refers to the table after the stated filters. The overlap count covers all ten partitions and counts held-out rows whose predictor values also occur in their training partition. Only folds 0 and 5 entered the experiment.",
        "",
        "Each score is a mean over six fits. The first score column uses 15 trials per fit. The second uses the measured time allocation. Seconds are summed over the six fits. The warning columns count convergence warnings. Times in this register include all allocations, even if a pair missed the 5% tolerance.",
        "",
    ]
    for kind, heading, metric in (
        ("multiclass", "Multiclass classification", "log loss, lower is better"),
        ("binary", "Binary classification", "ROC AUC, higher is better"),
    ):
        lines.extend([f"## {heading}", "", f"Scores show {metric}.", ""])
        for key, m in sorted(manifest.items()):
            if m["kind"] != kind:
                continue
            group = ORIGINS[m["group"]]
            source = (
                "published folds" if m["split_source"] == "official" else "stratified folds with seed 701"
            )
            lines.extend(
                [
                    f"### {key} · [{m['name']}]({m['url']})",
                    "",
                    f"{group} · {m['rows']:,} rows · {m['features']} predictors · {m['classes']} classes · {m['min_class_count']:,} rows in the smallest class",
                    "",
                    m["notes"],
                    "",
                    f"The target column is `{m['target']}`. We used {source}. The overlap count was {m['test_rows_with_train_match']:,}.",
                    "",
                    "| Method | Score at 15 trials | Score at matched budget | Seconds at 15 trials | Seconds at time budget | Mean trials at time budget | Warnings at 15 trials | Warnings at time budget |",
                    "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
                ]
            )
            for arm, label in LABELS.items():
                side = "arm" if arm == "fast" else "comparator"
                comparator = "scaled" if arm == "scaled" else "stack"
                fixed, timed = (pairs[key, regime, "fast", comparator] for regime in ("trials", "time"))
                lines.append(
                    f"| {label} | {float(fixed[side + '_score']):.5f} | {float(timed[side + '_score']):.5f} | "
                    f"{float(fixed[side + '_seconds_sum']):.3f} | {float(timed[side + '_seconds_sum']):.3f} | "
                    f"{float(timed[side + '_trials_mean']):.2f} | {fixed[side + '_warnings_sum']} | {timed[side + '_warnings_sum']} |"
                )
            lines.append("")
            for left, right in (("fast", "stack"), ("fast", "scaled"), ("scaled", "stack")):
                point = pairs[key, "time", left, right]
                if point["matched_time"] != "True":
                    lines.extend(
                        [
                            f"**Timing miss** for {LABELS[left]} against {LABELS[right]} ({float(point['time_spread']):.1%}).",
                            "",
                        ]
                    )
    (OUT / "DETAILS.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    register()
