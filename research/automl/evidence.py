"""Reproduce the historical AMLB overlap and the local cost analysis with Python 3.10+."""

import argparse
import csv
import hashlib
import io
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean, median
from urllib.request import urlopen

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
REVISION = "43a87ff4c44f847f5c785ca1c8714c8e9ddfb7f0"
URL = f"https://raw.githubusercontent.com/PGijsbers/amlb-results/{REVISION}/data/amlb_all.csv"
SHA256 = "b248b83031189bd16aa558315c6666c1083418b40a2a083d81573952bb71c69f"
BUDGETS = ("1h8c_gp3", "4h8c_gp3")
SYSTEMS = {
    "flaml": "1.2.4",
    "AutoGluon_benchmark": "0.8.0",
    "H2OAutoML": "3.40.0.4",
    "lightautoml": "0.3.7.3",
    "autosklearn": "0.15.0",
}
BEST, REFIT = "AutoGluon_benchmark", "AutoGluon_hq"
VERSIONS = {**SYSTEMS, REFIT: "0.8.0"}
METRICS = {"roc_auc": "auc", "log_loss": "neg_logloss", "rmse": "neg_rmse"}
TOLERANCE = 1e-10


def local_tasks():
    tasks = {}
    for panel, filename in (("original", "manifest.json"), ("validation", "validation_panel.json")):
        manifest = json.loads((ROOT / "benchmarks" / filename).read_text(encoding="utf-8"))
        for item in manifest["tasks"]:
            task = item.get("source", item)
            key = f"openml.org/t/{task['task_id']}"
            if key in tasks:
                raise ValueError(f"Repeated task {key}")
            tasks[key] = (panel, task)
    return tasks


def task_scores(source, tasks):
    """Match the exact task ID, metric and fold numbers. AMLB orients all results upward."""
    if hashlib.sha256(source).hexdigest() != SHA256:
        raise ValueError("Unexpected AMLB snapshot")
    tasks = tasks.copy()
    metrics = {value: key for key, value in METRICS.items()}
    scores = defaultdict(dict)
    prediction = defaultdict(list)
    for row in csv.DictReader(io.StringIO(source.decode("utf-8"), newline="")):
        budget, task_id, system = row["constraint"], row["id"], row["framework"]
        if row["source"] != "2023Q2" or budget not in BUDGETS or system not in VERSIONS:
            continue
        if task_id not in tasks:
            tasks[task_id] = (
                "other",
                {
                    "task_id": int(task_id.split("/")[-1]),
                    "name": row["task"],
                    "metric": metrics[row["metric"]],
                },
            )
        _, task = tasks[task_id]
        if (
            row["metric"] != METRICS[task["metric"]]
            or row["task"] != task["name"]
            or row["version"] != VERSIONS[system]
        ):
            raise ValueError(f"Unexpected metadata for {task_id} and {system}")
        fold = int(row["fold"])
        block = scores[budget, task_id, system]
        if fold not in range(10) or fold in block:
            raise ValueError(f"Unexpected fold {fold} for {budget}, {task_id} and {system}")
        block[fold] = float(row["result"]) if row["result"] else math.nan
        if row["predict_duration"]:
            prediction[budget, task_id, system].append(float(row["predict_duration"]))

    if len(tasks) != 104:
        raise ValueError("Expected 104 AMLB tasks")
    for budget in BUDGETS:
        for task_id, (panel, task) in tasks.items():
            row = {
                "budget": budget,
                "panel": panel,
                "task_id": task["task_id"],
                "dataset": task["name"],
                "metric": task["metric"],
            }
            for system in VERSIONS:
                block = scores[budget, task_id, system]
                valid = [s for s in block.values() if math.isfinite(s)]
                if len(valid) < 10:
                    if panel != "other":
                        print(f"Excluded {budget} {task_id} {system} with {len(valid)}/10 scores")
                    row[system] = None
                else:
                    row[system] = mean(valid) if task["metric"] == "roc_auc" else -mean(valid)
            for system in (BEST, REFIT):
                durations = prediction[budget, task_id, system]
                row[system + "_seconds"] = mean(durations) if len(durations) == 10 else None
            yield row


def compare(rows):
    for budget in BUDGETS:
        subset = [r for r in rows if r["budget"] == budget and r["panel"] != "other"]
        complete = [r for r in subset if all(r[m] is not None for m in SYSTEMS)]
        print(f"\n{budget} ranks over {len(complete)} complete tasks. W/T/L vs FLAML over complete pairs.")
        for system in SYSTEMS:
            ranks, deltas = [], defaultdict(list)
            for row in subset:
                if row[system] is None or row["flaml"] is None:
                    continue
                sign = 1 if row["metric"] == "roc_auc" else -1
                gain = sign * (row[system] - row["flaml"])
                for key in ("all", row["panel"], row["metric"]):
                    deltas[key].append(gain)
                if all(row[m] is not None for m in SYSTEMS):
                    gaps = [sign * (row[m] - row[system]) for m in SYSTEMS if m != system]
                    ranks.append(
                        1 + sum(d > TOLERANCE for d in gaps) + 0.5 * sum(abs(d) <= TOLERANCE for d in gaps)
                    )
            print(system, "rank", round(mean(ranks), 3), "first", ranks.count(1))
            if system != "flaml":
                for label in ("all", "original", "validation", *METRICS):
                    v = deltas[label]
                    wins, losses = sum(d > TOLERANCE for d in v), sum(d < -TOLERANCE for d in v)
                    print(label, f"{wins}/{len(v) - wins - losses}/{losses}", end="  ")
                print()
        matched = [r for r in subset if r[BEST] is not None and r["flaml"] is not None]
        for metric in METRICS:
            pairs = [(r[BEST], r["flaml"]) for r in matched if r["metric"] == metric]
            if metric == "roc_auc":
                print("Median AUC gain", round(median(a - b for a, b in pairs), 7))
            else:
                print("Median reduction", metric, f"{median(1 - a / b for a, b in pairs):.2%}")
        for auc_margin, loss_margin in ((0.001, 0.01), (0.005, 0.05)):
            wins = losses = 0
            for row in matched:
                if row["metric"] == "roc_auc":
                    gain, margin = row[BEST] - row["flaml"], auc_margin
                else:
                    gain, margin = 1 - row[BEST] / row["flaml"], loss_margin
                wins += gain > margin
                losses += gain < -margin
            print(
                "AUC and loss margins",
                auc_margin,
                loss_margin,
                "W/T/L",
                wins,
                len(matched) - wins - losses,
                losses,
            )
        for panel in ("local", "other"):
            group = [
                r for r in rows if r["budget"] == budget and (r["panel"] == "other") == (panel == "other")
            ]
            for a, b in ((BEST, "flaml"), (REFIT, "flaml"), (BEST, REFIT)):
                pairs = [r for r in group if r[a] is not None and r[b] is not None]
                gains = [(r[a] - r[b]) * (1 if r["metric"] == "roc_auc" else -1) for r in pairs]
                print(
                    panel,
                    a,
                    "vs",
                    b,
                    "wins",
                    sum(x > TOLERANCE for x in gains),
                    "of",
                    len(pairs),
                    "ties",
                    sum(abs(x) <= TOLERANCE for x in gains),
                )
                if b == REFIT:
                    ratios = [r[a + "_seconds"] / r[b + "_seconds"] for r in pairs]
                    print("Median prediction time ratio", round(median(ratios), 2))


def costs():
    for path in ("multiseed/paired.csv", "validation/paired.csv", "validation/1.5x/paired.csv"):
        groups = defaultdict(list)
        with (ROOT / "results" / path).open(encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle):
                groups[row.get("level", "original"), row["metric"]].append(row)
        for (level, metric), rows in groups.items():
            total = sum(float(r["vote_seconds"]) for r in rows)
            print(level, metric, len(rows), end=" ")
            for key in ("selection_seconds", "extra_refit_seconds"):
                share = sum(float(r[key]) for r in rows) / total
                typical = median(float(r[key]) / float(r["vote_seconds"]) for r in rows)
                print(f"{key} pooled {share:.1%}, median {typical:.1%}", end=" ")
            print()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, help="Local copy of the pinned amlb_all.csv")
    parser.add_argument("--output", type=Path, default=HERE / "historical_scores.csv")
    args = parser.parse_args()
    if args.source:
        source = args.source.read_bytes()
    else:
        with urlopen(URL, timeout=60) as response:
            source = response.read()
    rows = list(task_scores(source, local_tasks()))
    compare(rows)
    costs()
    with args.output.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: f"{v:.12g}" if isinstance(v, float) else v for key, v in row.items()})


if __name__ == "__main__":
    main()
