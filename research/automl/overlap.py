"""Audit task IDs, names and shared predictor values in TabRepo and TabArena v0.1."""

import argparse
import csv
import re
import subprocess
from collections import Counter
from pathlib import Path
from time import sleep

import arff

from benchmarks import data
from research.automl.evidence import HERE, local_tasks

# ARFF source file ID, target, SHA-256. No target is used to match records.
SOURCES = {
    46910: (
        22125221,
        "SubscribeTermDeposit",
        "fe21d939814fea2e4dab62b0ec5d3599667ef2ab3b9e46419a3f8833e9aa9cb1",
    ),
    46913: (
        22125224,
        "DonatedBloodInMarch2007",
        "80945cb11b502743c86236bb60dce8ca5b6ec53732a2d3be59838eb3d3561488",
    ),
    46918: (
        22125229,
        "good_or_bad_customer",
        "6149f09b7aee6fb8573afa4abe24113656c4a18a0f15568a386ff703611e8d84",
    ),
    46923: (22125234, "price", "683a38a3d752c7fe7585e190342335e0025489d86707b7ddf948cd95c4d4abea"),
    46952: (22125263, "Biodegradable", "558eb643ae68638cc40aa3f0e869a5f665dd4afe18af5651c36afb89074096df"),
    46964: (
        22125275,
        "median_wine_quality",
        "84076cebcb9229a7ef1a9b37693c92ac80cb39d384725b6cbf18123c7932289f",
    ),
}
# Zero-based predictor positions after dropping the target in each version.
# The other three pairs have all predictors in the same order.
CREDIT = (1, 4, 7, 10, 12, 15, 17)
PROJECTIONS = {
    46910: ((0, 5, 12, 13, 14), (0, 5, 9, 10, 11)),
    46918: (CREDIT, CREDIT),
    46964: (range(11), range(11)),
}


def paper(cache, revision, digest):
    path = cache / f"{revision}.pdf"
    if not path.exists():
        sleep(3)
    raw = data._read_source(
        path, f"https://arxiv.org/pdf/{revision}", lambda b: data._verify_checksum(b, digest)
    )
    return subprocess.run(
        ["pdftotext", "-layout", "-", "-"], input=raw, stdout=subprocess.PIPE, check=True
    ).stdout.decode("utf-8")


def tables(cache):
    repo = paper(cache, "2311.02971v3", "4397bb35b580e1e4ef4463163c0f0d40317e395a270bb993c5d4cfc9d4148c2a")
    arena = paper(cache, "2506.16791v4", "8853fd1a1eb09ee7c25bf6f48a194a8e718103774d39af5bcc402b2c41a735e5")
    tasks = {}
    for number, width, count in [(4, 5, 105), (5, 5, 68), (6, 4, 27)]:
        body = repo.split(f"Table {number}:", 1)[1].split("Task ID", 2)[2].split("\n\n\n", 1)[0]
        before = len(tasks)
        for line in body.splitlines()[1:]:
            parts = line.split()
            if len(parts) % width:
                raise ValueError(f"Unexpected TabRepo row {line}")
            for i in range(0, len(parts), width):
                tasks[int(parts[i])] = parts[i + 1]
        if len(tasks) - before != count:
            raise ValueError(f"Check extraction of TabRepo Table {number}")
    body = arena.split("Table B.2: Datasets included", 1)[1].split("\f", 1)[0]
    # One long dataset name spans the lines above and below its IDs.
    entries = re.findall(r"(?m)^ +(\d{5}) +\((\d{6})\) +([^[]*?) *\[\d+", body)
    suite = {
        int(t): (int(d), name.strip() or "HR_Analytics_Job_Change_of_Data_Scientists")
        for d, t, name in entries
    }
    if len(suite) != 51 or len({d for d, _ in suite.values()}) != 51:
        raise ValueError("Check extraction of TabArena Table B.2")
    return tasks, suite


def normalize(value):
    if value is None:
        return None
    try:
        return float(value)
    except ValueError:
        return value.strip().casefold()


def records(raw, target, projection):
    parsed = arff.loads(raw.decode("utf-8"))
    names = [name for name, kind in parsed["attributes"]]
    if names.count(target) != 1:
        raise ValueError(f"Missing or ambiguous target {target}")
    columns = [i for i, name in enumerate(names) if name != target]
    if projection is not None:
        columns = [columns[i] for i in projection]
    return len(columns), Counter(tuple(normalize(row[i]) for i in columns) for row in parsed["data"])


def match(cache, local, dataset_id):
    file_id, target, digest = SOURCES[dataset_id]
    path = data.DEFAULT_CACHE / str(local["task_id"]) / "data.arff"
    original = data._read_source(
        path, local["data_url"], lambda b: data._verify_checksum(b, local["data_sha256"])
    )
    url = f"https://openml.org/data/v1/download/{file_id}/{local['name']}.arff"
    other = data._read_source(cache / f"{dataset_id}.arff", url, lambda b: data._verify_checksum(b, digest))
    left, right = PROJECTIONS.get(dataset_id, (None, None))
    n, a = records(original, local["target"], left)
    m, b = records(other, target, right)
    if n != m or a.total() != local["rows"]:
        raise ValueError(f"Unexpected shape for {dataset_id}")
    return n, a.total(), b.total(), (a & b).total()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path(".cache/automl-research"))
    parser.add_argument("--output", type=Path, default=HERE / "overlap.csv")
    args = parser.parse_args()
    repo, arena = tables(args.cache)
    local = {item["name"]: item for panel, item in local_tasks().values()}
    audited = set()
    rows = []
    for task, (dataset, name) in sorted(arena.items()):
        # TabRepo table names are truncated to 20 characters. Treat prefix matches as flags only.
        flags = [t for t, s in repo.items() if s.casefold() == name[:20].casefold()]
        item = local.get(name)
        values = ("", "", "", "")
        if item:
            values = match(args.cache, item, dataset)
            audited.add(dataset)
        rows.append(
            [task, dataset, name, " ".join(map(str, flags)), item["task_id"] if item else "", *values]
        )
    if audited != set(SOURCES):
        raise ValueError("Check the six expected TabArena comparisons")
    missing = [v["name"] for v in local.values() if v["task_id"] not in repo]
    print("Local task IDs in TabRepo", len(local) - len(missing), "of", len(local), "absent", missing)
    print("TabArena name flags against TabRepo", sum(bool(row[3]) for row in rows), "of", len(rows))
    print("TabArena names matching local data", len(audited))
    with args.output.open("w", encoding="utf-8", newline="") as out:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(
            [
                "arena_task",
                "arena_dataset",
                "name",
                "tabrepo_name_flag_task",
                "local_task",
                "predictors_compared",
                "local_rows",
                "arena_rows",
                "matched_rows",
            ]
        )
        writer.writerows(rows)


if __name__ == "__main__":
    main()
