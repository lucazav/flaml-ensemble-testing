"""Count fixed-trial selection decisions and their paired outer-test outcomes."""

import argparse
import gzip
import json
import re
from collections import Counter
from itertools import product
from math import isfinite
from pathlib import Path

from ..study69.stats import METRICS, _effect, _write_csv
from . import CASES, OUT
from .stats import read_runs

CONTRASTS = (
    ("single_guard", "guard", "fast"),
    ("single_guard", "full", "stable"),
    ("optimization", "continuous", "fast"),
    ("optimization", "metric", "fast"),
    ("optimization", "regularized", "fast"),
    ("optimization", "repeat_reg", "repeated"),
    ("optimization", "stable", "repeated"),
    ("stability_veto", "stable", "repeat_reg"),
)
COMPARE_ARMS = frozenset(arm for _, left, right in CONTRASTS for arm in (left, right))
SCOPES = ("all", *METRICS)
FIXED_TRIALS = 15
TEST_TOLERANCE = 1e-12
DIGEST = re.compile(r"[0-9a-fA-F]{64}")
OUTCOMES = ("wins", "ties", "losses")
OUTCOME_BY_SIGN = {-1: "losses", 0: "ties", 1: "wins"}
COUNT_FIELDS = (
    "cases",
    "opportunity_cases",
    "decision_cases",
    "optimizer_attempts",
    "optimizer_failures",
    "identical_predictions",
    "changed_predictions",
    *(f"{kind}_{outcome}" for kind, outcome in product(("test", "practical"), OUTCOMES)),
)
FIELDS = ("scope", "mechanism", "arm", "comparator", *COUNT_FIELDS)


def read_plans(path):
    """Stream one timing plan per line from the unfiltered evidence archive."""
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            try:
                yield json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"Malformed timing plan in {path} at line {line_number}.") from error


def _fixed_runs(rows):
    fixed_runs = {}
    for row in rows:
        if row["regime"] != "trials" or row["arm"] not in COMPARE_ARMS:
            continue
        key, fold, seed, arm = (row[field] for field in ("key", "fold", "seed", "arm"))
        identifier = (key, fold, seed, arm)
        if identifier in fixed_runs:
            raise ValueError(f"Duplicate fixed-trial run for {identifier}.")
        if row["trials"] != FIXED_TRIALS or (fold, seed) not in CASES:
            raise ValueError(f"Unexpected trial count, fold or seed for {identifier}.")
        digest = row.get("predictions")
        if not isinstance(digest, str) or not DIGEST.fullmatch(digest):
            raise ValueError(f"Missing or invalid prediction SHA-256 for {identifier}.")
        score = row["score"]
        if not isfinite(score) or score < 0 or (row["metric"] == "roc_auc" and score > 1):
            raise ValueError(f"Invalid outer-test score for {identifier}.")
        fixed_runs[identifier] = row
    return fixed_runs


def _decision(mechanism, detail, reference):
    if mechanism == "single_guard":
        return True, detail["guard"]["applied"]
    if mechanism == "optimization":
        return True, detail["optimization"]["accepted"]
    opportunity = reference["optimization"]["accepted"]
    return opportunity, opportunity and not detail["stability"]["accepted"]


def _decision_counts(metric, mechanism, detail, reference, left, right):
    opportunity, decision = _decision(mechanism, detail, reference)
    optimization = detail.get("optimization")
    counts = Counter(
        cases=1,
        opportunity_cases=int(opportunity),
        decision_cases=int(decision),
        optimizer_attempts=int(optimization is not None),
        optimizer_failures=int(optimization is not None and optimization["status"] != "success"),
    )
    if decision:
        same = left["predictions"].lower() == right["predictions"].lower()
        counts["identical_predictions" if same else "changed_predictions"] += 1
        effect = _effect(metric, left["score"], right["score"])
        signed = effect["signed_improvement"]
        direction = int(signed > TEST_TOLERANCE) - int(signed < -TEST_TOLERANCE)
        counts[f"test_{OUTCOME_BY_SIGN[direction]}"] += 1
        counts[f"practical_{OUTCOME_BY_SIGN[effect['practical_sign']]}"] += 1
    return counts


def summarize(plans, runs):
    """Count events by comparison over paired cases and only score cases that triggered.

    The veto opportunity count contains cases where repeat_reg accepted the
    proposal. The other opportunity counts contain every paired case.
    Optimizer counts describe the left arm across all paired cases, regardless
    of whether the listed mechanism fired.
    """
    fixed_runs = _fixed_runs(runs)
    totals = {(scope, *contrast): Counter() for scope, contrast in product(SCOPES, CONTRASTS)}
    seen = set()
    for plan in plans:
        key, metric = plan["key"], plan["metric"]
        if metric not in METRICS:
            raise ValueError(f"Unexpected timing metric {metric!r} for {key}.")
        for record in plan["records"]:
            case = tuple(record["job"])
            if len(case) != 3 or case[0] != key or case[1:] not in CASES or case in seen:
                raise ValueError(f"Invalid or duplicate timing record for {case}.")
            seen.add(case)
            details, scores = {}, {}
            for arm in sorted(COMPARE_ARMS):
                try:
                    probe = record["probes"][arm][str(FIXED_TRIALS)]
                    score = fixed_runs[(*case, arm)]
                except KeyError as error:
                    raise ValueError(
                        f"Missing fixed-trial timing probe or run for {(*case, arm)}."
                    ) from error
                if score["metric"] != metric or probe["trials"] != FIXED_TRIALS:
                    raise ValueError(f"Timing and scoring metadata disagree for {(*case, arm)}.")
                details[arm], scores[arm] = probe["detail"], score
            for mechanism, arm, comparator in CONTRASTS:
                counts = _decision_counts(
                    metric, mechanism, details[arm], details[comparator], scores[arm], scores[comparator]
                )
                for scope in ("all", metric):
                    totals[scope, mechanism, arm, comparator].update(counts)
    if not seen:
        raise ValueError("No fixed-trial timing records were supplied.")
    if unpaired := sorted({identifier[:3] for identifier in fixed_runs} - seen):
        raise ValueError(f"Missing timing records for {len(unpaired)} scored cases, including {unpaired[0]}.")
    return [
        {
            "scope": scope,
            "mechanism": mechanism,
            "arm": arm,
            "comparator": comparator,
            **{field: counts[field] for field in COUNT_FIELDS},
        }
        for (scope, mechanism, arm, comparator), counts in totals.items()
    ]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plans", type=Path, default=OUT / "plans.jsonl.gz")
    parser.add_argument("--runs", type=Path, default=OUT / "runs.csv")
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args(argv)
    decisions = summarize(read_plans(args.plans), read_runs(args.runs))
    args.out.mkdir(exist_ok=True, parents=True)
    _write_csv(args.out / "decisions.csv", decisions, FIELDS)


if __name__ == "__main__":
    main()
