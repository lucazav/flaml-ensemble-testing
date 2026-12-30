"""Replay the frozen development observations to select a cheaper three-start prefix."""

import argparse
import hashlib
import json
from itertools import groupby, product
from operator import itemgetter
from pathlib import Path
from statistics import fmean, geometric_mean

import numpy as np
from scipy.stats import rankdata

from flaml_portfolio import load_portfolio
from flaml_portfolio.portfolio import KINDS, LEARNERS, PORTFOLIO_SIZE, Portfolio

from . import portfolio_run as shared
from .portfolio_build import ARTIFACT as INCUMBENT_ARTIFACT
from .portfolio_build import OFFLINE_DIR, _csv_rows, _verify_rows
from .portfolio_data import FOLDS, PORTFOLIO_DIR, ROOT, grid, load_manifest

ARTIFACT = PORTFOLIO_DIR / "cost-v1.json"
DEVELOPMENT_REPORT = ROOT / "results" / "cost_portfolio" / "development.json"
PREFIX_SIZE = len(LEARNERS)
MAX_TREES = 12
COST_LIMIT = 0.60
RANK = "mean_best_rank"
COST = "geomean_trial_seconds_ratio"


def _objectives(task_records):
    ratios = [record["trial_seconds_ratio"] for record in task_records]
    return {
        RANK: fmean(record["best_rank"] for record in task_records),
        COST: geometric_mean(ratios) if all(ratios) else 0.0,
    }


def _evaluate(columns, points, tasks, ranks, seconds, v1_seconds):
    task_records = []
    for task, row_ranks, row_seconds, baseline in zip(tasks, ranks, seconds, v1_seconds, strict=True):
        elapsed = float(row_seconds[list(columns)].sum())
        task_records.append(
            {
                "task_id": task["task_id"],
                "task_name": task["name"],
                "best_rank": float(row_ranks[list(columns)].min()),
                "summed_mean_trial_seconds": elapsed,
                "trial_seconds_ratio": elapsed / float(baseline),
            }
        )
    return {
        "point_ids": [points[column].id for column in columns],
        "n_estimators": [points[column].config["n_estimators"] for column in columns],
        **_objectives(task_records),
        "by_task": task_records,
    }


def _select(candidates):
    feasible = [candidate for candidate in candidates if candidate[COST] <= COST_LIMIT]
    if feasible:
        return min(feasible, key=itemgetter(RANK, COST, "point_ids")), len(feasible)
    return min(candidates, key=itemgetter(COST, RANK, "point_ids")), 0


def _pareto_frontier(candidates):
    frontier = []
    ordered = sorted(candidates, key=itemgetter(COST, RANK, "point_ids"))
    for _, tied_cost in groupby(ordered, key=itemgetter(COST)):
        at_cost = list(tied_cost)
        best_rank = at_cost[0][RANK]
        if not frontier or best_rank < frontier[-1][RANK]:
            frontier.extend(
                {key: value for key, value in candidate.items() if key != "by_task"}
                for candidate in at_cost
                if candidate[RANK] == best_rank
            )
    return frontier


def _leave_one_dataset_out(candidates, v1, selected):
    held_out = []
    for index, v1_task in enumerate(v1["by_task"]):
        options = [
            {
                **_objectives(candidate["by_task"][:index] + candidate["by_task"][index + 1 :]),
                "point_ids": candidate["point_ids"],
                "held_out": candidate["by_task"][index],
            }
            for candidate in candidates
        ]
        choice, feasible = _select(options)
        held_out.append(
            {
                **choice["held_out"],
                "v1_best_rank": v1_task["best_rank"],
                "v1_summed_mean_trial_seconds": v1_task["summed_mean_trial_seconds"],
                "selected_point_ids": choice["point_ids"],
                "matches_full_selection": choice["point_ids"] == selected["point_ids"],
                "training_mean_best_rank": choice[RANK],
                "training_geomean_trial_seconds_ratio": choice[COST],
                "training_triplets_within_cost_limit": feasible,
                "training_used_cheapest_fallback": feasible == 0,
            }
        )
    return {
        **_objectives(held_out),
        "v1_mean_best_rank": v1[RANK],
        "by_task": held_out,
    }


def _complete_sequence(prefix, v1, points):
    # Keep the existing tail first, then recover any missing slots from the old prefix.
    used = set(prefix)
    tail_by_learner = {learner: [] for learner in LEARNERS}
    slots_per_learner = PORTFOLIO_SIZE // PREFIX_SIZE - 1
    for point in (*v1[PREFIX_SIZE:], *v1[:PREFIX_SIZE], *points):
        tail = tail_by_learner[point.learner]
        if point not in used and len(tail) < slots_per_learner:
            tail.append(point)
            used.add(point)
    tail = tuple(point for cycle in zip(*tail_by_learner.values(), strict=True) for point in cycle)
    if len(prefix) + len(tail) != PORTFOLIO_SIZE:
        raise ValueError("Too few distinct points to complete the cost portfolio")
    return (*prefix, *tail)


def _kind_design(points, tasks, rows, incumbent):
    shape = (len(tasks), len(FOLDS), len(points))
    mean_losses = np.asarray([row["loss"] for row in rows], dtype=float).reshape(shape).mean(axis=1)
    seconds = np.asarray([row["seconds"] for row in rows], dtype=float).reshape(shape).mean(axis=1)
    eligible = np.isfinite(mean_losses).all(axis=0)
    ranks = rankdata(mean_losses, axis=1, method="average", nan_policy="omit")
    point_columns = {point.id: column for column, point in enumerate(points)}
    v1_columns = tuple(point_columns[point.id] for point in incumbent[:PREFIX_SIZE])
    v1_seconds = seconds[:, v1_columns].sum(axis=1)
    if not eligible[list(v1_columns)].all() or (v1_seconds <= 0).any():
        raise ValueError(
            "The v1 prefix requires valid losses and a positive total elapsed time on every task"
        )

    short_by_learner = [
        [
            column
            for column, point in enumerate(points)
            if point.learner == learner and point.config["n_estimators"] <= MAX_TREES
        ]
        for learner in LEARNERS
    ]
    grid_triplets = list(product(*short_by_learner))
    candidates = [
        _evaluate(columns, points, tasks, ranks, seconds, v1_seconds)
        for columns in grid_triplets
        if eligible[list(columns)].all()
    ]
    if not candidates:
        raise ValueError("No eligible three-start prefix in the development grid")
    selected, feasible = _select(candidates)
    v1 = _evaluate(v1_columns, points, tasks, ranks, seconds, v1_seconds)
    prefix = tuple(points[point_columns[point_id]] for point_id in selected["point_ids"])
    return _complete_sequence(prefix, incumbent, points), {
        "grid_triplets": len(grid_triplets),
        "eligible_triplets": len(candidates),
        "ineligible_point_ids": [
            point.id for point, valid in zip(points, eligible, strict=True) if not valid
        ],
        "triplets_within_cost_limit": feasible,
        "used_cheapest_fallback": feasible == 0,
        "selected": selected,
        "incumbent": v1,
        "pareto_frontier": _pareto_frontier(candidates),
        "leave_one_development_dataset_out": _leave_one_dataset_out(candidates, v1, selected),
    }


def build_cost_portfolio():
    """Recreate the cost portfolio and its audit from checked development rows only."""
    incumbent = load_portfolio(INCUMBENT_ARTIFACT)
    verified = shared._verify_main_artifact(incumbent)
    manifest = load_manifest()
    scores = (OFFLINE_DIR / "scores.csv").read_bytes()
    if hashlib.sha256(scores).hexdigest() != verified["scores_sha256"]:
        raise ValueError("Offline scores differ from the verified v1 inputs")
    rows = _csv_rows(scores)
    grids = {kind: grid(kind) for kind in KINDS}
    _verify_rows(rows, manifest, grids)

    builder_sha256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    evidence = {
        "builder_sha256": builder_sha256,
        "source_manifest_sha256": incumbent.source_manifest_sha256,
        "grid_sha256": incumbent.grid_sha256,
        "offline_manifest_sha256": verified["manifest_sha256"],
        "offline_scores_sha256": verified["scores_sha256"],
        "incumbent_portfolio_sha256": incumbent.sha256,
        "trials": len(rows),
        "failed_trials": sum(not row["valid"] for row in rows),
        "datasets": len(manifest["tasks"]),
        "folds": list(FOLDS),
        "seed": incumbent.seed,
    }
    sequences, decisions = {}, {}
    for kind, points in grids.items():
        tasks = sorted(
            (task for task in manifest["tasks"] if task["kind"] == kind), key=itemgetter("task_id")
        )
        kind_rows = [row for row in rows if row["kind"] == kind]
        sequences[kind], decisions[kind] = _kind_design(points, tasks, kind_rows, incumbent.by_kind[kind])
    portfolio = Portfolio.build(
        by_kind=sequences,
        source_manifest_sha256=incumbent.source_manifest_sha256,
        grid_sha256=incumbent.grid_sha256,
        builder_revision=f"sha256:{builder_sha256}",
        seed=incumbent.seed,
    )
    development = {
        "schema_version": 1,
        "portfolio_sha256": portfolio.sha256,
        "provenance": evidence,
        "design": {
            "learner_order": list(LEARNERS),
            "max_trees_per_start": MAX_TREES,
            "cost_ratio_limit": COST_LIMIT,
            "cost_limit_rationale": (
                "The 0.60 limit was set before selecting the new prefixes and running the paired comparison. "
                "It targets at least a 40% cut in development prefix trial time given the overhead seen "
                "in the previous v1 benchmark."
            ),
            "eligibility": "One grid point per family, each with valid observations on all development folds.",
            "quality": (
                "Average validation loss over the three folds for each point and rank all valid fold-complete "
                "grid points within each dataset, averaging tied ranks. Take the best rank among the three "
                "starts on each dataset and average over datasets of the problem type. Lower is better."
            ),
            "cost": (
                "Sum the fold-mean elapsed trial times of the three starts on each dataset, divide by the "
                "same sum for the v1 prefix, then take the geometric mean of these dataset ratios. These "
                "trial times come from fitting individual points in the grid and proxy the prefix time."
            ),
            "selection": (
                "Minimize mean best rank among triplets at or below the cost limit, breaking ties by lower "
                "cost then by canonical point IDs in learner order. If no triplet meets the limit, minimize "
                "cost, then mean best rank, then canonical IDs."
            ),
            "leave_one_development_dataset_out": (
                "Apply the same selection rule with one dataset omitted from the quality and cost "
                "objectives, then assess that selection on the omitted dataset. The frozen eligibility "
                "screen is shared with the full fit. This is a development sensitivity diagnostic."
            ),
            "untested_tail": (
                "For positions 4 through 15, retain the earliest unused v1 tail points per family in their "
                "original family order. Fill shortages from the v1 prefix and then from the grid."
            ),
        },
        "by_kind": decisions,
    }
    return portfolio, development


def verify_artifact(artifact_path=ARTIFACT, *, report_path=DEVELOPMENT_REPORT):
    """Verify the cost portfolio and development report, returning their provenance."""
    actual = load_portfolio(artifact_path)
    expected, development = build_cost_portfolio()
    if actual.sha256 != expected.sha256:
        raise ValueError("Cost portfolio differs from the checked development replay")
    report_bytes = Path(report_path).read_bytes()
    if json.loads(report_bytes) != development:
        raise ValueError("Cost portfolio development report differs from the checked replay")
    return {
        **development["provenance"],
        "portfolio_sha256": actual.sha256,
        "development_report_sha256": hashlib.sha256(report_bytes).hexdigest(),
        "cost_ratio_limit": COST_LIMIT,
        "selected_by_kind": {
            kind: {key: value for key, value in result["selected"].items() if key != "by_task"}
            for kind, result in development["by_kind"].items()
        },
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact", type=Path, default=ARTIFACT)
    parser.add_argument("--report", type=Path, default=DEVELOPMENT_REPORT)
    parser.add_argument(
        "--build", action="store_true", help="Rewrite the portfolio and audit from saved trials"
    )
    args = parser.parse_args(argv)
    if args.build:
        portfolio, development = build_cost_portfolio()
        portfolio.save(args.artifact)
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(development, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    evidence = verify_artifact(args.artifact, report_path=args.report)
    print(
        f"Cost portfolio {evidence['portfolio_sha256']} from {evidence['trials']} verified trials", flush=True
    )


if __name__ == "__main__":
    main()
