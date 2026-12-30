"""Extend the frozen cost-v1 prefix using the checked development observations."""

import argparse
import hashlib
import json
from itertools import product
from operator import itemgetter
from pathlib import Path
from statistics import geometric_mean

import numpy as np
from scipy.stats import rankdata

from flaml_portfolio import load_portfolio
from flaml_portfolio.portfolio import KINDS, LEARNERS, PORTFOLIO_SIZE, Portfolio

from . import cost_portfolio_build as cost_v1_build
from .cost_portfolio_build import COST, MAX_TREES, RANK, _evaluate, _objectives
from .portfolio_build import OFFLINE_DIR, _csv_rows, _verify_rows
from .portfolio_data import FOLDS, PORTFOLIO_DIR, ROOT, grid, load_manifest

ARTIFACT = PORTFOLIO_DIR / "cost-six.json"
DEVELOPMENT_REPORT = ROOT / "results" / "expanded_portfolio" / "development.json"
CYCLE_SIZE = len(LEARNERS)
PREFIX_SIZE = 2 * CYCLE_SIZE
COST_LIMIT = 1.0
COST_VS_COST_V1 = "geomean_trial_seconds_ratio_to_cost_v1"
SECOND_TRIPLET = "second_triplet_point_ids"


def _select(candidates):
    feasible = [candidate for candidate in candidates if candidate[COST] <= COST_LIMIT]
    if feasible:
        return min(feasible, key=itemgetter(RANK, COST, SECOND_TRIPLET)), len(feasible)
    return min(candidates, key=itemgetter(COST, RANK, SECOND_TRIPLET)), 0


def _relative_to_cost_v1(result, cost_v1):
    by_task = []
    for task, baseline in zip(result["by_task"], cost_v1["by_task"], strict=True):
        ratio = task["summed_mean_trial_seconds"] / baseline["summed_mean_trial_seconds"]
        by_task.append({**task, "trial_seconds_ratio_to_cost_v1": ratio})
    return {
        **result,
        COST_VS_COST_V1: geometric_mean(task["trial_seconds_ratio_to_cost_v1"] for task in by_task),
        "by_task": by_task,
    }


def _leave_one_dataset_out(candidates, v1, cost_v1, selected):
    held_out = []
    for index, (v1_task, cost_v1_task) in enumerate(zip(v1["by_task"], cost_v1["by_task"], strict=True)):
        options = [
            {
                **_objectives(candidate["by_task"][:index] + candidate["by_task"][index + 1 :]),
                SECOND_TRIPLET: candidate[SECOND_TRIPLET],
                "held_out": candidate["by_task"][index],
            }
            for candidate in candidates
        ]
        choice, feasible = _select(options)
        held_out.append(
            {
                **choice["held_out"],
                "v1_best_rank": v1_task["best_rank"],
                "cost_v1_best_rank": cost_v1_task["best_rank"],
                "selected_second_triplet_point_ids": choice[SECOND_TRIPLET],
                "matches_full_selection": choice[SECOND_TRIPLET] == selected[SECOND_TRIPLET],
                "training_mean_best_rank": choice[RANK],
                "training_geomean_trial_seconds_ratio": choice[COST],
                "training_triplets_within_cost_limit": feasible,
                "training_used_cheapest_fallback": feasible == 0,
            }
        )
    return _relative_to_cost_v1(
        {
            **_objectives(held_out),
            "v1_mean_best_rank": v1[RANK],
            "cost_v1_mean_best_rank": cost_v1[RANK],
            "by_task": held_out,
        },
        cost_v1,
    )


def _complete_sequence(prefix, cost_v1, points):
    unused = [point for point in dict.fromkeys((*cost_v1[CYCLE_SIZE:], *points)) if point not in prefix]
    slots_per_learner = (PORTFOLIO_SIZE - PREFIX_SIZE) // CYCLE_SIZE
    tails = [
        [point for point in unused if point.learner == learner][:slots_per_learner] for learner in LEARNERS
    ]
    if any(len(tail) != slots_per_learner for tail in tails):
        raise ValueError("Too few distinct grid points to complete the six-start portfolio")
    return (*prefix, *(point for cycle in zip(*tails, strict=True) for point in cycle))


def _kind_design(points, tasks, rows, incumbent, cost_incumbent):
    shape = (len(tasks), len(FOLDS), len(points))
    mean_losses = np.asarray([row["loss"] for row in rows], dtype=float).reshape(shape).mean(axis=1)
    seconds = np.asarray([row["seconds"] for row in rows], dtype=float).reshape(shape).mean(axis=1)
    eligible = np.isfinite(mean_losses).all(axis=0)
    ranks = rankdata(mean_losses, axis=1, method="average", nan_policy="omit")
    point_columns = {point.id: column for column, point in enumerate(points)}
    original_prefix = cost_incumbent[:CYCLE_SIZE]
    prefix_columns = tuple(point_columns[point.id] for point in original_prefix)
    v1_columns = tuple(point_columns[point.id] for point in incumbent[:CYCLE_SIZE])
    v1_seconds = seconds[:, v1_columns].sum(axis=1)
    for baseline, columns in (("v1", v1_columns), ("cost-v1", prefix_columns)):
        if not eligible[list(columns)].all() or (seconds[:, columns].sum(axis=1) <= 0).any():
            raise ValueError(f"The {baseline} prefix requires valid losses and positive time on every task")
    v1 = _evaluate(v1_columns, points, tasks, ranks, seconds, v1_seconds)
    cost_v1 = _evaluate(prefix_columns, points, tasks, ranks, seconds, v1_seconds)

    short_by_learner = [
        [
            column
            for column, point in enumerate(points)
            if column not in prefix_columns
            and point.learner == learner
            and point.config["n_estimators"] <= MAX_TREES
        ]
        for learner in LEARNERS
    ]
    grid_triplets = list(product(*short_by_learner))
    candidates = []
    for triplet in grid_triplets:
        if eligible[list(triplet)].all():
            candidate = _evaluate((*prefix_columns, *triplet), points, tasks, ranks, seconds, v1_seconds)
            candidates.append({**candidate, SECOND_TRIPLET: candidate["point_ids"][CYCLE_SIZE:]})
    if not candidates:
        raise ValueError("No eligible second triplet in the development grid")
    selected, feasible = _select(candidates)
    prefix = (*original_prefix, *(points[point_columns[point_id]] for point_id in selected[SECOND_TRIPLET]))
    return _complete_sequence(prefix, cost_incumbent, points), {
        "grid_triplets": len(grid_triplets),
        "eligible_triplets": len(candidates),
        "ineligible_point_ids": [
            point.id for point, valid in zip(points, eligible, strict=True) if not valid
        ],
        "triplets_within_cost_limit": feasible,
        "used_cheapest_fallback": feasible == 0,
        "selected": _relative_to_cost_v1(selected, cost_v1),
        "incumbent": v1,
        "cost_v1": cost_v1,
        "leave_one_development_dataset_out": _leave_one_dataset_out(candidates, v1, cost_v1, selected),
    }


def build_expanded_portfolio():
    """Recreate the six-start portfolio and audit from the development rows."""
    verified = cost_v1_build.verify_artifact()
    incumbent = load_portfolio(cost_v1_build.INCUMBENT_ARTIFACT)
    cost_v1 = load_portfolio(cost_v1_build.ARTIFACT)
    scores = (OFFLINE_DIR / "scores.csv").read_bytes()
    if (incumbent.sha256, cost_v1.sha256, hashlib.sha256(scores).hexdigest()) != (
        verified["incumbent_portfolio_sha256"],
        verified["portfolio_sha256"],
        verified["offline_scores_sha256"],
    ):
        raise ValueError("The predecessor portfolios or offline observations differ from the checked replay")
    manifest = load_manifest()
    rows = _csv_rows(scores)
    grids = {kind: grid(kind) for kind in KINDS}
    _verify_rows(rows, manifest, grids)

    builder_sha256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    evidence = {
        "builder_sha256": builder_sha256,
        "source_manifest_sha256": incumbent.source_manifest_sha256,
        "grid_sha256": incumbent.grid_sha256,
        "offline_manifest_sha256": verified["offline_manifest_sha256"],
        "offline_scores_sha256": verified["offline_scores_sha256"],
        "incumbent_portfolio_sha256": incumbent.sha256,
        "cost_v1_portfolio_sha256": cost_v1.sha256,
        "cost_v1_development_report_sha256": verified["development_report_sha256"],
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
        sequences[kind], decisions[kind] = _kind_design(
            points, tasks, kind_rows, incumbent.by_kind[kind], cost_v1.by_kind[kind]
        )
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
            "prefix_size": PREFIX_SIZE,
            "max_trees_per_start": MAX_TREES,
            "cost_ratio_limit": COST_LIMIT,
            "cost_limit_rationale": (
                "The 1.0 ceiling retains the original v1 three-start trial-time budget on development "
                "datasets while supplying two full learner cycles."
            ),
            "eligibility": (
                "Keep the cost-v1 first triplet fixed. Enumerate one unused grid point per family "
                "with at most 12 trees and valid observations on all development folds."
            ),
            "quality": (
                "Average validation loss over the three folds for each point and rank all valid fold-complete "
                "grid points within each dataset, averaging tied ranks. Take the best rank among the six "
                "starts on each dataset and average over datasets of the problem type. Lower is better."
            ),
            "cost": (
                "Sum the fold-mean elapsed trial times of the six starts on each dataset, divide by the "
                "same sum for the v1 three-start prefix, then take the geometric mean of the dataset "
                "ratios. These grid trial times approximate the prefix time. Ratios relative to the "
                "cost-v1 three-start prefix use the same calculation."
            ),
            "selection": (
                "Minimize mean best rank among six-start prefixes within the v1 cost ceiling, "
                "breaking ties by lower cost then by canonical IDs of the second triplet in learner order. "
                "If no prefix meets the ceiling, minimize cost, then mean best rank, then those IDs."
            ),
            "leave_one_development_dataset_out": (
                "Omit one dataset from the extension's quality and cost objectives, then assess "
                "the selected extension on the omitted dataset. Keep the cost-v1 start and eligibility "
                "screen fixed at their full-development values."
            ),
            "untested_tail": (
                "For positions 7 through 15, retain the earliest unused cost-v1 tail points per "
                "family in their original family order. Fill shortages from the full grid."
            ),
        },
        "by_kind": decisions,
    }
    return portfolio, development


def verify_artifact(artifact_path=ARTIFACT, *, report_path=DEVELOPMENT_REPORT):
    """Verify the six-start artifact and development report, returning their provenance."""
    actual = load_portfolio(artifact_path)
    expected, development = build_expanded_portfolio()
    if actual.sha256 != expected.sha256:
        raise ValueError("Six-start portfolio differs from the checked development replay")
    report_bytes = Path(report_path).read_bytes()
    if json.loads(report_bytes) != development:
        raise ValueError("Six-start portfolio development report differs from the checked replay")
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
        "--build", action="store_true", help="Rewrite the portfolio and audit from saved development trials"
    )
    args = parser.parse_args(argv)
    if args.build:
        portfolio, development = build_expanded_portfolio()
        portfolio.save(args.artifact)
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(development, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    evidence = verify_artifact(args.artifact, report_path=args.report)
    print(
        f"Six-start portfolio {evidence['portfolio_sha256']} from {evidence['trials']} verified trials",
        flush=True,
    )


if __name__ == "__main__":
    main()
