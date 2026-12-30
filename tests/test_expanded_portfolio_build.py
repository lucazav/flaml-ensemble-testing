import json

import pytest

from benchmarks.cost_portfolio_build import ARTIFACT as COST_V1_ARTIFACT
from benchmarks.cost_portfolio_build import INCUMBENT_ARTIFACT
from benchmarks.expanded_portfolio_build import (
    ARTIFACT,
    COST,
    COST_LIMIT,
    COST_VS_COST_V1,
    CYCLE_SIZE,
    DEVELOPMENT_REPORT,
    MAX_TREES,
    PREFIX_SIZE,
    RANK,
    SECOND_TRIPLET,
    _select,
    main,
    verify_artifact,
)
from benchmarks.portfolio_data import grid
from flaml_portfolio import load_portfolio
from flaml_portfolio.portfolio import LEARNERS, PORTFOLIO_SIZE


def test_six_start_cost_ceiling_and_tie_breaks():
    cheapest = {RANK: 6.0, COST: 0.6, SECOND_TRIPLET: ["a"]}
    selected = {RANK: 2.0, COST: 0.8, SECOND_TRIPLET: ["b"]}
    tied = {**selected, SECOND_TRIPLET: ["c"]}
    at_cap = {RANK: 2.0, COST: COST_LIMIT, SECOND_TRIPLET: ["d"]}
    above_cap = {RANK: 1.0, COST: 1.01, SECOND_TRIPLET: ["e"]}
    faster_but_worse = {RANK: 2.0, COST: 1.005, SECOND_TRIPLET: ["f"]}

    assert _select([tied, at_cap, above_cap, cheapest, selected]) == (selected, 4)
    assert _select([at_cap, above_cap]) == (at_cap, 1)
    assert _select([above_cap, faster_but_worse]) == (faster_but_worse, 0)


def test_frozen_expansion_replays_and_keeps_cost_v1_prefix(tmp_path):
    artifact_path = tmp_path / "cost-six.json"
    report_path = tmp_path / "development.json"
    main(["--build", "--artifact", str(artifact_path), "--report", str(report_path)])
    assert artifact_path.read_bytes() == ARTIFACT.read_bytes()
    assert report_path.read_bytes() == DEVELOPMENT_REPORT.read_bytes()

    portfolio = load_portfolio(artifact_path)
    v1 = load_portfolio(INCUMBENT_ARTIFACT)
    cost_v1 = load_portfolio(COST_V1_ARTIFACT)
    report = json.loads(report_path.read_bytes())
    assert report["provenance"]["incumbent_portfolio_sha256"] == v1.sha256
    assert report["provenance"]["cost_v1_portfolio_sha256"] == cost_v1.sha256
    assert report["provenance"]["trials"] == 1080
    assert report["provenance"]["datasets"] == 15
    expected = {
        "binary": (18, 5.8, 0.6938785607, 7.2),
        "multiclass": (6, 7.6, 0.9363999550, 7.6),
        "regression": (3, 5.2, 0.9570816792, 6.4),
    }
    for kind, sequence in portfolio.by_kind.items():
        feasible, rank, ratio, held_out_rank = expected[kind]
        design = report["by_kind"][kind]
        selected = design["selected"]
        prefix = sequence[:PREFIX_SIZE]
        assert sequence[:CYCLE_SIZE] == cost_v1.by_kind[kind][:CYCLE_SIZE]
        assert len(set(sequence)) == PORTFOLIO_SIZE
        assert [point.learner for point in sequence] == list(LEARNERS) * 5
        assert set(prefix) <= set(grid(kind))
        assert all(point.config["n_estimators"] <= MAX_TREES for point in prefix)
        assert [point.id for point in prefix] == selected["point_ids"]
        assert [point.id for point in prefix[CYCLE_SIZE:]] == selected[SECOND_TRIPLET]
        assert design["eligible_triplets"] == design["grid_triplets"] == 27
        assert design["triplets_within_cost_limit"] == feasible
        assert not design["used_cheapest_fallback"]
        assert selected[RANK] == rank
        assert selected[COST] == pytest.approx(ratio)
        assert selected[COST_VS_COST_V1] == pytest.approx(ratio / design["cost_v1"][COST])
        assert design["leave_one_development_dataset_out"][RANK] == held_out_rank

        assert len(selected["by_task"]) == 5
        for task, v1_task, cost_v1_task in zip(
            selected["by_task"], design["incumbent"]["by_task"], design["cost_v1"]["by_task"], strict=True
        ):
            assert task["task_id"] == v1_task["task_id"] == cost_v1_task["task_id"]
            assert task["best_rank"] <= cost_v1_task["best_rank"]
            elapsed = task["summed_mean_trial_seconds"]
            assert task["trial_seconds_ratio"] == pytest.approx(
                elapsed / v1_task["summed_mean_trial_seconds"]
            )
            assert task["trial_seconds_ratio_to_cost_v1"] == pytest.approx(
                elapsed / cost_v1_task["summed_mean_trial_seconds"]
            )

        for learner in LEARNERS:
            expected_tail = [
                point
                for point in cost_v1.by_kind[kind][CYCLE_SIZE:]
                if point.learner == learner and point not in prefix
            ][:3]
            actual_tail = [point for point in sequence[PREFIX_SIZE:] if point.learner == learner]
            assert actual_tail == expected_tail


def test_verify_rejects_artifact_or_report_that_differs_from_replay(tmp_path):
    with pytest.raises(ValueError, match="Six-start portfolio differs"):
        verify_artifact(COST_V1_ARTIFACT)

    report = json.loads(DEVELOPMENT_REPORT.read_bytes())
    report["by_kind"]["binary"]["selected"][COST] = 0.0
    report_path = tmp_path / "development.json"
    report_path.write_text(json.dumps(report), encoding="utf-8")
    with pytest.raises(ValueError, match="development report differs"):
        verify_artifact(report_path=report_path)
