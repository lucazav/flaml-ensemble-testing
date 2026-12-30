import json

import pytest

from benchmarks.cost_portfolio_build import (
    ARTIFACT,
    COST,
    COST_LIMIT,
    DEVELOPMENT_REPORT,
    INCUMBENT_ARTIFACT,
    PREFIX_SIZE,
    RANK,
    _pareto_frontier,
    _select,
    main,
    verify_artifact,
)
from flaml_portfolio import load_portfolio
from flaml_portfolio.portfolio import LEARNERS, PORTFOLIO_SIZE


def test_cost_cap_ties_fallback_and_frontier():
    cheapest = {RANK: 6.0, COST: 0.3, "point_ids": ["a"]}
    selected = {RANK: 2.0, COST: 0.5, "point_ids": ["b"]}
    tied = {**selected, "point_ids": ["c"]}
    at_cap = {RANK: 2.0, COST: COST_LIMIT, "point_ids": ["d"]}
    above_cap = {RANK: 1.0, COST: 0.61, "point_ids": ["e"]}
    dominated = {RANK: 3.0, COST: 0.5, "point_ids": ["f"]}
    candidates = [tied, at_cap, above_cap, dominated, cheapest, selected]

    assert _select(candidates) == (selected, 5)
    assert _select([at_cap, above_cap]) == (at_cap, 1)
    assert _select([above_cap, {RANK: 0.5, COST: 0.62, "point_ids": ["g"]}]) == (above_cap, 0)
    assert _pareto_frontier(candidates) == [cheapest, selected, tied, above_cap]


def test_frozen_development_replays_and_keeps_v1_tail_priority(tmp_path):
    artifact_path = tmp_path / "cost-v1.json"
    report_path = tmp_path / "development.json"
    main(["--build", "--artifact", str(artifact_path), "--report", str(report_path)])
    assert artifact_path.read_bytes() == ARTIFACT.read_bytes()
    assert report_path.read_bytes() == DEVELOPMENT_REPORT.read_bytes()

    portfolio = load_portfolio(artifact_path)
    v1 = load_portfolio(INCUMBENT_ARTIFACT)
    report = json.loads(report_path.read_bytes())
    assert report["provenance"]["incumbent_portfolio_sha256"] == v1.sha256
    assert report["provenance"]["trials"] == 1080
    assert report["provenance"]["datasets"] == 15
    expected = {
        "binary": ([4, 4, 12], 7.4, 6.2, 0.2621433954, 8.0),
        "multiclass": ([4, 12, 12], 8.0, 6.2, 0.5637484217, 8.6),
        "regression": ([4, 12, 4], 6.6, 7.0, 0.5282718898, 11.4),
    }
    for kind, sequence in portfolio.by_kind.items():
        trees, rank, v1_rank, ratio, held_out_rank = expected[kind]
        design = report["by_kind"][kind]
        assert len(set(sequence)) == PORTFOLIO_SIZE
        prefix = sequence[:PREFIX_SIZE]
        assert [point.config["n_estimators"] for point in prefix] == trees
        assert [point.id for point in prefix] == design["selected"]["point_ids"]
        assert design["eligible_triplets"] == design["grid_triplets"] == 64
        assert design["selected"][RANK] == rank
        assert design["selected"][COST] == pytest.approx(ratio)
        assert design["incumbent"][RANK] == v1_rank
        assert design["incumbent"][COST] == 1.0
        assert design["leave_one_development_dataset_out"][RANK] == held_out_rank
        assert len(design["selected"]["by_task"]) == len(design["incumbent"]["by_task"]) == 5
        assert [point.learner for point in sequence] == list(LEARNERS) * 5
        old_order = (*v1.by_kind[kind][PREFIX_SIZE:], *v1.by_kind[kind][:PREFIX_SIZE])
        for learner in LEARNERS:
            expected_tail = [point for point in old_order if point.learner == learner and point not in prefix]
            actual_tail = [point for point in sequence[PREFIX_SIZE:] if point.learner == learner]
            assert actual_tail == expected_tail[:4]


def test_verify_rejects_artifact_or_report_that_differ_from_replay(tmp_path):
    with pytest.raises(ValueError, match="Cost portfolio differs"):
        verify_artifact(INCUMBENT_ARTIFACT)

    report = json.loads(DEVELOPMENT_REPORT.read_bytes())
    report["by_kind"]["binary"]["selected"][COST] = 0.0
    report_path = tmp_path / "development.json"
    report_path.write_text(json.dumps(report), encoding="utf-8")
    with pytest.raises(ValueError, match="development report differs"):
        verify_artifact(report_path=report_path)
