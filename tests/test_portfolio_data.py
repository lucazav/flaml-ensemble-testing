import pandas as pd
import pytest

from benchmarks.portfolio_data import audit_sources, grid


def test_rejects_related_sources():
    reserved = [
        {
            "task_id": 1,
            "dataset_id": 2,
            "data_sha256": "reserved-data",
            "origin": "example/source",
            "name": "Original Source",
            "aliases": ["old benchmark name"],
            "features_frame": pd.DataFrame({"subject": [1, 1, 2], "measure": [2, 2, 7]}),
        }
    ]
    cases = [
        {"task_id": 1},
        {"dataset_id": 2},
        {"data_sha256": "reserved-data"},
        {"origin": "Example/Source"},
        {"name": "old_benchmark-name"},
        {"features_frame": pd.DataFrame({"Measure": [7, 2, 2], "Added": [0, 0, 1], "Subject": [2, 1, 1]})},
        {"origin": None},
        {"features_frame": pd.DataFrame({"measure": [7, 7, 2], "added": [0, 0, 1], "subject": [2, 2, 1]})},
    ]
    records = [
        {
            "task_id": i + 10,
            "dataset_id": i + 20,
            "name": f"candidate {i}",
            "origin": f"verified/candidate-{i}",
            **overrides,
        }
        for i, overrides in enumerate(cases)
    ]
    result = audit_sources(records, reserved)
    assert [row["decision"] for row in result] == ["excluded"] * 6 + ["quarantined", "accepted"]
    assert len({row["reason"] for row in result[:-1]}) == 7


@pytest.mark.parametrize("kind", ["binary", "multiclass", "regression"])
def test_grid_is_complete(kind):
    points = grid(kind)
    assert len(points) == len(set(points)) == 24
    assert [point.learner for point in points] == ["rf", "extra_tree", "lgbm"] * 8
    for family in ("rf", "extra_tree", "lgbm"):
        configs = [point.config for point in points if point.learner == family]
        for count in (4, 12, 32, 64):
            profiles = [config for config in configs if config["n_estimators"] == count]
            assert len(profiles) == 2
            if family == "lgbm":
                assert {profile["num_leaves"] for profile in profiles} == {8, 32}
                assert {profile["min_child_samples"] for profile in profiles} == {8, 20}
            else:
                assert {profile["max_features"] for profile in profiles} == {0.6, 1.0}
                assert {profile["max_leaves"] for profile in profiles} == {8, 32}
                if kind == "regression":
                    assert all("criterion" not in profile for profile in profiles)
                else:
                    assert all(profile["criterion"] == "gini" for profile in profiles)
