import json

import numpy as np
import pytest

from benchmarks.portfolio_build import _checked_trial, learn_order
from flaml_portfolio.portfolio import Point


def test_complementary_rank():
    points = tuple(
        Point.from_dict(learner, {"n_estimators": trees})
        for learner, trees in (("rf", 4), ("rf", 12), ("extra_tree", 4), ("extra_tree", 12), ("lgbm", 4))
    )
    losses = np.array([[0, 5, 1, 6, 7], [5, 0, 6, 1, 7]], dtype=float)
    costs = np.tile([1, 2, 1, 2, 1], (2, 1))
    expected = (points[0], points[3], points[4])
    assert learn_order(losses, costs, points, size=3) == expected

    columns = [4, 2, 3, 0, 1]
    assert (
        learn_order(losses[:, columns], costs[:, columns], [points[i] for i in columns], size=3) == expected
    )


def test_trial_checks_exact_request_and_preserves_effective_config():
    point = Point.from_dict("rf", {"n_estimators": 4, "max_features": 0.6})
    trial = {
        "trial_id": 0,
        "learner": "rf",
        "phase": "portfolio",
        "queue_position": 0,
        "requested": point.config,
        "dispatched": {"n_estimators": 4, "max_features": 0.5999999999999999},
        "effective": {"n_estimators": 3, "max_features": 0.5999999999999999},
        "valid": True,
        "loss": 0.25,
        "seconds": 0.5,
    }
    row = _checked_trial(trial, point, 0)
    assert row["requested_id"] == point.id
    assert row["effective_id"] != point.id
    assert json.loads(row["effective"]) == trial["effective"]
    assert row["loss"] == 0.25

    invalid = _checked_trial({**trial, "loss": np.inf}, point, 0)
    assert not invalid["valid"] and invalid["loss"] is None
    with pytest.raises(ValueError, match="dispatch"):
        _checked_trial({**trial, "dispatched": {**trial["dispatched"], "max_features": 0.5}}, point, 0)
    with pytest.raises(ValueError, match="request"):
        _checked_trial({**trial, "requested": trial["dispatched"]}, point, 0)
