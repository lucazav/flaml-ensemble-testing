import json
from collections import Counter

import numpy as np
import pytest

from flaml_ensemble._capture import Fold, ValidationMetric
from flaml_ensemble._cost import CostInfeasibleError, choose_cost
from flaml_ensemble.options import CostPolicy
from flaml_ensemble.selection import SelectionResult


def _scorer(name="rmse", target=(0.0, 0.0), classes=None):
    metric = ValidationMetric(name, classes, n_folds=1)
    metric.folds = [Fold(np.asarray(target), None, None)]
    return metric


def _base(trajectory, best_size=None):
    size = len(trajectory) if best_size is None else best_size
    counts = Counter(trajectory[:size])
    return SelectionResult(tuple(counts), tuple(n / size for n in counts.values()), 0.0, trajectory, size)


def _profiles(*rows):
    return [dict(zip(("latency_ms", "bytes", "refit_seconds"), row, strict=True)) for row in rows]


def test_cost_frontier_retains_tradeoffs_and_uses_inclusive_caps():
    predictions = np.repeat([[2.0], [-1.0], [3.0], [0.25]], 2, axis=1)
    profiles = _profiles((2.0, 5, 2.0), (1.0, 7, 3.0), (5.0, 40, 4.0), (2.0, 60, 1.0))
    kwargs = {
        "base": _base((0, 1, 1), best_size=2),
        "weights": [0.5, 0.5, 0.0, 0.0],
        "profiles": profiles,
        "groups": [0, 1, 2, 3],
    }

    weights, info = choose_cost(
        predictions,
        _scorer(),
        **kwargs,
        policy=CostPolicy(max_latency_ms=3, max_bytes=12, max_refit_seconds=5),
    )

    assert weights == pytest.approx([1 / 3, 2 / 3, 0, 0])
    chosen = info["chosen"]
    assert chosen["origins"] == [{"kind": "prefix", "size": 3}]
    assert chosen["score"] == pytest.approx(0.0, abs=1e-14)
    assert (chosen["latency_ms"], chosen["bytes"], chosen["refit_seconds"]) == (3, 12, 5)
    assert info["feasible"] and chosen["feasible"]
    assert [3] in [point["indices"] for point in info["frontier"]]
    assert [2] not in [point["indices"] for point in info["frontier"]]
    json.dumps(info, allow_nan=False)

    tighter = CostPolicy(max_latency_ms=np.nextafter(3.0, 0.0), max_bytes=12, max_refit_seconds=5)
    weights, info = choose_cost(predictions, _scorer(), **kwargs, policy=tighter)

    assert weights.tolist() == [0.0, 1.0, 0.0, 0.0]
    old_choice = next(point for point in info["alternatives"] if point["origins"] == chosen["origins"])
    assert old_choice["over_caps"] == ["latency_ms"]
    assert not old_choice["feasible"]


def test_zero_tolerance_uses_the_best_feasible_score_and_positive_tolerance_saves_cost():
    predictions = np.repeat([[0.125], [0.25], [0.25], [0.25]], 2, axis=1)
    kwargs = {
        "base": _base((0,)),
        "weights": [1.0, 0.0, 0.0, 0.0],
        "profiles": _profiles((3.0, 5, 1.0), (1.0, 8, 1.0), (1.0, 4, 2.0), (1.0, 4, 2.0)),
        "groups": [0, 1, 2, 3],
    }

    best, best_info = choose_cost(predictions, _scorer(), **kwargs, policy=CostPolicy())
    cheaper, chosen_info = choose_cost(
        predictions, _scorer(), **kwargs, policy=CostPolicy(score_tolerance=0.125)
    )
    restricted, restricted_info = choose_cost(
        predictions, _scorer(), **kwargs, policy=CostPolicy(max_latency_ms=1)
    )

    assert best.tolist() == [1.0, 0.0, 0.0, 0.0]
    assert cheaper.tolist() == restricted.tolist() == [0.0, 0.0, 1.0, 0.0]
    assert best_info["best_feasible_score"] == chosen_info["best_feasible_score"] == 0.125
    assert chosen_info["chosen"]["score"] == restricted_info["best_feasible_score"] == 0.25


def test_duplicate_effective_models_use_one_representative_and_score_its_predictions():
    predictions = np.repeat([[1.0], [-1.0], [2.0]], 2, axis=1)
    profiles = _profiles((1.0, 10, 4.0), (0.25, 1, 0.5), (2.0, 20, 6.0))

    weights, info = choose_cost(
        predictions,
        _scorer(),
        base=_base((1, 0)),
        weights=[0.25, 0.75, 0],
        profiles=profiles,
        groups=[0, 0, 2],
        policy=CostPolicy(max_latency_ms=1.0, max_bytes=10, max_refit_seconds=4.0),
    )

    assert weights.tolist() == [1.0, 0.0, 0.0]
    assert info["chosen"]["score"] == 1.0
    assert info["chosen"]["indices"] == [0]
    assert info["chosen"]["weights"] == [1.0]
    assert info["chosen"]["latency_ms"] == 1.0
    assert info["chosen"]["bytes"] == 10
    assert info["chosen"]["refit_seconds"] == 4.0
    assert info["chosen"]["origins"] == [
        {"kind": "singleton", "candidate": 0},
        {"kind": "singleton", "candidate": 1},
        {"kind": "prefix", "size": 1},
        {"kind": "prefix", "size": 2},
        {"kind": "final"},
    ]


def test_final_weights_are_considered_and_scored_as_deployed():
    predictions = np.repeat([[2.0], [-1.0]], 2, axis=1)
    weights, info = choose_cost(
        predictions,
        _scorer(),
        base=_base((1, 0)),
        weights=[1 / 3, 2 / 3],
        profiles=_profiles((1.0, 10, 2.0), (1.0, 12, 3.0)),
        groups=[0, 1],
        policy=CostPolicy(),
    )

    assert weights == pytest.approx([1 / 3, 2 / 3])
    assert info["chosen"]["origins"] == [{"kind": "final"}]
    assert info["chosen"]["indices"] == [1, 0]
    assert info["chosen"]["score"] == 0


def test_cost_tolerance_has_the_right_direction_for_maximized_metrics():
    labels = [0, 0, 1, 1]
    probabilities = np.eye(2)[[[0, 0, 1, 0], [0, 1, 1, 0]]] * 2
    kwargs = {
        "base": _base((0,)),
        "weights": [1.0, 0.0],
        "profiles": _profiles((3.0, 20, 2.0), (1.0, 10, 1.0)),
        "groups": [0, 1],
    }
    metric = _scorer("accuracy", labels, np.arange(2))

    best, _ = choose_cost(probabilities, metric, **kwargs, policy=CostPolicy())
    cheaper, info = choose_cost(probabilities, metric, **kwargs, policy=CostPolicy(score_tolerance=0.25))

    assert best.tolist() == [1.0, 0.0]
    assert cheaper.tolist() == [0.0, 1.0]
    assert info["best_feasible_score"] == 0.75
    assert info["chosen"]["score"] == 0.5


def test_conflicting_caps_raise_with_frontier_and_explain_each_limit():
    with pytest.raises(CostInfeasibleError, match="No valid vote satisfies the cost policy caps") as caught:
        choose_cost(
            [[0, 0], [1, 1]],
            _scorer(),
            base=_base((0,)),
            weights=[1.0, 0.0],
            profiles=_profiles((1.0, 20, 2.0), (2.0, 10, 1.0)),
            groups=[0, 1],
            policy=CostPolicy(max_latency_ms=1.0, max_bytes=10),
        )

    info = caught.value.diagnostics
    assert not info["feasible"]
    assert info["best_feasible_score"] is None
    assert info["chosen"] is None
    assert [point["over_caps"] for point in info["frontier"]] == [["bytes"], ["latency_ms"]]
    json.dumps(info, allow_nan=False)
