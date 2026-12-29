from collections import Counter

import numpy as np
import pytest

from flaml_ensemble.selection import select_ensemble


def reference_selection(predictions, metric, *, maximize, iterations, classification):
    """Rebuild each hypothetical ensemble from its complete member list."""
    direction = 1 if maximize else -1
    scores = [metric(prediction) for prediction in predictions]
    ranked = sorted(range(len(scores)), key=lambda index: (-direction * scores[index], index))
    best_individual = scores[ranked[0]]
    seed_options = [
        index
        for index in ranked
        if direction * (best_individual - scores[index]) <= 0.05 * abs(best_individual)
    ]
    seed_size = min(5, max(1, iterations // 2), len(seed_options))
    trajectory = seed_options[:seed_size]

    def prefix_score(members):
        averaged = np.mean(predictions[members], axis=0)
        if classification:
            averaged /= averaged.sum(axis=1, keepdims=True)
        return metric(averaged)

    scores_by_size = [prefix_score(trajectory)]
    while len(trajectory) < iterations:
        best_addition = max(ranked, key=lambda index: direction * prefix_score(trajectory + [index]))
        trajectory.append(best_addition)
        scores_by_size.append(prefix_score(trajectory))
    best_step = max(range(len(scores_by_size)), key=lambda index: direction * scores_by_size[index])
    return tuple(trajectory), seed_size + best_step, scores_by_size[best_step]


@pytest.mark.parametrize("classification", [False, True])
@pytest.mark.parametrize("maximize", [False, True])
def test_matches_independent_greedy_enumeration(classification, maximize):
    rng = np.random.default_rng(42)
    shape = (12, 8, 3) if classification else (12, 8)
    predictions = rng.integers(1, 10, size=shape)
    target = np.full(shape[1:], 0.5 if classification else 5.0)

    def metric(prediction):
        loss = np.square(prediction - target).mean()
        return -loss if maximize else loss

    options = {"maximize": maximize, "iterations": 10, "classification": classification}
    result = select_ensemble(predictions, metric, **options)
    trajectory, best_size, score = reference_selection(predictions, metric, **options)
    counts = Counter(trajectory[:best_size])
    assert result.trajectory == trajectory
    assert result.best_size == best_size
    assert result.score == pytest.approx(score)
    assert result.indices == tuple(counts)
    assert result.weights == pytest.approx([count / best_size for count in counts.values()])


@pytest.mark.parametrize(
    ("best", "edge", "outside", "maximize"),
    [
        (10, 9.5, 9.49, True),
        (-10, -10.5, -10.51, True),
        (0, 0, -0.01, True),
        (10, 10.5, 10.51, False),
        (-10, -9.5, -9.49, False),
        (0, 0, 0.01, False),
    ],
)
def test_initialization_includes_exact_signed_margin(best, edge, outside, maximize):
    result = select_ensemble([[outside], [edge], [best]], np.mean, maximize=maximize, iterations=6)
    assert result.trajectory[:2] == ((1, 2) if best == edge else (2, 1))
    assert 0 not in result.trajectory


@pytest.mark.parametrize(("iterations", "expected_size"), [(1, 1), (2, 1), (9, 4), (15, 5)])
def test_initialization_counts_against_total_budget(iterations, expected_size):
    predictions = np.ones((8, 1))
    result = select_ensemble(predictions, np.mean, maximize=True, iterations=iterations)
    assert result.best_size == expected_size
    assert result.trajectory == tuple(range(expected_size)) + (0,) * (iterations - expected_size)


def test_replacement_and_non_improving_steps_keep_earliest_best_prefix():
    def absolute_error(prediction):
        return np.abs(prediction).mean()

    result = select_ensemble([[-2], [3]], absolute_error, maximize=False, iterations=6)
    assert result.trajectory == (0, 1, 0, 1, 0, 0)
    assert result.best_size == 5
    assert result.indices == (0, 1)
    assert result.weights == (0.6, 0.4)
    assert result.score == 0


def test_ties_favor_individual_score_before_input_order():
    predictions = [[-3], [1], [1]]
    result = select_ensemble(predictions, lambda p: abs(p[0]), maximize=False, iterations=3)
    assert result.trajectory == (1, 1, 0)
    assert result.best_size == 3


def test_classification_normalizes_averages_row_by_row():
    predictions = np.array([[[0.9, 0.9], [0.5, 0.5]], [[0.3, 0.1], [0.4, 0.1]]])
    original = predictions.copy()
    result = select_ensemble(
        predictions, lambda p: p[:, 0].mean(), maximize=True, iterations=2, classification=True
    )
    assert result.trajectory == (0, 1)
    assert result.score == pytest.approx((1.2 / 2.2 + 0.9 / 1.5) / 2)
    np.testing.assert_array_equal(predictions, original)


def test_candidate_cap_and_invalid_candidates_preserve_input_indices():
    predictions = [[np.nan], [1.0], [3.0], [3.0], [2.0], [4.0]]

    def metric(prediction):
        return np.inf if prediction[0] == 4.0 else prediction[0]

    result = select_ensemble(predictions, metric, maximize=True, iterations=5, max_candidates=2)
    assert result.indices == (2, 3)
    assert result.trajectory == (2, 3, 2, 2, 2)
    assert result.best_size == 2


def test_nonfinite_addition_scores_do_not_discard_a_valid_prefix():
    result = select_ensemble(
        [[2], [1]], lambda p: np.nan if p[0] == 1.5 else p[0], maximize=True, iterations=2
    )
    assert result.trajectory == (0, 0)
    assert result.best_size == 1
    assert result.score == 2


def test_repeating_one_candidate_evaluates_every_position():
    result = select_ensemble([[0.1]], np.mean, maximize=False)
    assert result.indices == (0,)
    assert result.weights == (1.0,)
    assert result.trajectory == (0,) * 15
    # Floating-point addition can favor a longer prefix even for one member.
    assert result.best_size == 6
    assert result.score == pytest.approx(0.1)


@pytest.mark.parametrize("predictions", [[], [1, 2], np.empty((1, 0)), [[[1, 2]]]])
def test_rejects_malformed_regression_shapes(predictions):
    with pytest.raises(ValueError, match="nonempty shape"):
        select_ensemble(predictions, np.mean, maximize=True)


@pytest.mark.parametrize("predictions", [[[np.nan]], [[np.inf]], [[-np.inf]]])
def test_rejects_all_invalid_predictions(predictions):
    with pytest.raises(ValueError, match="no candidates"):
        select_ensemble(predictions, np.mean, maximize=True)


def test_rejects_all_invalid_probability_rows():
    with pytest.raises(ValueError, match="no candidates"):
        select_ensemble([[[0, 0]], [[0.5, -0.1]]], np.mean, maximize=True, classification=True)


@pytest.mark.parametrize("options", [{"iterations": 0}, {"iterations": 1.5}, {"max_candidates": 0}])
def test_rejects_invalid_limits(options):
    with pytest.raises(ValueError, match="positive integer"):
        select_ensemble([[0]], np.mean, maximize=True, **options)
