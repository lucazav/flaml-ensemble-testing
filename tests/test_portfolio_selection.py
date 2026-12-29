import numpy as np
import pytest

from flaml_ensemble._capture import Fold, ValidationMetric
from flaml_portfolio.selection import select_greedy


def enumerate_greedy(predictions, score, *, maximize, iterations, max_members, classification):
    """Score each complete hypothetical vote from scratch."""
    direction = 1 if maximize else -1

    def evaluate(members):
        averaged = predictions[list(members)].mean(axis=0)
        if classification:
            averaged /= averaged.sum(axis=1, keepdims=True)
        return direction * score(averaged)

    individual = {}
    for index, prediction in enumerate(predictions):
        if not np.isfinite(prediction).all():
            continue
        if classification and (np.any(prediction < 0) or np.any(prediction.sum(axis=1) == 0)):
            continue
        value = evaluate((index,))
        if np.isfinite(value):
            individual[index] = value
    if not individual:
        raise ValueError("no valid individual vote")

    def tied(value, best):
        return abs(value - best) <= 1e-15 + 1e-14 * abs(best)

    winner = min(individual, key=lambda index: (-individual[index], index))
    prefix = (winner,)
    scores = [individual[winner]]
    for _ in range(1, iterations):
        allowances = set(prefix) if len(set(prefix)) == max_members else individual
        alternatives = [(index, evaluate((*prefix, index))) for index in allowances]
        best = max((value for _, value in alternatives if np.isfinite(value)), default=-np.inf)
        tied_alternatives = [
            (index, value) for index, value in alternatives if np.isfinite(value) and tied(value, best)
        ]
        if tied_alternatives:
            index, value = min(
                tied_alternatives, key=lambda pair: (pair[0] not in prefix, -individual[pair[0]], pair[0])
            )
        else:
            index, value = winner, -np.inf
        prefix = (*prefix, index)
        scores.append(value)

    earliest = 0
    for position, value in enumerate(scores):
        if np.isfinite(value) and value > scores[earliest] and not tied(value, scores[earliest]):
            earliest = position
    return prefix, earliest + 1, direction * scores[earliest], direction * individual[winner]


def test_earliest_best_prefix():
    p = np.array([[0.0, 0.0], [3.0, 3.0]])
    s = select_greedy(
        p,
        lambda v: np.sqrt(np.mean((v - 1.0) ** 2)),
        maximize=False,
        iterations=4,
        max_members=2,
        classification=False,
    )
    assert s.trajectory == (0, 1, 0, 0)
    assert s.best_size == 3 and s.score == 0
    assert s.indices == (0, 1)
    np.testing.assert_allclose(s.weights, [2 / 3, 1 / 3])


@pytest.mark.parametrize("classification", [False, True])
@pytest.mark.parametrize("maximize", [False, True])
@pytest.mark.parametrize("max_members", [None, 1, 3])
def test_selector_contract(classification, maximize, max_members):
    rng = np.random.default_rng(42)
    shape = (12, 8, 3) if classification else (12, 8)
    predictions = rng.integers(1, 10, size=shape).astype(float)
    predictions[0] = np.nan
    predictions[1, 0] = 0
    predictions[3] = predictions[2]
    target = np.full(shape[1:], 0.5 if classification else 5.0)

    def score(prediction):
        loss = np.square(prediction - target).mean()
        return -loss if maximize else loss

    options = {
        "maximize": maximize,
        "iterations": 10,
        "max_members": max_members,
        "classification": classification,
    }
    expected, best_size, best_score, winner_score = enumerate_greedy(predictions, score, **options)
    result = select_greedy(predictions, score, **options)
    members = tuple(dict.fromkeys(expected[:best_size]))

    assert result.trajectory == expected
    assert result.best_size == best_size
    assert result.indices == members
    assert result.weights == pytest.approx(
        [expected[:best_size].count(index) / best_size for index in members]
    )
    assert result.score == pytest.approx(best_score)
    assert result.trajectory[0] in result.indices
    assert len(set(result.trajectory)) <= (len(predictions) if max_members is None else max_members)
    direction = 1 if maximize else -1
    assert direction * result.score >= direction * winner_score


@pytest.mark.parametrize(
    ("predictions", "score", "expected", "best_size"),
    [
        ([[1], [1]], np.mean, (0, 0, 0, 0), 1),
        ([[0], [3]], lambda p: abs(p[0] - 1), (0, 1, 0, 0), 3),
        ([[-3], [1], [1]], lambda p: abs(p[0]), (1, 1, 0, 1), 4),
        ([[np.nan], [0.1], [np.inf], [0.4]], lambda p: np.nan if p[0] == 0.4 else p[0], (1, 1, 1, 1), 1),
    ],
)
def test_repeated_picks_and_prefix_retention(predictions, score, expected, best_size):
    options = {"maximize": False, "iterations": 4, "max_members": 2, "classification": False}
    predictions = np.array(predictions)
    trajectory, size, _, _ = enumerate_greedy(predictions, score, **options)
    result = select_greedy(predictions, score, **options)
    assert result.trajectory == trajectory == expected
    assert result.best_size == size == best_size


def test_existing_member_wins_numerical_addition_tie_before_individual_rank():
    predictions = np.array([[0.0], [3.0], [12.0]])
    scores = {0: 3, 3: 5, 12: 4, 1.5: 1, 6: 2, 1: 4, 2: 1e-16, 5: 0}
    result = select_greedy(
        predictions,
        lambda p: scores[p[0]],
        maximize=False,
        iterations=3,
        max_members=None,
        classification=False,
    )
    assert result.trajectory == (0, 1, 1)
    assert result.score == 1e-16


def test_tied_new_members_prefer_individual_rank_then_input_order():
    predictions = np.array([[0.0], [3.0], [12.0], [20.0]])
    scores = {0: 3, 3: 5, 12: 4, 20: 4, 1.5: 1, 6: 1, 10: 1}
    result = select_greedy(
        predictions,
        lambda p: scores[p[0]],
        maximize=False,
        iterations=2,
        max_members=None,
        classification=False,
    )
    assert result.trajectory == (0, 2)


def test_numerical_prefix_tie_keeps_the_earliest_prefix():
    scores = {0: 3, 6: 4, 3: 1, 2: 1 - 5e-15, 4: 2}
    result = select_greedy(
        np.array([[0.0], [6.0]]),
        lambda p: scores[p[0]],
        maximize=False,
        iterations=3,
        max_members=2,
        classification=False,
    )
    assert result.trajectory == (0, 1, 0)
    assert result.best_size == 2
    assert result.score == 1


def test_classification_normalizes_after_averaging_and_rejects_missing_mass():
    predictions = np.array(
        [
            [[3, 1], [1, 1]],
            [[0, 0], [0.5, 0.5]],
            [[1, 1], [3, 1]],
            [[0.5, -0.1], [0.5, 0.5]],
        ]
    )
    original = predictions.copy()

    def score(probabilities):
        np.testing.assert_allclose(probabilities.sum(axis=1), 1)
        assert (probabilities >= 0).all()
        return np.square(probabilities[:, 0] - 2 / 3).sum()

    result = select_greedy(
        predictions, score, maximize=False, iterations=2, max_members=2, classification=True
    )
    assert result.indices == (0, 2)
    assert result.weights == (0.5, 0.5)
    assert result.score == 0
    np.testing.assert_array_equal(predictions, original)


def test_validation_metric_scores_each_fold_separately():
    metric = ValidationMetric("rmse", classes=None, n_folds=2)
    metric.folds = [Fold(np.zeros(1), None, None), Fold(np.zeros(3), None, None)]
    predictions = np.array([[0, 2, 2, 2], [3, 0, 0, 0]])
    result = select_greedy(
        predictions,
        metric.score,
        maximize=metric.maximize,
        iterations=2,
        max_members=None,
        classification=False,
    )
    assert result.indices == (0,)
    assert result.trajectory == (0, 0)
    assert result.score == 1


@pytest.mark.parametrize(
    ("predictions", "classification"),
    [([[np.inf], [3]], False), ([[[0, 0]], [[0.5, -0.1]], [[0.4, 0.6]]], True)],
)
def test_all_invalid_candidates_raise(predictions, classification):
    with pytest.raises(ValueError, match="no candidates"):
        select_greedy(
            np.array(predictions),
            lambda p: np.nan,
            maximize=False,
            iterations=3,
            max_members=1,
            classification=classification,
        )


def test_nonfinite_addition_cannot_displace_a_valid_prefix():
    scores = {0: 1, 1: np.inf, 2: 2}
    result = select_greedy(
        np.array([[0.0], [2.0]]),
        lambda p: scores[p[0]],
        maximize=False,
        iterations=2,
        max_members=None,
        classification=False,
    )
    assert result.trajectory == (0, 0)
    assert result.best_size == 1
    assert result.score == 1


@pytest.mark.parametrize(
    ("iterations", "max_members"), [(0, None), (1.5, None), (True, None), (1, 0), (1, False)]
)
def test_invalid_limits_raise(iterations, max_members):
    with pytest.raises(ValueError, match="positive integer"):
        select_greedy(
            np.array([[1.0]]),
            np.mean,
            maximize=True,
            iterations=iterations,
            max_members=max_members,
            classification=False,
        )


@pytest.mark.parametrize(
    ("predictions", "classification"), [(np.empty((1, 0)), False), (np.ones((2, 2)), True)]
)
def test_invalid_prediction_shapes_raise(predictions, classification):
    with pytest.raises(ValueError, match="nonempty shape"):
        select_greedy(
            predictions, np.mean, maximize=True, iterations=2, max_members=None, classification=classification
        )
