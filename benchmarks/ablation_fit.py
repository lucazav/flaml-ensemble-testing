"""Fit one equal-trial tree search and replay selectors on its internal holdout."""

import hashlib
from collections import Counter
from time import perf_counter

import numpy as np
import pandas as pd

from benchmarks.portfolio_run import _score_predictions
from flaml_ensemble.selection import select_ensemble
from flaml_ensemble.voting import WeightedVote
from flaml_portfolio._search import PortfolioSearch
from flaml_portfolio.automl import _check_data
from flaml_portfolio.portfolio import Point, _canonical_json
from flaml_portfolio.selection import select_greedy

SELECTORS = ("azure15", "greedy15", "cap15", "azure40", "greedy40", "cap40")


def _update_array_digest(digest, values):
    array = np.ascontiguousarray(values)
    if array.dtype.hasobject:
        raise ValueError("Expected fixed-width values for the holdout or prediction digest")
    digest.update(_canonical_json((array.shape, array.dtype.str)).encode("utf-8"))
    digest.update(memoryview(array).cast("B"))


def _inner_digest(search, scorer):
    (fold,) = scorer.folds
    digest = hashlib.sha256()
    _update_array_digest(digest, fold.index)
    _update_array_digest(digest, fold.target)
    if search._state.X_val is not None:
        features = pd.util.hash_pandas_object(pd.DataFrame(search._state.X_val), index=False)
        _update_array_digest(digest, features.to_numpy(dtype="<u8"))
    return digest.hexdigest()


def _select(matrix, scorer):
    selections = {}
    durations = {}
    cached_scores = {}

    def score(prediction):
        # All calls in this case score the same holdout, shape and float dtype.
        key = hashlib.sha256(memoryview(prediction).cast("B")).digest()
        if key not in cached_scores:
            cached_scores[key] = scorer.score(prediction)
        return cached_scores[key]

    options = {"maximize": scorer.maximize, "classification": scorer.classes is not None}
    for name in SELECTORS:
        method, steps = name[:-2], int(name[-2:])
        started = perf_counter()
        if method == "azure":
            result = select_ensemble(matrix, score, iterations=steps, **options)
        else:
            cap = 3 if method == "cap" else None
            result = select_greedy(matrix, score, iterations=steps, max_members=cap, **options)
        durations[name] = perf_counter() - started
        selections[name] = result
    return selections, durations


def _replay(search, trials, prefix):
    phases = ["portfolio"] * prefix + ["cfo"] * (trials - prefix)
    if [trial["phase"] for trial in search.trial_log] != phases:
        raise RuntimeError(f"Expected {prefix} portfolio and {trials - prefix} CFO trials in order")
    scorer = search._state.metric
    pool = tuple(search.pool)
    candidates = [
        [
            candidate.trial_id,
            candidate.learner,
            Point.from_dict(candidate.learner, candidate.config).id,
            candidate.loss,
        ]
        for candidate in pool
    ]
    matrix = np.stack([candidate.predictions for candidate in pool])
    matrix.setflags(write=False)
    pool_digest = hashlib.sha256(_canonical_json(candidates).encode("utf-8"))
    _update_array_digest(pool_digest, matrix)
    selections, selection_seconds = _select(matrix, scorer)

    models = {0: search.model}
    refits = {}
    single_validation = scorer.natural(search.best_loss)
    variants, votes = {}, {}
    for name, result in selections.items():
        trajectory = [pool[index].trial_id for index in result.trajectory]
        counts = Counter(trajectory[: result.best_size])
        improvement = (result.score - single_validation) * (1 if scorer.maximize else -1)
        use_vote = improvement > 0 and not np.isclose(result.score, single_validation, rtol=1e-14, atol=1e-15)
        for index in result.indices:
            if index not in models:
                candidate = pool[index]
                started = perf_counter()
                models[index], _ = search._state._train_with_config(
                    candidate.learner, candidate.config.copy(), search.data_size_full, is_retrain=True
                )
                refits[str(candidate.trial_id)] = perf_counter() - started
        votes[name] = WeightedVote(
            [models[index] for index in result.indices], result.weights, classes=scorer.classes
        )
        variants[name] = {
            "validation": result.score,
            "use_vote": use_vote,
            "trajectory": trajectory,
            "positions": result.best_size,
            "members": [[trial_id, count] for trial_id, count in counts.items()],
            "selection_seconds": selection_seconds[name],
            "extra_refit_seconds": sum((refits.get(str(trial_id), 0.0) for trial_id in counts), 0.0),
        }

    invalid = sum(not trial["valid"] for trial in search.trial_log)
    return {
        "n_trials": trials,
        "n_starts": prefix,
        "n_candidates": len(pool),
        "invalid_trials": invalid,
        "duplicate_trials": trials - invalid - len(pool),
        "inner_digest": _inner_digest(search, scorer),
        "pool_digest": pool_digest.hexdigest(),
        "search_seconds": search.search_seconds,
        "native_refit_seconds": search.native_refit_seconds,
        "single_validation": single_validation,
        "single_id": pool[0].trial_id,
        "candidates": candidates,
        "refit_seconds": refits,
        "variants": variants,
    }, votes


def _take_features(X, indices):
    if isinstance(X, pd.DataFrame):
        return X.iloc[indices].reset_index(drop=True)
    return pd.DataFrame(X[indices])


def run_case(X, y, train, test, *, metric, seed, trials, prefix, portfolio):
    """Return one search's scalar audit and paired raw and gated selector scores."""
    if type(trials) is not int or trials not in (15, 30):
        raise ValueError("Expected exactly 15 or 30 search trials")
    if type(prefix) is not int or prefix not in (0, 3, 15):
        raise ValueError("Expected a portfolio prefix of 0, 3 or 15")
    task = {"rmse": "regression", "roc_auc": "binary", "log_loss": "multiclass"}[metric]
    X_train = _take_features(X, train)
    y_train = y[train]
    started = perf_counter()
    kind, y_train, _ = _check_data(X_train, y_train, task, metric, "holdout", 3, None)
    case, votes = {}, {}

    def finalize(search):
        record, fitted_votes = _replay(search, trials, prefix)
        case.update(record)
        votes.update(fitted_votes)

    search = PortfolioSearch().run(
        X_train,
        y_train,
        kind=kind,
        starts=portfolio.starts(kind, prefix),
        max_iter=trials,
        seed=seed,
        max_candidates=trials,
        started=started,
        finalize=finalize,
    )
    case["wall_fit_seconds"] = perf_counter() - started

    X_test, y_test = _take_features(X, test), np.asarray(y[test])
    predict = "predict" if kind == "regression" else "predict_proba"
    classes = None if kind == "regression" else search.classes_
    single = np.asarray(getattr(search, predict)(X_test))
    case["single_score"] = _score_predictions(single, y_test, metric, classes)
    features = search.preprocess(X_test)
    for name, vote in votes.items():
        result = case["variants"][name]
        predictions = getattr(vote, predict)(features)
        result["score"] = _score_predictions(predictions, y_test, metric, classes)
        result["gated_score"] = result["score"] if result["use_vote"] else case["single_score"]
    return case
