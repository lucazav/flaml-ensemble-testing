"""Verify equal-trial cases against the production search and selectors."""

import json
from collections import Counter

import numpy as np
import pandas as pd
import pytest
from flaml.automl.state import AutoMLState
from sklearn.datasets import make_classification, make_regression
from sklearn.model_selection import train_test_split

from benchmarks.ablation_fit import SELECTORS, run_case
from benchmarks.portfolio_run import _smoke_portfolio
from flaml_ensemble.selection import select_ensemble
from flaml_portfolio._search import PortfolioSearch
from flaml_portfolio.portfolio import Point
from flaml_portfolio.selection import select_greedy


def _data(metric):
    kwargs = {"n_samples": 180, "n_features": 8, "random_state": 193}
    if metric == "rmse":
        X, y = make_regression(**kwargs)
    else:
        X, y = make_classification(**kwargs, n_informative=6, n_classes=2 if metric == "roc_auc" else 3)
        y = np.array(["c", "a", "b"])[y]
    train, test = train_test_split(
        np.arange(len(y)), test_size=0.25, random_state=98, stratify=None if metric == "rmse" else y
    )
    return pd.DataFrame(X), y, train, test


@pytest.mark.parametrize("metric,trials,prefix", [("roc_auc", 15, 0), ("log_loss", 30, 3), ("rmse", 15, 15)])
def test_case_matches_production_selectors(monkeypatch, metric, trials, prefix):
    X, y, train, test = _data(metric)
    production_run = PortfolioSearch.run
    production_refit = AutoMLState._train_with_config
    selected = {}
    refits = Counter()
    searches = []

    def observe_search(self, *args, finalize, **kwargs):
        searches.append(self)

        def verify(search):
            scorer = search._state.metric
            matrix = np.stack([candidate.predictions for candidate in search.pool])
            trial_ids = [candidate.trial_id for candidate in search.pool]
            for name in SELECTORS:
                options = {
                    "maximize": scorer.maximize,
                    "classification": scorer.classes is not None,
                    "iterations": 15 if name.endswith("15") else 40,
                }
                if name.startswith("azure"):
                    result = select_ensemble(matrix, scorer.score, **options)
                else:
                    cap = 3 if name.startswith("cap") else None
                    result = select_greedy(matrix, scorer.score, max_members=cap, **options)
                trajectory = [trial_ids[index] for index in result.trajectory]
                selected[name] = (
                    result.score,
                    trajectory,
                    result.best_size,
                    [
                        [trial_id, count]
                        for trial_id, count in Counter(trajectory[: result.best_size]).items()
                    ],
                )
            finalize(search)

        return production_run(self, *args, finalize=verify, **kwargs)

    def observe_refit(self, learner, config, *args, **kwargs):
        refits[Point.from_dict(learner, AutoMLState.sanitize(config)).id] += 1
        return production_refit(self, learner, config, *args, **kwargs)

    monkeypatch.setattr(PortfolioSearch, "run", observe_search)
    monkeypatch.setattr(AutoMLState, "_train_with_config", observe_refit)
    row = run_case(
        X, y, train, test, metric=metric, seed=42, trials=trials, prefix=prefix, portfolio=_smoke_portfolio()
    )

    assert len(searches) == 1
    assert [trial["phase"] for trial in searches[0].trial_log] == ["portfolio"] * prefix + ["cfo"] * (
        trials - prefix
    )
    assert row["n_trials"] == trials
    assert row["n_starts"] == prefix
    assert row["invalid_trials"] + row["duplicate_trials"] + row["n_candidates"] == trials
    assert row["candidates"] == sorted(row["candidates"], key=lambda item: (item[3], item[0]))
    points = {trial_id: point_id for trial_id, _, point_id, _ in row["candidates"]}
    assert len(set(points.values())) == row["n_candidates"]
    assert list(row["variants"]) == list(SELECTORS)
    refit_ids = set()
    for name, result in row["variants"].items():
        assert (
            result["validation"],
            result["trajectory"],
            result["positions"],
            result["members"],
        ) == selected[name]
        extra_ids = [i for i, _ in result["members"] if i != row["single_id"]]
        assert result["extra_refit_seconds"] == sum(row["refit_seconds"][str(i)] for i in extra_ids)
        refit_ids.update(extra_ids)
        delta = (result["validation"] - row["single_validation"]) * (1 if metric == "roc_auc" else -1)
        use_vote = delta > 0 and not np.isclose(
            result["validation"], row["single_validation"], rtol=1e-14, atol=1e-15
        )
        assert result["use_vote"] == use_vote
        assert result["gated_score"] == (result["score"] if use_vote else row["single_score"])
    assert set(row["refit_seconds"]) == {str(i) for i in refit_ids}
    assert refits == {points[i]: 1 for i in refit_ids | {row["single_id"]}}
    assert row["wall_fit_seconds"] >= (
        row["search_seconds"]
        + row["native_refit_seconds"]
        + sum(row["refit_seconds"].values())
        + sum(result["selection_seconds"] for result in row["variants"].values())
    )
    assert len(row["inner_digest"]) == len(row["pool_digest"]) == 64
    json.dumps(row, allow_nan=False)


def test_outer_rows_and_labels_are_isolated():
    X, y, train, test = _data("rmse")
    options = {"metric": "rmse", "seed": 137, "trials": 15, "prefix": 3, "portfolio": _smoke_portfolio()}
    reference = run_case(X, y, train, test, **options)
    changed = X.copy()
    changed.iloc[test] += 100
    shuffled = y.copy()
    shuffled[test] = y[test][::-1]
    alternate = run_case(changed, shuffled, train, test, **options)

    assert reference["single_score"] != alternate["single_score"]
    for name in ("inner_digest", "pool_digest", "candidates", "single_id", "single_validation"):
        assert reference[name] == alternate[name]
    for name in SELECTORS:
        for field in ("trajectory", "positions", "members", "use_vote", "validation"):
            assert reference["variants"][name][field] == alternate["variants"][name][field]
