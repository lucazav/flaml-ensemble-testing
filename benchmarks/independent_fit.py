"""Run one arm of the independent study using the frozen FLAML adapters."""

import math
from functools import lru_cache
from time import perf_counter

import numpy as np

from flaml_portfolio import load_portfolio

from . import advisor, expanded_portfolio_fit, portfolio_run, timed

METHOD = dict(zip("ABCDEFG", ("single", "stack", "cfo", "v1", "three", "six", "hybrid"), strict=True))
BY_NAME = {name: key for key, name in METHOD.items()}
LEVELS = ("t2", "n15", "n30", "n60", "t1", "t4", "t8")
REUSE = 36
UNLIMITED = 1e12


def arms(level):
    return "ABCDEFGIJ" if level.startswith("t") else "ABCDEFGI"


@lru_cache(maxsize=3)
def portfolio(name):
    return load_portfolio(advisor.PORTFOLIOS / f"{name}.json")


def _fit(X, y, metric, kind, procedure, seed, limit, seconds, pilot, recent):
    # The outer account has already applied the elapsed-time correction.
    # Preserve the last fit durations needed by reserve(), zeroing debt.
    history = [r | {"seconds": seconds} for r in recent]
    budget = {"seconds_per_fit": seconds, "min_trials": 6, "max_trials": limit, "pilot_seconds": pilot}
    name = METHOD[procedure]
    if procedure in "ABG":
        port = portfolio("v1") if procedure == "G" else None
        return portfolio_run._fit_model(X, y, metric, name, seed, budget, history, port)
    starts = {}
    if name in advisor.STARTS:
        artifact, size = advisor.STARTS[name]
        starts = portfolio(artifact).starts(kind, size)
    model, stats = expanded_portfolio_fit.fit(
        X, y, metric=metric, seed=seed, starts=starts, budget=budget, history=history
    )
    if stats["starts"]["accepted"] != stats["portfolio_trials"]:
        raise RuntimeError("Not all requested starts were valid")
    return model, stats


def calibrate(info, X, y, folds):
    train, _ = folds[0]
    zero = dict.fromkeys(("single", "stack", "selection", "refit"), 0.0)
    observed = {}
    for method in "ABC":
        _, stats = _fit(
            X.iloc[train].reset_index(drop=True),
            y[train],
            info["metric"],
            info["kind"],
            method,
            701,
            12,
            UNLIMITED,
            zero,
            [],
        )
        if stats["trials"] != 12:
            raise RuntimeError("Incomplete timing calibration")
        observed[method] = stats["seconds"]
    base = max(0.2, math.ceil(7 * max(observed.values())) / 10)
    single = observed["A"] * 30 / 12
    return {
        "base": base,
        "observed": observed,
        "pilot": {
            "single": single,
            "stack": single + observed["B"] - observed["A"],
            "selection": stats["selection_seconds"] * 30 / 12,
            "refit": stats["extra_refit_seconds"],
        },
    }


def select(X, y, kind):
    """Charge all inner fits, scoring, latency probes and recommendation work."""
    with portfolio_run._peak_rss() as peak:
        start = perf_counter()
        try:
            pilot = advisor.compare_on_training(X, y, task=kind, iid=True, max_trials=8)
        except Exception as error:  # noqa: BLE001 - record failure and charge all elapsed work
            return {"status": "failed", "error": repr(error), "seconds": perf_counter() - start}
        elapsed = perf_counter() - start
    return {
        "status": "ok",
        "seconds": elapsed,
        "choice": pilot.choice,
        "peak_rss": peak[0],
        "trials": int(pilot.runs.trials.sum()),
        "runs": pilot.runs.to_dict(orient="records"),
    }


def _evaluate(model, X, y, metric, procedure, row):
    pred, seconds = portfolio_run._predict(model, X, metric)
    score = portfolio_run._score_predictions(pred, y, metric, getattr(model, "classes_", None))
    if not math.isfinite(score):
        raise ValueError("Nonfinite score")
    out = {"score": score, "predict_seconds": seconds}
    for size in (1, 100, 1000):
        batch = X.iloc[np.arange(size) % len(X)].reset_index(drop=True)
        _, elapsed = portfolio_run._predict(model, batch, metric)
        out[f"ms_{size}"] = 1000 * elapsed
    if procedure in "CDEF":
        single, _, _ = portfolio_run._predict_score(model, X, y, metric, {"strategy": "single"})
        out.update(
            single_score=single,
            auto_score=score if model.chosen_strategy_ == "vote" else single,
            auto=model.chosen_strategy_,
        )
    name = "vote" if procedure in "CDEF" else METHOD[procedure]
    out["model_bytes"] = portfolio_run._model_size(model, name, row["strategy"])
    return out


def _stats(stats, procedure):
    stack = stats.get("stack")
    members = stats.get("members", [])
    active = len({m["config_id"] for m in members}) if members else 1
    if stack:
        active = len(stack["learners"])
    if members and not math.isclose(sum(m["weight"] for m in members), 1, abs_tol=1e-10):
        raise ValueError("Invalid vote weights")
    return {
        "strategy": stats.get("strategy", METHOD[procedure]),
        "members": active,
        "starts": stats.get("portfolio_trials", 0),
        "model_trials": stats["trials"],
        "candidates": stats.get("candidates", 0),
        "learner": stats["learner"],
        "search_seconds": stats["search_seconds"],
        "post_seconds": stats["post_seconds"],
        "selection_seconds": stats.get("selection_seconds", 0),
        "cost_proxy": stats.get("cost_proxy", 0),
        "extra_refit_seconds": stats.get("extra_refit_seconds", 0),
        "native_refit_seconds": stats["native_refit_seconds"],
        "model_seconds": stats["seconds"],
        "fallback": stats.get("fallback_reason"),
        "stack": stack,
        "weights": [[m["trial_id"], m["learner"], m["count"], m["weight"]] for m in members],
    }


def case(info, X, y, split, arm, level, seed, plan, choice, history):
    """Return one complete observation, including failures and unmet allowances."""
    train, test = split
    metric = info["metric"]
    X_train, y_train = X.iloc[train].reset_index(drop=True), y[train]
    mode, value = level[0], int(level[1:])
    nominal = value * plan["base"] if mode == "t" else None
    target = timed.allowance(nominal, history) if mode == "t" else None
    if arm not in arms(level):
        raise ValueError("Unexpected arm")
    row = {
        "arm": arm,
        "level": level,
        "seed": seed,
        "nominal": nominal,
        "target": target,
        "prior_score": portfolio_run._constant_score(y_train, y[test], metric),
    }
    procedure, overhead, extra = arm, 0.0, 0
    if arm in "IJ":
        uses = REUSE if arm == "I" else 1
        overhead = choice["seconds"] / uses
        if choice["status"] != "ok":
            return row | {"status": "failed", "error": choice["error"], "seconds": overhead}
        procedure = BY_NAME[choice["choice"]]
        extra = choice["trials"] // uses
        if extra * uses != choice["trials"]:
            raise ValueError("Noninteger pilot charge")
    row.update(procedure=procedure, pilot_trials=extra, pilot_seconds=overhead)
    if mode == "t" and overhead >= target:
        return row | {"status": "infeasible", "seconds": overhead, "trials": extra}
    seconds = max(1e-9, target - overhead) if mode == "t" else UNLIMITED
    limit = 300 if mode == "t" else value - extra
    pilot = plan["pilot"] if plan else dict.fromkeys(("single", "stack", "refit", "selection"), 0.0)
    recent = [r for r in history if r.get("procedure") == procedure and r["status"] == "ok"][-5:]
    with portfolio_run._peak_rss() as peak:
        start = perf_counter()
        try:
            model, stats = _fit(
                X_train, y_train, metric, info["kind"], procedure, seed, limit, seconds, pilot, recent
            )
            row.update(_stats(stats, procedure))
        except Exception as error:  # noqa: BLE001 - record failure and charge all elapsed work
            return row | {
                "status": "failed",
                "error": repr(error),
                "seconds": perf_counter() - start + overhead,
            }
    row.update(
        peak_rss=max(peak[0], choice.get("peak_rss", 0) if arm in "IJ" else 0),
        seconds=stats["seconds"] + overhead,
        trials=stats["trials"] + extra,
    )
    if mode == "n" and row["trials"] != value:
        return row | {"status": "failed", "error": "Incomplete trial count"}
    try:
        measured = _evaluate(model, X.iloc[test].reset_index(drop=True), y[test], metric, procedure, row)
    except Exception as error:  # noqa: BLE001 - record failure and charge all elapsed work
        return row | {"status": "failed", "error": repr(error)}
    return row | measured | {"status": "ok"}
