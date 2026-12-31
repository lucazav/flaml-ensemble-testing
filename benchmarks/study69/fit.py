"""Run one fresh fixed-trial fit with the pilot's audited cost-three starts."""

import warnings
from copy import deepcopy
from time import perf_counter

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from flaml_ensemble import CaruanaAutoML

from ..improvements.pilot import prediction_digest, variants
from ..portfolio_run import _score_predictions
from ..run import _digest, _stack_metadata
from ..specialists.collect import AuditSearch, settings


def _vote_diagnostics(model):
    raw = model.diagnostics_
    diagnostics = {
        "selector": raw["selector"],
        "validation_single": model.single_score_,
        "validation_vote": model.vote_score_,
        "trial_ids": [member["trial_id"] for member in model.members_],
        "weights": [member["weight"] for member in model.members_],
        "base_path": model.trajectory_,
        "actual_directed_trials": raw.get("search", {}).get("actual_directed_trials", 0),
    }
    for key in ("selector_fallback_reason", "search", "conditional"):
        if key in raw:
            diagnostics[key] = raw[key]
    if "guidance" in raw:
        guidance = []
        for event in raw["guidance"]:
            if event["reference_epoch"] is None:
                continue
            fields = (
                "trial_id",
                "reference_epoch",
                "standalone_loss",
                "objective",
                "contribution",
                "error_correlation",
                "diversity_bonus",
            )
            entry = {key: event[key] for key in fields}
            if event["reference_changed"]:
                entry.update(
                    reference_trial_ids=event["reference_trial_ids"],
                    reference_weights=event["reference_weights"],
                    baseline_loss=event["baseline_loss"],
                    seed_trial_ids=event["seed_trial_ids"],
                )
            guidance.append(entry)
        diagnostics["guidance"] = guidance
    if "corrective" in raw:
        correction = raw["corrective"]
        diagnostics["corrective"] = {
            "applied": "trace" in correction,
            "score": correction.get("score"),
            "proposals": len(correction.get("trace", ())),
            "reason": correction.get("reason"),
        }
    if "bootstrap" in raw:
        boot = raw["bootstrap"]
        diagnostics["bootstrap"] = {
            key: boot[key]
            for key in ("repeats", "valid_repeats", "valid_oob_repeats", "scored_oob_coverage", "fallback")
        }
    if "cost" in raw:
        cost = raw["cost"]
        diagnostics["cost"] = {
            "feasible": cost["feasible"],
            "chosen": cost["chosen"],
            "frontier_size": len(cost["frontier"]),
        }
    return diagnostics


def fit(arm, n, meta, x, y, x_test, y_test, seed):
    """Time one complete fit, then score the untouched test fold."""
    if type(n) is not int or not 3 <= n <= 96:
        raise ValueError("The study fit requires an integer trial budget from 3 to 96.")
    metric = meta["metric"]
    classification = metric != "rmse"
    choices = variants(metric, y)
    if classification:
        choices["scaled"] = None
    if arm not in choices:
        raise ValueError(f"Arm {arm!r} is unavailable for {metric}.")
    params = settings(meta["kind"], seed, 3, n)
    params.update(eval_method="holdout", n_splits=3, metric=metric)
    native_stack = arm in ("stack", "scaled")
    if native_stack:
        # Reuse AuditSearch's dispatch hooks at budgets below its run() minimum.
        model = AuditSearch()
        model.initial = deepcopy(params["starting_points"])
        model.prefix = 3
        model.trace = []
        params["ensemble"] = {"n_jobs": 1}
        if arm == "scaled":
            params["ensemble"]["final_estimator"] = make_pipeline(
                StandardScaler(), LogisticRegression(max_iter=2000)
            )
    else:
        params.pop("starting_points")
        model = CaruanaAutoML(portfolio="cost-three", options=choices[arm])

    train_x, train_y = x.copy(deep=True), y.copy()
    with threadpool_limits(limits=1):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ConvergenceWarning)
            started = perf_counter()
            if native_stack:
                model.clock = started
            model.fit(train_x, train_y, **params)
            seconds = perf_counter() - started

        if native_stack:
            trials = model.modelcount
            if len(model.trace) != trials:
                raise RuntimeError(f"{arm} dispatched {len(model.trace)} trials and recorded {trials}.")
            dispatch = [(learner, config) for learner, config, _ in model.trace]
            starts = dispatch[:3]
            search, selection = model.search_seconds, 0.0
            stack = _stack_metadata(model)
            diagnostics = {"stack": stack, "actual_directed_trials": 0}
            members = len(stack["learners"])
            if arm == "scaled":
                scaler, logistic = model.model.final_estimator_
                if not isinstance(scaler, StandardScaler) or logistic.max_iter != 2000:
                    raise RuntimeError("FLAML changed the scaled stack's final estimator.")
                diagnostics["stack"]["meta_iterations"] = int(logistic.n_iter_.max())
        else:
            trials = model.n_trials_
            starts = [(event["learner"], event["dispatched"]) for event in model.start_trials_]
            trace = model.diagnostics_.get("guidance")
            dispatch = None if trace is None else [(event["learner"], event["dispatched"]) for event in trace]
            search, selection = model.search_seconds_, model.selection_seconds_
            members = len({id(estimator) for estimator in model.automl_.vote.estimators})
            diagnostics = _vote_diagnostics(model)

        if trials != n or len(starts) != 3 or (dispatch is not None and len(dispatch) != n):
            raise RuntimeError(f"{arm} expected {n} trials and three starts, got {trials} and {len(starts)}.")

        classes = np.unique(y) if classification else None
        predictions = model.predict_proba(x_test) if classification else model.predict(x_test)
        score = _score_predictions(predictions, y_test, metric, classes)
        if classification and arm == "fast":
            early = model.predict(x_test)
            full = model.classes_[predictions.argmax(axis=1)]
            np.testing.assert_array_equal(early, full)
            diagnostics["exit"] = {
                **model.last_early_exit_,
                "label_digest": prediction_digest(early),
                "full_digest": prediction_digest(full),
            }
    return {
        "arm": arm,
        "seconds": seconds,
        "trials": trials,
        "score": score,
        "members": members,
        "warnings": sum(issubclass(w.category, ConvergenceWarning) for w in caught),
        "starts": _digest(starts),
        "dispatch": None if dispatch is None else _digest(dispatch),
        "predictions": prediction_digest(predictions),
        "search": search,
        "selection": selection,
        "post": seconds - search - selection,
        "diagnostics": diagnostics,
    }
