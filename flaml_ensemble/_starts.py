"""Task-specific starting points from the cost-v1 and cost-six benchmark portfolios."""

from math import isclose

LEARNERS = ("rf", "extra_tree", "lgbm")
SIZES = {"cost-three": 3, "cost-six": 6}


def _forest(kind, trees, leaves, features):
    params = {"n_estimators": trees, "max_leaves": leaves, "max_features": features}
    if kind != "regression":
        params["criterion"] = "gini"
    return params


def _lgbm(trees, leaves, rate, samples):
    return {
        "n_estimators": trees,
        "num_leaves": leaves,
        "learning_rate": rate,
        "min_child_samples": samples,
        "colsample_bytree": 1.0,
        "log_max_bin": 8,
        "reg_alpha": 0.0009765625,
        "reg_lambda": 1.0,
    }


def starting_points(portfolio, kind, max_iter, learners, options):
    """Build fresh per-learner queues. The three starts are the first round of six."""
    if not isinstance(portfolio, str) or portfolio not in SIZES:
        raise ValueError("portfolio must be None, 'cost-three' or 'cost-six'")
    size = SIZES[portfolio]
    if max_iter < size:
        raise ValueError(f"{portfolio} requires max_iter >= {size}. Starts count toward the trial limit.")
    if "starting_points" in options:
        raise ValueError("Use portfolio=None to supply your own starting_points.")
    if tuple(learners) != LEARNERS:
        raise ValueError(f"{portfolio} requires estimator_list={list(LEARNERS)} in that order.")
    if options["learner_selector"] != "roundrobin":
        raise ValueError(f"{portfolio} requires learner_selector='roundrobin'.")
    if options.get("hpo_method", "auto") not in ("auto", "cfo"):
        raise ValueError(f"{portfolio} requires hpo_method='cfo' or 'auto'.")

    rf = [_forest(kind, 4, 8, 0.6), _forest(kind, 4, 32, 1.0)]
    if kind == "binary":
        extra = [point.copy() for point in rf]
        lgbm = [_lgbm(12, 32, 0.05, 8), _lgbm(12, 8, 0.1, 20)]
    else:
        extra = [_forest(kind, 12, 32, 1.0), _forest(kind, 4, 8, 0.6)]
        if kind == "multiclass":
            lgbm = [_lgbm(12, 8, 0.1, 20), _lgbm(4, 32, 0.05, 8)]
        else:
            lgbm = [_lgbm(4, 8, 0.1, 20), _lgbm(12, 8, 0.1, 20)]
    rounds = size // len(LEARNERS)
    return {"rf": rf[:rounds], "extra_tree": extra[:rounds], "lgbm": lgbm[:rounds]}


def matches_start(requested, dispatched):
    """CFO may round continuous values when converting from its internal scale."""
    return requested.keys() == dispatched.keys() and all(
        isclose(value, dispatched[name], rel_tol=1e-12, abs_tol=1e-15)
        if isinstance(value, float)
        else type(value) is type(dispatched[name]) and value == dispatched[name]
        for name, value in requested.items()
    )
