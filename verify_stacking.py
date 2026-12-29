"""Check how FLAML builds stacking ensembles locally. No Azure account is required."""

import warnings
from importlib.metadata import version

from flaml import AutoML
from sklearn.datasets import make_classification, make_regression
from sklearn.ensemble import StackingClassifier, StackingRegressor
from sklearn.linear_model import ElasticNetCV, LogisticRegressionCV
from sklearn.model_selection import check_cv


def verify_stacking(case, X, y, method, retrain_full, custom):
    classification = case != "regression"
    options = dict(eval_method=method, retrain_full=retrain_full)
    if method == "cv":
        options["n_splits"] = 3

    ensemble = True
    if custom:
        ensemble = {
            "passthrough": False,
            "final_estimator": LogisticRegressionCV(scoring="accuracy") if classification else ElasticNetCV(),
        }

    automl = AutoML()
    # Round-robin search gives each learner a chance to enter the stack.
    automl.fit(
        X,
        y,
        task="classification" if classification else "regression",
        estimator_list=["rf", "extra_tree", "lgbm"],
        learner_selector="roundrobin",
        max_iter=9,
        time_budget=-1,
        seed=42,
        n_jobs=2,
        verbose=0,
        ensemble=ensemble,
        **options,
    )
    stack = automl.model
    if not isinstance(stack, (StackingClassifier, StackingRegressor)):
        raise RuntimeError(f"No stack for {case}. Learner losses were {automl.best_loss_per_estimator}")

    # Only inspect the width. transform() uses fitted bases to predict on these rows.
    X_pre = automl.preprocess(X)
    columns = stack.transform(X_pre).shape[1]
    stack_folds = check_cv(stack.cv, y=y, classifier=classification).get_n_splits()
    assert automl.best_loss == automl.best_loss_per_estimator[automl.best_estimator]
    assert stack.passthrough == (not custom)
    outputs_per_base = 3 if case == "multiclass" else 1
    expected_width = len(stack.estimators_) * outputs_per_base
    assert columns == expected_width + (X_pre.shape[1] if stack.passthrough else 0)

    print(
        f"{case:12} {method:7} retrain_full={str(retrain_full):5} "
        f"passthrough={str(stack.passthrough):5} winner={automl.best_estimator:10} "
        f"supplied={type(stack.final_estimator).__name__:24} "
        f"fitted={type(stack.final_estimator_).__name__:24} "
        f"stack_folds={stack_folds} columns={columns:2} bases={list(stack.named_estimators_)}"
    )


if __name__ == "__main__":
    # Report the same joblib warning only once per process.
    warnings.filterwarnings("once", message=r"`sklearn.utils.parallel.delayed` should be used", category=UserWarning)
    for package in ("flaml", "scikit-learn", "lightgbm", "numpy"):
        print(package, version(package))
    for case, n_classes in [("binary", 2), ("multiclass", 3), ("regression", 0)]:
        data_options = dict(n_samples=400, n_features=10, random_state=42)
        if n_classes:
            X, y = make_classification(**data_options, n_classes=n_classes, n_informative=6)
        else:
            X, y = make_regression(**data_options)
        for method, retrain_full, custom in [
            ("holdout", True, False),
            ("holdout", False, False),
            ("cv", True, False),
            ("holdout", True, True),
        ]:
            verify_stacking(case, X, y, method, retrain_full, custom)
