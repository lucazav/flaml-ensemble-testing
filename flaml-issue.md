# [Issue]: AutoML stacking can use scikit-learn’s default final estimator when retrain_full=True despite the documented default

### Describe the issue

The [AutoML.fit docstring](https://github.com/microsoft/FLAML/blob/v3.1.0/flaml/automl/automl.py#L2231-L2240) says that omitting `final_estimator` uses the best model found during search. With `ensemble=True` and an internal holdout, changing only `retrain_full` changes the stack's final estimator even though the same learner wins both searches.

With the default `retrain_full=True`, FLAML passes `None` to the stacker. Scikit-learn then fits logistic regression for classification or `RidgeCV` for regression. With `retrain_full=False`, the stacker receives the winning learner in this example.

### Steps to reproduce

```python
from flaml import AutoML
from sklearn.datasets import make_classification

X, y = make_classification(n_samples=400, n_features=10, random_state=42)
for retrain in (True, False):
    model = AutoML()
    model.fit(
        X, y, task="classification", eval_method="holdout",
        ensemble=True, retrain_full=retrain,
        estimator_list=["rf", "extra_tree"], learner_selector="roundrobin",
        max_iter=4, time_budget=-1, n_jobs=2, seed=42, verbose=0,
    )
    stack = model.model
    print(retrain, model.best_estimator, type(stack.final_estimator).__name__,
          type(stack.final_estimator_).__name__)
```

### Observed output

The columns are `retrain_full`, search winner, estimator supplied to the stacker, and fitted final estimator.

```text
True extra_tree NoneType LogisticRegression
False extra_tree ExtraTreesEstimator ExtraTreesEstimator
```

Replacing `make_classification` with `make_regression` in the import and call, and setting `task="regression"`, gives the following output.

```text
True rf NoneType RidgeCV
False rf RandomForestEstimator RandomForestEstimator
```

### Suggested clarification

In the [sequential search](https://github.com/microsoft/FLAML/blob/v3.1.0/flaml/automl/automl.py#L3669-L3679), FLAML assigns the winning estimator to `self._trained_estimator` only when [`retrain_final`](https://github.com/microsoft/FLAML/blob/v3.1.0/flaml/automl/automl.py#L2909-L2921) is false. [Stack construction](https://github.com/microsoft/FLAML/blob/v3.1.0/flaml/automl/automl.py#L3890-L3906) uses that attribute when no explicit final estimator is provided.

Is this fallback intentional? If so, could the `AutoML` and `AutoML.fit` docstrings describe when it occurs and how to set `ensemble={"final_estimator": ...}` explicitly? If the documented behavior is intended, a regression test covering both values of `retrain_full` would help keep the winning configuration as the default.

### Environment

FLAML 3.1.0, scikit-learn 1.10.0, Python 3.12.14, Debian 13. Reproduced locally on the released version. The [docstring](https://github.com/microsoft/FLAML/blob/cc6e1e0da2361fe105cc6c2a07b010fdf574afdb/flaml/automl/automl.py#L2430-L2438) and [stack construction](https://github.com/microsoft/FLAML/blob/cc6e1e0da2361fe105cc6c2a07b010fdf574afdb/flaml/automl/automl.py#L4106-L4133) on main also appear to retain this discrepancy.
