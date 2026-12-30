"""Compare FLAML's native stack with its refitted search winner on the same rows.

Run from the checkout with Python 3.12 and the pinned dependencies. Both
datasets ship with scikit-learn. The decision uses a separate comparison
sample and is final before either candidate sees the outer test rows.
"""

from collections import Counter

from flaml import AutoML
from sklearn.datasets import load_breast_cancer, load_diabetes
from sklearn.ensemble import StackingClassifier, StackingRegressor
from sklearn.metrics import roc_auc_score, root_mean_squared_error
from sklearn.model_selection import KFold, StratifiedKFold, train_test_split


def compare_fold(X, y, development, test, *, classification):
    fit, check = train_test_split(
        development,
        test_size=0.2,
        random_state=42,
        stratify=y.iloc[development] if classification else None,
    )
    search = AutoML()
    search.fit(
        X.iloc[fit],
        y.iloc[fit],
        task="classification" if classification else "regression",
        metric="roc_auc" if classification else "rmse",
        # The dictionary enables standard stacking with one worker.
        ensemble={"n_jobs": 1},
        retrain_full=True,
        estimator_list=["rf", "extra_tree", "lgbm"],
        learner_selector="roundrobin",
        eval_method="holdout",
        split_ratio=0.2,
        max_iter=15,
        time_budget=-1,
        seed=42,
        n_jobs=1,
        verbose=0,
    )
    stack = search.model
    if not isinstance(stack, (StackingClassifier, StackingRegressor)):
        raise TypeError("FLAML did not fit a stack. Check which learners completed a trial.")
    single = stack.named_estimators_[search.best_estimator]

    def score_both(rows):
        # The fitted components expect FLAML's transformed columns.
        features = search.preprocess(X.iloc[rows])
        labels = y.iloc[rows]
        if classification:
            # This dataset uses integer labels 0 and 1, with 1 for benign.
            return {
                name: roc_auc_score(labels, model.predict_proba(features)[:, 1])
                for name, model in (("single", single), ("stack", stack))
            }
        return {
            name: root_mean_squared_error(labels, model.predict(features))
            for name, model in (("single", single), ("stack", stack))
        }

    comparison = score_both(check)
    better = max if classification else min
    # The single model appears first, so it wins exact ties.
    choice = better(comparison, key=comparison.get)
    scores = score_both(test)
    return search.best_estimator, comparison, choice, scores


def main():
    for name, loader, classification in (
        ("Breast cancer", load_breast_cancer, True),
        ("Diabetes", load_diabetes, False),
    ):
        X, y = loader(return_X_y=True, as_frame=True)
        splitter = StratifiedKFold if classification else KFold
        folds = splitter(n_splits=10, shuffle=True, random_state=42)
        print(name, "AUC (higher is better)" if classification else "RMSE (lower is better)")
        print("Fold  Learner       Check single  Check stack  Choice    Test single  Test stack")
        outcomes = Counter()
        for number, (development, test) in enumerate(folds.split(X, y), 1):
            learner, check, choice, scores = compare_fold(
                X, y, development, test, classification=classification
            )
            print(
                f"{number:4}  {learner:12}  {check['single']:12.5f}  {check['stack']:11.5f}  "
                f"{choice:6}  {scores['single']:12.5f}  {scores['stack']:10.5f}"
            )
            gain = scores["stack"] - scores["single"]
            if not classification:
                gain = -gain
            outcomes["better" if gain > 0 else "worse" if gain < 0 else "equal"] += 1
        print(
            f"Stack on test folds: {outcomes['better']} better, {outcomes['equal']} equal, "
            f"{outcomes['worse']} worse."
        )


if __name__ == "__main__":
    main()
