"""Compare selection against Azure's pinned runtime on identical validation predictions."""

import argparse
import ast
import hashlib
import io
import logging
from collections import Counter
from importlib.metadata import version
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
from sklearn import metrics
from threadpoolctl import threadpool_limits

from flaml_ensemble import CaruanaAutoML, automl
from flaml_ensemble._capture import Fold
from flaml_ensemble.selection import select_ensemble

from .data import DEFAULT_CACHE, TASKS, load_task
from .run import SETTINGS, _write_json

AZURE_VERSION = "1.62.0.post1"
WHEEL_SHA256 = "3847d5603426f63d0ee79355085f2620a4f6c2199168e54853548643b3b36bd5"
SELECTOR_PATH = "azureml/automl/runtime/_ml_engine/ensemble/ensemble_selector.py"
METHODS = {
    "select",
    "_choose_best_model_for_ensemble",
    "_is_ensemble_improving",
    "_get_ensemble_predictions",
    "_get_ensemble_predictions_simple",
    "_get_ensemble_score",
    "_get_model_score",
    "_compute_weights",
}
TOLERANCE = 1e-12


def _load_azure_selector(wheel_path):
    wheel = wheel_path.read_bytes()
    if hashlib.sha256(wheel).hexdigest() != WHEEL_SHA256:
        raise ValueError(
            f"Expected the official Azure runtime {AZURE_VERSION} wheel with SHA-256 {WHEEL_SHA256}"
        )
    with ZipFile(io.BytesIO(wheel)) as archive:
        source = archive.read(SELECTOR_PATH)
    tree = ast.parse(source, filename=SELECTOR_PATH)
    cls = next(
        node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "EnsembleSelector"
    )
    cls.body = [
        node
        for node in cls.body
        if isinstance(node, ast.Assign) or (isinstance(node, ast.FunctionDef) and node.name in METHODS)
    ]
    engine = SimpleNamespace()
    namespace = {
        "Any": Any,
        "List": list,
        "Tuple": tuple,
        "cast": cast,
        "np": np,
        "Counter": Counter,
        "logger": logging.getLogger("azure-extracted-selector"),
        "constants": SimpleNamespace(
            OptimizerObjectives=SimpleNamespace(MAXIMIZE="maximum", MINIMIZE="minimum"),
            Tasks=SimpleNamespace(CLASSIFICATION="classification", REGRESSION="regression"),
        ),
        "Contract": SimpleNamespace(assert_true=_assert_contract),
        "_ml_engine": engine,
    }
    # The digest above pins the only source allowed to reach this AST.
    code = compile(ast.Module(body=[cls], type_ignores=[]), SELECTOR_PATH, "exec")
    exec(code, namespace)  # noqa: S102
    return namespace["EnsembleSelector"], engine, hashlib.sha256(source).hexdigest()


def _assert_contract(value, message, **_):
    assert value, message


def _compare(runtime, label, matrix, folds, fold_score, ids, *, local_score=None, **options):
    azure_class, engine, _ = runtime
    classification = options["classification"]
    maximize = options["maximize"]
    if local_score is None:

        def local_score(prediction):
            start = 0
            scores = []
            for fold in folds:
                end = start + len(fold.target)
                scores.append(fold_score(fold.target, prediction[start:end], fold.weight))
                start = end
            return float(np.mean(scores))

    local = select_ensemble(matrix, local_score, **options)
    rank = sorted(range(len(matrix)), key=lambda index: local_score(matrix[index]), reverse=maximize)
    rank = rank[: options.get("max_candidates", 50)]
    predictions = np.asarray(matrix[rank], dtype=float)
    predictions = np.ascontiguousarray(
        np.moveaxis(predictions, 0, -1) if classification else predictions.T[:, None, :]
    )
    # Azure expects its candidate library already sorted by the individual scores.
    # Populate the same validation state that Azure's prediction collector would build.
    azure = azure_class.__new__(azure_class)
    azure.fitted_models = [None] * len(rank)
    azure.metric = label
    azure.metric_objective = "maximum" if maximize else "minimum"
    azure.task_type = "classification" if classification else "regression"
    azure.model_count = len(rank)
    azure.iterations = options["iterations"]
    azure.class_labels = np.arange(matrix.shape[-1]) if classification else None
    azure.y_transformer = azure.y_min = azure.y_max = None
    azure.y_valid = np.concatenate([fold.target for fold in folds])
    azure.sample_weight_valid = (
        None if folds[0].weight is None else np.concatenate([fold.weight for fold in folds])
    )
    ends = np.cumsum([len(fold.target) for fold in folds]).tolist()
    azure.cross_validate_indices = list(zip([0] + ends[:-1], ends)) if len(folds) > 1 else None
    azure.predictions = predictions
    azure._compute_models_predictions = lambda: None

    def evaluate(target, prediction, metric, *_args, sample_weight=None, **_kwargs):
        if not classification:
            prediction = np.asarray(prediction).reshape(-1)
        return {metric[0]: fold_score(target, prediction, sample_weight)}

    engine.evaluate_classifier = engine.evaluate_regressor = evaluate
    azure_prefix, additions = [], []
    compute_weights = azure._compute_weights
    choose_best = azure._choose_best_model_for_ensemble

    def choose_and_record(*args):
        best, score = choose_best(*args)
        additions.append(best)
        return best, score

    def compute_and_record(ensemble):
        azure_prefix.extend(ensemble)
        return compute_weights(ensemble)

    azure._choose_best_model_for_ensemble = choose_and_record
    azure._compute_weights = compute_and_record
    azure_indices, azure_weights = azure.select()
    azure_score = float(azure._get_ensemble_score(azure_prefix))
    azure_trajectory = list(range(azure.iterations - len(additions))) + additions
    azure_vote = {str(ids[rank[i]]): float(weight) for i, weight in zip(azure_indices, azure_weights)}
    local_vote = {str(ids[i]): float(weight) for i, weight in zip(local.indices, local.weights)}
    traces = ([ids[rank[i]] for i in azure_trajectory], [ids[i] for i in local.trajectory])
    score_delta = local.score - azure_score
    return {
        "label": label,
        "predictions": list(matrix.shape),
        "validation_folds": len(folds),
        "budget": azure.iterations,
        "input_sha256": hashlib.sha256(np.asarray(matrix, dtype="<f8").tobytes()).hexdigest(),
        "azure": {
            "vote": azure_vote,
            "score": azure_score,
            "best_size": len(azure_prefix),
            "trajectory": traces[0],
        },
        "local": {
            "vote": local_vote,
            "score": local.score,
            "best_size": local.best_size,
            "trajectory": traces[1],
        },
        "identical_vote": azure_vote == local_vote,
        "identical_trajectory": traces[0] == traces[1],
        "identical_best_size": len(azure_prefix) == local.best_size,
        "identical_score": score_delta == 0.0,
        "score_delta": score_delta,
        "score_within_tolerance": abs(score_delta) <= TOLERANCE,
    }


def _artificial_cases(runtime):
    result = []

    def check(label, matrix, folds, score, *, maximize=True, classification=False, iterations=15):
        matrix = np.asarray(matrix, dtype=float)
        result.append(
            _compare(
                runtime,
                label,
                matrix,
                folds,
                score,
                list(range(len(matrix))),
                maximize=maximize,
                classification=classification,
                iterations=iterations,
            )
        )

    dummy = [Fold(np.zeros(4), None, None)]
    mean = lambda _target, prediction, _weight: float(np.mean(prediction))
    check("one position", [[1] * 4, [2] * 4, [3] * 4], dummy, mean, iterations=1)
    check("single candidate", [[1] * 4], dummy, mean)
    check("single candidate decimal", [[0.1] * 4], dummy, mean, maximize=False)
    check("negative maximum with boundary", [[-10] * 4, [-10.5] * 4, [-10.51] * 4], dummy, mean)
    check("negative minimum with boundary", [[-10] * 4, [-9.5] * 4, [-9.49] * 4], dummy, mean, maximize=False)
    check("zero maximum with individual tie", [[-1] * 4, [0] * 4, [0] * 4], dummy, mean)
    check("positive minimum with boundary", [[10] * 4, [10.5] * 4, [10.51] * 4], dummy, mean, maximize=False)
    check(
        "repeated winning additions",
        [[-6] * 4, [2] * 4, [8] * 4],
        dummy,
        lambda _target, prediction, _weight: -abs(float(np.mean(prediction))),
    )
    check(
        "non-improving steps",
        [[-2] * 4, [3] * 4],
        dummy,
        lambda _target, prediction, _weight: abs(float(np.mean(prediction))),
        maximize=False,
        iterations=6,
    )
    check(
        "classification row normalization",
        [[[0.9, 0.9], [0.5, 0.5]], [[0.3, 0.1], [0.4, 0.1]]],
        [Fold(np.zeros(2), None, None)],
        lambda _target, prediction, _weight: float(prediction[:, 0].mean()),
        classification=True,
        iterations=2,
    )

    rng = np.random.default_rng(42)
    for i in range(24):
        n_classes = 2 if i % 2 == 0 else 3
        use_cv = i % 4 >= 2
        use_weights = i % 3 == 0
        n_models = 1 + i % 8
        n_rows = n_classes * 16
        y = np.tile(np.arange(n_classes), 16)
        weights = rng.uniform(0.5, 1.5, n_rows) if use_weights else None
        if use_cv:
            boundary = n_classes * 5
            folds = [
                Fold(y[:boundary], None if weights is None else weights[:boundary], None),
                Fold(y[boundary:], None if weights is None else weights[boundary:], None),
            ]
        else:
            folds = [Fold(y, weights, None)]
        predictions = rng.dirichlet(np.ones(n_classes), size=(n_models, n_rows))
        if n_classes == 2:

            def score(target, prediction, weight):
                return metrics.roc_auc_score(target, prediction[:, 1], sample_weight=weight)
        else:

            def score(target, prediction, weight):
                return metrics.log_loss(
                    target, prediction, labels=np.arange(prediction.shape[1]), sample_weight=weight
                )

        check(
            f"random classification seed 42 case {i}",
            predictions,
            folds,
            score,
            maximize=n_classes == 2,
            classification=True,
            iterations=[1, 5, 15][i % 3],
        )

    for i in range(24):
        targets = rng.normal(size=31)
        weights = rng.uniform(0.5, 1.5, len(targets))
        preds = targets + rng.normal(size=(1 + i % 8, len(targets)))
        folds = [Fold(targets[:11], weights[:11], None), Fold(targets[11:], weights[11:], None)]
        check(
            f"random regression seed 42 case {i}",
            preds,
            folds,
            lambda target, prediction, weight: metrics.root_mean_squared_error(
                target, prediction, sample_weight=weight
            ),
            maximize=False,
            iterations=[1, 5, 15][i % 3],
        )
    return result


def _real_case(runtime, task_id, cache_dir):
    name, metric_name = TASKS[task_id]
    X, y, splits, fingerprint = load_task(task_id, cache_dir)
    train = splits[0][0]
    X_train = X.iloc[train].reset_index(drop=True)
    y_train = y[train]
    task = "regression" if metric_name == "rmse" else "classification"
    result = None
    ids = []
    original_log = automl._TrialSearch._log_trial

    def log_trial(search, *args):
        original_log(search, *args)
        ids[:] = [trial.trial_id for trial in search.pool]

    def select_and_compare(matrix, score, **options):
        nonlocal result
        scorer = score.__self__

        def fold_score(target, prediction, weight):
            return scorer.natural(scorer.loss(Fold(target, weight, None), prediction))

        result = _compare(runtime, name, matrix, scorer.folds, fold_score, ids, local_score=score, **options)
        result.update(task_id=task_id, metric=metric_name, fingerprint=fingerprint, outer_fold=0)
        return select_ensemble(matrix, score, **options)

    adapter = CaruanaAutoML()
    with (
        patch.object(automl, "select_ensemble", select_and_compare),
        patch.object(automl._TrialSearch, "_log_trial", log_trial),
    ):
        adapter.fit(X_train, y_train, task=task, metric=metric_name, **SETTINGS)
    assert result is not None
    result.update(trials=adapter.n_trials_, eligible_trials=adapter.n_candidates_)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--wheel", type=Path, required=True, help=f"Official azureml-automl-runtime {AZURE_VERSION} wheel"
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE)
    args = parser.parse_args(argv)
    try:
        runtime = _load_azure_selector(args.wheel)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    with threadpool_limits(limits=1):
        artificial = _artificial_cases(runtime)
        real = [_real_case(runtime, task_id, args.cache_dir) for task_id in TASKS]
    verification_fields = (
        "identical_vote",
        "identical_trajectory",
        "identical_best_size",
        "score_within_tolerance",
    )
    mismatches = [
        case["label"] for case in artificial + real if not all(case[field] for field in verification_fields)
    ]
    output = {
        "azure_runtime": AZURE_VERSION,
        "azure_wheel_sha256": WHEEL_SHA256,
        "azure_source_sha256": runtime[2],
        "azure_methods": sorted(METHODS),
        "settings": SETTINGS,
        "versions": {name: version(name) for name in ("flaml", "numpy", "scikit-learn", "lightgbm")},
        "tolerance": TOLERANCE,
        "artificial": artificial,
        "real": real,
        "mismatches": mismatches,
    }
    _write_json(args.output, output)
    print(f"Compared {len(artificial)} artificial matrices and {len(real)} FLAML task matrices")
    if mismatches:
        print(f"Selector discrepancies in {len(mismatches)} cases: {', '.join(mismatches)}")
    return int(bool(mismatches))


if __name__ == "__main__":
    raise SystemExit(main())
