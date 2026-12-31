"""Replay effective FLAML trial configurations on two additional holdouts."""

from time import perf_counter

import numpy as np
from flaml.automl.data import DataTransformer
from flaml.automl.ml import train_estimator
from flaml.automl.task.factory import task_factory
from sklearn.model_selection import train_test_split

from flaml_ensemble._capture import Fold, ValidationMetric
from flaml_ensemble.voting import aligned_proba

from ..independent_data import _hash_array
from ..run import _digest


def _splits(target, classes, seed):
    rows = np.arange(len(target))
    stratify = target if classes is not None else None
    previous = None
    for child in np.random.SeedSequence(seed).spawn(2):
        rng = np.random.default_rng(child)
        for _ in range(32):
            split_seed = int(rng.integers(2**32))
            train, valid = train_test_split(rows, test_size=0.2, stratify=stratify, random_state=split_seed)
            membership = np.sort(valid)
            if not np.array_equal(membership, previous):
                previous = membership
                break
        else:
            raise RuntimeError("Could not draw two different validation partitions")
        if classes is not None and (
            not np.array_equal(np.unique(target[train]), classes)
            or not np.array_equal(np.unique(target[valid]), classes)
        ):
            raise ValueError("Every class must occur in both partitions of a repeated split")
        yield train, valid, split_seed


def _prepare(frame, target, train, valid, task):
    x_train = frame.iloc[train].reset_index(drop=True)
    x_valid = frame.iloc[valid].reset_index(drop=True)
    for column in x_train.select_dtypes(include="category"):
        x_train[column] = x_train[column].cat.remove_unused_categories()
    transformer = DataTransformer()
    x_train, y_train = transformer.fit_transform(x_train, target[train], task)
    if x_train.shape[1]:
        x_valid = transformer.transform(x_valid)
    else:
        # A predictor may vary only in validation. Fit an intercept-only model
        # when FLAML drops every predictor based on the training partition.
        x_train = x_train.assign(constant=0.0)
        x_valid = x_valid.iloc[:, :0].assign(constant=0.0)
    return x_train, y_train, x_valid, Fold(target[valid], None, None)


def repeat_blocks(frame, target, metric, trace, seed, ceiling):
    """Record both fits for each trial, then check the cumulative time ceiling."""
    begin = perf_counter()
    if len(trace) < 15:
        raise ValueError("Repeated validation requires at least 15 trials in the trace")
    if metric not in {"roc_auc", "log_loss", "rmse"}:
        raise ValueError(f"Unsupported repeated validation metric {metric!r}")
    target = np.asarray(target)
    if target.shape != (len(frame),):
        raise ValueError("Target must contain one value per training row")
    classes = None if metric == "rmse" else np.unique(target)
    if classes is not None and (len(classes) < 2 or not np.array_equal(classes, np.arange(len(classes)))):
        raise ValueError("Classification targets must be encoded as consecutive class indices")
    if metric == "roc_auc" and len(classes) != 2:
        raise ValueError("ROC AUC requires two classes")

    task = task_factory("regression" if classes is None else "classification", frame, target)
    scorer = ValidationMetric(metric, classes, 1)
    partitions, fingerprints, split_seeds = [], [], []
    for train, valid, split_seed in _splits(target, classes, seed):
        partitions.append(_prepare(frame, target, train, valid, task))
        fingerprints.append(_digest([_hash_array(train), _hash_array(valid)]))
        split_seeds.append(split_seed)

    predictions = [[], []]
    losses = [[], []]
    times = []
    for learner, _, config in trace:
        for i, (x_train, y_train, x_valid, fold) in enumerate(partitions):
            model, _ = train_estimator(
                config, x_train, y_train, task, learner, n_jobs=1, fit_kwargs={"is_retrain": True}
            )
            pred = (
                np.asarray(model.predict(x_valid), dtype=float)
                if classes is None
                else aligned_proba(model, x_valid, classes)
            )
            loss = scorer.loss(fold, pred)
            if not np.isfinite(loss):
                raise ValueError(f"Non-finite repeated validation loss for trial {len(times) + 1}")
            predictions[i].append(pred)
            losses[i].append(float(loss))
        times.append(perf_counter() - begin)
        if len(times) >= 15 and times[-1] >= ceiling:
            break

    return {
        "blocks": [
            (np.stack(pred), partition[3].target, np.asarray(block_loss))
            for partition, pred, block_loss in zip(partitions, predictions, losses, strict=True)
        ],
        "times": times,
        "splits": fingerprints,
        "split_seeds": split_seeds,
    }
