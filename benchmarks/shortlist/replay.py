"""Measure fresh additional holdout fits for requested trial positions."""

from math import fsum
from numbers import Integral
from time import perf_counter

import numpy as np
from flaml.automl.ml import train_estimator
from flaml.automl.task.factory import task_factory

from flaml_ensemble._capture import ValidationMetric
from flaml_ensemble.voting import aligned_proba

from ..independent_data import _hash_array
from ..run import _digest
from ..study105.repeat import _prepare, _splits


class Replay:
    """Fit each requested trial on both study105 holdouts and cache its measured cost."""

    def __init__(self, frame, target, metric, trace, seed):
        started = perf_counter()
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

        self._task = task_factory("regression" if classes is None else "classification", frame, target)
        self._scorer = ValidationMetric(metric, classes, 1)
        self._partitions = []
        self.splits = []
        self.split_seeds = []
        for train, valid, split_seed in _splits(target, classes, seed):
            self._partitions.append(_prepare(frame, target, train, valid, self._task))
            self.splits.append(_digest([_hash_array(train), _hash_array(valid)]))
            self.split_seeds.append(split_seed)
        self.preparation = perf_counter() - started

        self._trace = tuple(trace)
        self._cache = {}
        self.times = {}

    def _fit(self, index):
        learner, _, config = self._trace[index]
        classes = self._scorer.classes
        results = []
        started = perf_counter()
        for x_train, y_train, x_valid, fold in self._partitions:
            model, _ = train_estimator(
                config, x_train, y_train, self._task, learner, n_jobs=1, fit_kwargs={"is_retrain": True}
            )
            pred = (
                np.asarray(model.predict(x_valid), dtype=float)
                if classes is None
                else aligned_proba(model, x_valid, classes)
            )
            loss = self._scorer.loss(fold, pred)
            if not np.isfinite(loss):
                raise ValueError(f"Non-finite repeated validation loss for trial index {index}")
            results.append((pred, float(loss)))
        self.times[index] = perf_counter() - started
        self._cache[index] = results

    def get(self, indices):
        """Return the requested trials in order and charge their full recorded costs."""
        indices = tuple(indices)
        if any(
            not isinstance(i, Integral) or isinstance(i, bool) or not 0 <= i < len(self._trace)
            for i in indices
        ):
            raise ValueError("Replay indices must be integer positions in the trial trace")
        if len(set(indices)) != len(indices):
            raise ValueError("Duplicate replay indices")
        indices = tuple(map(int, indices))
        for index in indices:
            if index not in self._cache:
                self._fit(index)

        classes = self._scorer.classes
        class_axis = () if classes is None else (len(classes),)
        blocks = []
        for split, (_, _, _, fold) in enumerate(self._partitions):
            if indices:
                predictions, losses = zip(*(self._cache[i][split] for i in indices), strict=True)
                pred = np.stack(predictions)
            else:
                pred, losses = np.empty((0, len(fold.target), *class_axis)), ()
            blocks.append((pred, fold.target.copy(), np.asarray(losses)))
        return blocks, self.preparation + fsum(self.times[i] for i in indices)

    def verify(self, extra):
        """Assert parity for requested positions present in the archived replay prefix."""
        np.testing.assert_array_equal(self.splits, extra["splits"])
        np.testing.assert_array_equal(self.split_seeds, extra["split_seeds"])
        blocks = extra["blocks"]
        archived_count = len(blocks[0][0])
        overlap = [i for i in self._cache if i < archived_count]
        for split, (partition, (predictions, target, losses)) in enumerate(
            zip(self._partitions, blocks, strict=True)
        ):
            np.testing.assert_array_equal(partition[3].target, target)
            if len(predictions) != archived_count or len(losses) != archived_count:
                raise AssertionError("Archived replay splits have different trial counts")
            for index in overlap:
                pred, loss = self._cache[index][split]
                np.testing.assert_allclose(pred, predictions[index], rtol=0, atol=1e-12, equal_nan=False)
                np.testing.assert_allclose(loss, losses[index], rtol=0, atol=1e-12, equal_nan=False)
        return len(overlap)
