"""Capture FLAML's validation predictions before each fitted learner is released."""

import logging
import pickle
from dataclasses import dataclass
from statistics import median
from time import perf_counter

import numpy as np
from flaml.automl.ml import metric_loss_score

from .voting import aligned_proba

_LOGGER = logging.getLogger(__name__)
_LABEL_METRICS = {"accuracy", "macro_f1", "micro_f1"}


@dataclass
class Fold:
    target: np.ndarray
    weight: np.ndarray | None
    index: np.ndarray | None


class ValidationMetric:
    """A FLAML custom metric and a scorer for exactly the same validation folds.

    FLAML calls this once per fold in its local, sequential execution path.
    Classification labels have already been encoded by its DataTransformer.
    """

    def __init__(self, metric, classes, n_folds, *, profile=False, capture_features=False):
        self.metric = metric
        self.classes = classes
        self.n_folds = n_folds
        self.maximize = metric in {"roc_auc", "accuracy", "r2", "macro_f1", "micro_f1", "ap"}
        self.folds = []
        self.pending = []
        self.profile = profile
        self.capture_features = capture_features
        self.features = []
        self.profile_samples = []

    def _profile_member(self, estimator, X, started):
        """One warm row, measured on the fitted validation estimator before cleanup."""
        row = X.iloc[:1] if hasattr(X, "iloc") else X[:1]

        def predict():
            if self.classes is None:
                return estimator.predict(row)
            return aligned_proba(estimator, row, self.classes)

        predict()
        durations = []
        for _ in range(3):
            start = perf_counter()
            predict()
            durations.append(perf_counter() - start)
        size = len(pickle.dumps(estimator, protocol=5))
        self.profile_samples.append((1000 * median(durations), size, perf_counter() - started))

    def finish_profile(self, trial_time):
        """A per-fold estimate, independent of how many validation folds were requested."""
        samples, self.profile_samples = self.profile_samples, []
        if not self.profile or len(samples) != self.n_folds:
            return None
        return {
            "latency_ms": float(median(x[0] for x in samples)),
            "bytes": int(max(x[1] for x in samples)),
            # Remove scoring and profiling from the trial clock. Fold setup
            # and FLAML scheduling can still contribute to this estimate.
            "refit_seconds": float(max(0.0, trial_time - sum(x[2] for x in samples)) / self.n_folds),
        }

    def natural(self, loss):
        return float(1 - loss if self.maximize else loss)

    def loss(self, fold, predictions):
        if self.metric in ("roc_auc", "ap"):
            predictions = predictions[:, 1]
        elif self.metric in _LABEL_METRICS:
            predictions = self.classes[predictions.argmax(axis=1)]
        return metric_loss_score(
            self.metric, predictions, fold.target, labels=self.classes, sample_weight=fold.weight
        )

    def __call__(
        self,
        X_val,
        y_val,
        estimator,
        labels,
        X_train,
        y_train,
        weight_val,
        weight_train,
        config,
        groups_val,
        groups_train,
    ):
        position = len(self.pending)
        if position >= self.n_folds:
            raise RuntimeError("Unexpected extra fold. Check FLAML's trial callback order.")
        fold = Fold(
            np.asarray(y_val),
            None if weight_val is None else np.asarray(weight_val),
            np.asarray(X_val.index) if hasattr(X_val, "index") else None,
        )
        if position == len(self.folds):
            self.folds.append(fold)
            if self.capture_features:
                self.features.append(X_val)
        else:
            reference = self.folds[position]
            if not (
                np.array_equal(reference.target, fold.target)
                and np.array_equal(reference.weight, fold.weight)
                and np.array_equal(reference.index, fold.index)
            ):
                raise RuntimeError("Validation rows or weights changed between trials.")

        started = perf_counter()
        try:
            if self.classes is not None:
                pred = aligned_proba(estimator, X_val, self.classes)
            else:
                pred = np.asarray(estimator.predict(X_val), dtype=float)
                if pred.shape != fold.target.shape or not np.isfinite(pred).all():
                    raise ValueError("Expected one finite prediction per validation row.")
            # Some classifiers have a decision rule different from probability
            # argmax. Preserve FLAML's native search objective for those models.
            labels_pred = estimator.predict(X_val) if self.metric in _LABEL_METRICS else None
            elapsed = perf_counter() - started
            if labels_pred is None:
                loss = self.loss(fold, pred)
            else:
                loss = metric_loss_score(
                    self.metric, labels_pred, fold.target, labels=self.classes, sample_weight=fold.weight
                )
            if not np.isfinite(loss):
                raise ValueError("Non-finite validation loss.")
        except ValueError as error:
            # Keep the fold slot so the next callback is checked against the
            # correct validation rows. A failed fold disqualifies the trial.
            _LOGGER.warning("Discarding invalid trial for %s: %s", type(estimator).__name__, error)
            elapsed = perf_counter() - started
            pred, loss = None, np.inf
        if self.profile and pred is not None:
            self._profile_member(estimator, X_val, started)
        self.pending.append(pred)
        return float(loss), {"pred_time": elapsed / len(fold.target)}

    def finish_trial(self, valid):
        pending, self.pending = self.pending, []
        if not valid or any(pred is None for pred in pending):
            return None
        if len(pending) != self.n_folds:
            raise RuntimeError(f"Expected {self.n_folds} validation folds, received {len(pending)}.")
        return np.concatenate(pending, axis=0)

    def score(self, predictions):
        # Match FLAML's unweighted mean of fold losses, including for AUC and RMSE.
        start = 0
        total = 0.0
        for fold in self.folds:
            end = start + len(fold.target)
            total += self.loss(fold, predictions[start:end])
            start = end
        if start != len(predictions):
            raise ValueError("Prediction length does not match the recorded folds.")
        return self.natural(total / len(self.folds))
