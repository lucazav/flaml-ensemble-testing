"""Prediction with a weighted vote of already fitted estimators."""

import numpy as np


def _class_positions(classes):
    classes = np.asarray(classes)
    if classes.ndim != 1 or not classes.size:
        raise ValueError("classes must be a nonempty one-dimensional array")
    positions = {label: index for index, label in enumerate(classes)}
    if len(positions) != len(classes):
        raise ValueError("classes must be unique")
    return positions


def _row_count(X):
    return X.shape[0] if hasattr(X, "shape") else len(X)


def aligned_proba(estimator, X, classes):
    """Align probability columns to the requested classes and zero-pad absent classes."""
    positions = _class_positions(classes)
    model_classes = _class_positions(estimator.classes_)
    try:
        columns = [positions[label] for label in model_classes]
    except KeyError as error:
        raise ValueError(f"estimator class {error.args[0]!r} is absent from classes") from error

    prediction = np.asarray(estimator.predict_proba(X), dtype=float)
    if prediction.shape != (_row_count(X), len(model_classes)):
        raise ValueError("predict_proba output shape must match input rows and estimator classes")
    if not np.isfinite(prediction).all() or (prediction < 0).any() or not (prediction > 0).any(axis=1).all():
        raise ValueError("predict_proba must return finite nonnegative values with positive row mass")

    aligned = np.zeros((prediction.shape[0], len(positions)))
    aligned[:, columns] = prediction
    return aligned


class WeightedVote:
    """Combine prefitted estimators, using class order to break prediction ties."""

    def __init__(self, estimators, weights, *, classes=None):
        self.estimators = tuple(estimators)
        weights = np.asarray(weights, dtype=float)
        if not self.estimators or weights.shape != (len(self.estimators),):
            raise ValueError("provide at least one estimator and one weight per estimator")
        if not np.isfinite(weights).all() or (weights < 0).any() or not (weights > 0).any():
            raise ValueError("weights must be finite and nonnegative with positive total weight")
        scaled = weights / weights.max()
        self.weights = scaled / scaled.sum()

        if classes is not None:
            self.classes_ = np.array(classes, copy=True)
            _class_positions(self.classes_)

    def predict_proba(self, X):
        """Return the weighted probabilities in canonical class order."""
        if not hasattr(self, "classes_"):
            raise AttributeError("predict_proba is available only for classification")
        total = np.zeros((_row_count(X), len(self.classes_)))
        for estimator, weight in zip(self.estimators, self.weights):
            if weight:
                total += weight * aligned_proba(estimator, X, self.classes_)
        return total / total.sum(axis=1, keepdims=True)

    def predict(self, X):
        """Return the most probable class or the weighted regression prediction."""
        if hasattr(self, "classes_"):
            return self.classes_[self.predict_proba(X).argmax(axis=1)]

        total = np.zeros(_row_count(X))
        for estimator, weight in zip(self.estimators, self.weights):
            if not weight:
                continue
            prediction = np.asarray(estimator.predict(X), dtype=float)
            if prediction.shape != total.shape or not np.isfinite(prediction).all():
                raise ValueError("predict must return a finite vector matching the input rows")
            total += weight * prediction
        return total
