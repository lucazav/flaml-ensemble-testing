"""Fit and deploy a smooth, regularized gate over a vote's active members."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.optimize import minimize
from scipy.special import softmax
from sklearn.model_selection import KFold, StratifiedKFold

from .voting import _row_count, aligned_proba

_EPS = np.finfo(float).eps
_SPLITS = 3
_CLIP = 8.0


def _numeric_values(X, positions):
    if hasattr(X, "iloc"):
        return X.iloc[:, positions].to_numpy(dtype=float, na_value=np.nan)
    if sparse.issparse(X):
        return X.tocsr()[:, positions].toarray().astype(float, copy=False)
    return np.asarray(X)[:, positions].astype(float, copy=False)


def _missing_fraction(X):
    if X.shape[1] == 0:
        return np.zeros(_row_count(X))
    if sparse.issparse(X):
        entries = X.tocoo(copy=False)
        missing = np.bincount(entries.row, weights=pd.isna(entries.data), minlength=X.shape[0])
        return missing / X.shape[1]
    if hasattr(X, "isna"):
        return X.isna().mean(axis=1).to_numpy()
    return np.asarray(pd.isna(X)).mean(axis=1)


@dataclass(frozen=True)
class _InputReference:
    positions: np.ndarray
    center: np.ndarray
    scale: np.ndarray

    @classmethod
    def fit(cls, X):
        if X is None or len(getattr(X, "shape", ())) != 2 or not _row_count(X):
            return None
        if hasattr(X, "dtypes"):
            positions = [
                i
                for i, dtype in enumerate(X.dtypes)
                if pd.api.types.is_numeric_dtype(dtype) and not pd.api.types.is_complex_dtype(dtype)
            ]
        else:
            positions = range(X.shape[1]) if X.dtype.kind in "bfiu" else ()
        positions = np.asarray(positions[:16], dtype=int)
        values = _numeric_values(X, positions) if len(positions) else np.empty((_row_count(X), 0))
        finite = np.isfinite(values)
        counts = np.maximum(1, finite.sum(axis=0))
        center = np.where(finite, values, 0).sum(axis=0) / counts
        deviations = np.where(finite, values - center, 0)
        scale = np.sqrt(np.square(deviations).sum(axis=0) / counts)
        keep = np.isfinite(center) & np.isfinite(scale) & (scale > 0)
        return cls(positions[keep], center[keep], scale[keep])

    def signals(self, X):
        missing = _missing_fraction(X)
        if not len(self.positions):
            return missing[:, None]
        values = _numeric_values(X, self.positions)
        finite = np.isfinite(values)
        centered = (np.where(finite, values, self.center) - self.center) / self.scale
        centered = np.clip(centered, -_CLIP, _CLIP)
        distance = np.sqrt(np.square(centered).sum(axis=1) / np.maximum(1, finite.sum(axis=1)))
        # Signed coordinates let a smooth gate distinguish opposite sides of the reference.
        return np.column_stack((missing, distance, centered[:, :3]))


def _combine(predictions, weights):
    """Use member order for arithmetic and normalize the combined probabilities."""
    classification = predictions.ndim == 3
    output = np.zeros(predictions.shape[1:])
    for i, prediction in enumerate(predictions):
        contribution = weights[:, i]
        if classification:
            contribution = contribution[:, None]
        output += contribution * prediction
    if classification:
        output /= output.sum(axis=1, keepdims=True)
    return output


def _prediction_signals(predictions, global_prediction):
    classification = predictions.ndim == 3
    member_values = predictions
    if classification:
        member_values = predictions / predictions.sum(axis=2, keepdims=True)
    # Sum in member order so the dispersion is independent of batch strides.
    mean = sum(member_values) / len(member_values)
    variance = sum(np.square(member - mean) for member in member_values) / len(member_values)
    spread = np.ptp(member_values, axis=0)
    dispersion = np.sqrt(variance)
    if not classification:
        return np.column_stack((global_prediction, spread, dispersion))
    leaders = np.partition(global_prediction, -2, axis=1)[:, -2:]
    confidence = leaders[:, 1]
    signals = [spread.mean(axis=1), dispersion.mean(axis=1), confidence, confidence - leaders[:, 0]]
    if global_prediction.shape[1] == 2:
        signals.append(global_prediction[:, 1])
    return np.column_stack(signals)


def _design(signals, column, center, scale):
    return np.clip((signals[:, column] - center) / scale, -_CLIP, _CLIP)


@dataclass(frozen=True)
class _Gate:
    base: np.ndarray
    reference: _InputReference | None
    columns: np.ndarray
    center: np.ndarray
    scale: np.ndarray
    coefficients: np.ndarray

    def from_signals(self, signals):
        design = _design(signals, self.columns, self.center, self.scale)
        good = np.isfinite(design).all(axis=1)
        # A fixed-axis contraction produces the same result for a single row
        # or for that row in a larger batch.
        logits = np.einsum("rf,fm->rm", design[good], self.coefficients, optimize=False)
        weights = np.broadcast_to(self.base, (len(signals), len(self.base))).copy()
        weights[good] = softmax(logits + np.log(self.base), axis=1)
        return weights

    def row_weights(self, predictions, frames):
        constant = np.broadcast_to(self.base, (predictions.shape[1], len(self.base)))
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            signals = _signals(predictions, _combine(predictions, constant), frames, self.reference)
            return self.from_signals(signals)

    def validation_prediction(self, active_predictions, frames):
        """Apply the final gate to recorded rows in their original order."""
        return _combine(active_predictions, self.row_weights(active_predictions, frames))


def _signals(predictions, global_prediction, frames, reference):
    signals = _prediction_signals(predictions, global_prediction)
    if reference is not None:
        input_signals = np.concatenate([reference.signals(frame) for frame in frames])
        signals = np.column_stack((signals, input_signals))
    return signals


def _normalized_weights(indices, group, sample_weight, n_folds):
    weight = sample_weight[indices]
    fold = group[indices]
    mass = np.bincount(fold, weights=weight, minlength=n_folds)
    if not np.isfinite(mass).all() or np.any(mass <= 0):
        raise ValueError("each validation fold needs positive weight in every gate training split")
    return (weight / mass[fold]) / n_folds


def _fit_model(signals, primary, masses, weight, base, reference, penalty):
    center = signals.mean(axis=0)
    scale = signals.std(axis=0)
    # Near-constant columns can otherwise amplify rounding noise into a signal.
    columns = scale > 16 * _EPS * np.maximum(np.abs(center), scale)
    if not columns.any():
        raise ValueError("row signals are constant")
    center, scale = center[columns], scale[columns]
    design = _design(signals, columns, center, scale)
    shape = (design.shape[1], len(base))
    log_base = np.log(base)
    if masses is None:
        absolute_scale = np.max(np.abs(primary))
        if absolute_scale == 0:
            raise ValueError("validation predictions already have zero residuals")
        primary = primary / absolute_scale
        base_residual = primary @ base
        scale_residual = np.sqrt(weight @ np.square(base_residual))
        primary = primary / max(scale_residual, 1e-6)

    def objective(parameters):
        coefficients = parameters.reshape(shape)
        row_weights = softmax(design @ coefficients + log_base, axis=1)
        combined = np.einsum("rm,rm->r", row_weights, primary)
        if masses is None:
            row_loss = 0.5 * np.square(combined)
            derivative = combined[:, None] * primary
        else:
            total_mass = np.einsum("rm,rm->r", row_weights, masses)
            probability = combined / total_mass
            row_loss = -np.log(np.clip(probability, _EPS, 1 - _EPS))
            interior = (probability > _EPS) & (probability < 1 - _EPS)
            derivative = masses / total_mass[:, None] - primary / np.where(interior, combined, 1)[:, None]
            derivative[~interior] = 0
        average_derivative = np.einsum("rm,rm->r", row_weights, derivative)
        logits_derivative = row_weights * (derivative - average_derivative[:, None])
        gradient = design.T @ (weight[:, None] * logits_derivative) + penalty * coefficients
        loss = weight @ row_loss + (penalty / 2) * np.square(parameters).sum()
        return float(loss), gradient.ravel()

    result = minimize(
        objective, np.zeros(np.prod(shape)), method="L-BFGS-B", jac=True, options={"maxiter": 100}
    )
    if not result.success or not np.isfinite(result.fun) or not np.isfinite(result.x).all():
        raise ValueError("gate optimization failed to find a finite solution")
    return _Gate(base, reference, columns, center, scale, result.x.reshape(shape))


def _improved(candidate, base, maximize):
    gain = (candidate - base) if maximize else (base - candidate)
    return np.isfinite(candidate) and gain > max(1e-12, 1e-6 * abs(base))


def fit_gate(predictions, metric, weights, validation_frames, training_x, *, penalty, seed):
    """Fit a conditional vote and require an out-of-fold gain on the native metric.

    The gate uses clipped log loss for classification and scaled squared error
    for regression. The comparison scores every held-out row in its original
    validation fold, using the same sample weights as the fixed vote.
    """
    predictions = np.asarray(predictions, dtype=float)
    weights = np.asarray(weights, dtype=float)
    classification = metric.classes is not None
    diagnostics = {
        "applied": False,
        "optimized_metric": "log_loss" if classification else "mse",
        "validation_metric": metric.metric,
    }

    def fallback(reason):
        return None, {**diagnostics, "reason": reason}

    if weights.ndim == 1 and len(weights) == 1:
        return fallback("a conditional vote needs at least two active members")
    if (
        predictions.ndim != (3 if classification else 2)
        or weights.shape != (len(predictions),)
        or not len(weights)
        or not np.isfinite(weights).all()
        or np.any(weights <= 0)
        or not np.isfinite(predictions).all()
    ):
        return fallback("invalid active predictions or vote weights")
    if predictions.shape[1] < max(36, 4 * len(weights)) or not metric.folds:
        return fallback("insufficient validation rows for a cross-fitted gate")
    if not np.isfinite(penalty) or penalty <= 0:
        return fallback("the conditional gate requires a finite positive penalty")

    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            reference = _InputReference.fit(training_x)
            lengths = [len(fold.target) for fold in metric.folds]
            if sum(lengths) != predictions.shape[1] or (
                reference is not None and [_row_count(frame) for frame in validation_frames] != lengths
            ):
                return fallback("validation features and predictions are not aligned with the folds")
            target = np.concatenate([fold.target for fold in metric.folds])
            scaled = weights / weights.max()
            base = scaled / scaled.sum()
            baseline = _combine(predictions, np.broadcast_to(base, (len(target), len(base))))
            base_score = float(metric.score(baseline))
            if not np.isfinite(base_score):
                return fallback("the fixed vote has a nonfinite validation score")
            diagnostics["base_score"] = base_score
            signals = _signals(predictions, baseline, validation_frames, reference)
            group = np.repeat(np.arange(len(lengths)), lengths)
            sample_weight = np.concatenate(
                [
                    np.ones(size) if fold.weight is None else fold.weight
                    for size, fold in zip(lengths, metric.folds)
                ]
            )
            if np.any(sample_weight < 0) or not np.isfinite(sample_weight).all():
                return fallback("invalid validation sample weights")

            masses = None
            if classification:
                positions = {value: i for i, value in enumerate(metric.classes)}
                if (
                    predictions.shape[2] != len(positions)
                    or np.any(predictions < 0)
                    or any(value not in positions for value in target)
                ):
                    return fallback("invalid validation classes or probabilities")
                classes = np.asarray([positions[value] for value in target])
                counts = np.unique(classes, return_counts=True)[1]
                if len(counts) < 2 or counts.min() < _SPLITS:
                    return fallback("insufficient validation examples per class for cross-fitting")
                primary = predictions[:, np.arange(len(target)), classes].T
                masses = predictions.sum(axis=2).T
                splitter = StratifiedKFold(n_splits=_SPLITS, shuffle=True, random_state=seed)
                splits = splitter.split(signals, classes)
            else:
                primary = predictions.T - target[:, None]
                splitter = KFold(n_splits=_SPLITS, shuffle=True, random_state=seed)
                splits = splitter.split(signals)

            def train(rows):
                row_mass = _normalized_weights(rows, group, sample_weight, len(lengths))
                return _fit_model(
                    signals[rows],
                    primary[rows],
                    None if masses is None else masses[rows],
                    row_mass,
                    base,
                    reference,
                    penalty,
                )

            held_out = np.empty_like(baseline)
            for fit, test in splits:
                model = train(fit)
                held_out[test] = _combine(predictions[:, test], model.from_signals(signals[test]))
            cross_fitted = float(metric.score(held_out))
            diagnostics["cross_fitted_score"] = cross_fitted if np.isfinite(cross_fitted) else None
            diagnostics["cross_fitted_splits"] = _SPLITS
            if not _improved(cross_fitted, base_score, metric.maximize):
                return fallback("no measurable cross-fitted validation gain")

            model = train(np.arange(len(target)))
            fitted = float(metric.score(model.validation_prediction(predictions, validation_frames)))
            diagnostics["fitted_score"] = fitted if np.isfinite(fitted) else None
            if not _improved(fitted, base_score, metric.maximize):
                return fallback("the final gate did not improve the validation score")
            return model, {**diagnostics, "applied": True, "signal_count": len(model.center)}
    except (FloatingPointError, ValueError, np.linalg.LinAlgError) as error:
        return fallback(f"could not fit a finite conditional gate ({error})")


class ConditionalVote:
    """A weighted vote whose active members have continuously varying weights."""

    def __init__(self, base, gate):
        self.estimators = base.estimators
        self.weights = base.weights
        self.gate = gate
        if hasattr(base, "classes_"):
            self.classes_ = base.classes_

    def _predictions(self, X):
        if hasattr(self, "classes_"):
            return np.stack([aligned_proba(model, X, self.classes_) for model in self.estimators])
        predictions = np.stack([np.asarray(model.predict(X), dtype=float) for model in self.estimators])
        if predictions.shape != (len(self.estimators), _row_count(X)) or not np.isfinite(predictions).all():
            raise ValueError("predict output must be a finite vector matching the input rows")
        return predictions

    def row_weights(self, X):
        """Return one row of weights per observation in member order."""
        return self.gate.row_weights(self._predictions(X), [X])

    def predict_proba(self, X):
        if not hasattr(self, "classes_"):
            raise AttributeError("predict_proba is available only for classification")
        return self.gate.validation_prediction(self._predictions(X), [X])

    def predict(self, X):
        if hasattr(self, "classes_"):
            return self.classes_[self.predict_proba(X).argmax(axis=1)]
        return self.gate.validation_prediction(self._predictions(X), [X])
