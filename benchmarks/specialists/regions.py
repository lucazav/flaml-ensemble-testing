"""Find a two-region partition using differences in candidate validation errors."""

import numpy as np
from sklearn.model_selection import KFold


def choose_partition(X, pred, target, classes, metric):
    """Choose one feature and percentile using validation rows only.

    Within the validation sample, use three-fold cross-fitting to screen
    candidate splits by the forecast error of the best model on each side.
    This is internal tuning, separate from the final outer test folds.
    """
    if metric == "rmse":
        loss = (pred - target[None, :]) ** 2
    elif metric == "roc_auc":
        loss = (pred[:, :, 1] - (target == classes[1])[None, :]) ** 2
    else:
        truth = np.searchsorted(classes, target)
        loss = -np.log(np.clip(pred[:, np.arange(len(target)), truth], np.finfo(float).eps, 1))
    assert len(X) == len(target)
    options = []
    masks = []
    for name in X.select_dtypes(include="number").columns:
        values = X[name].to_numpy(dtype=float)
        if not np.isfinite(values).all() or len(np.unique(values)) < 10:
            continue
        for quantile in (0.25, 0.50, 0.75):
            cut = np.quantile(values, quantile)
            mask = values <= cut
            if min(mask.sum(), (~mask).sum()) < 60:
                continue
            if classes is not None and any(
                min(np.sum(target[mask] == c), np.sum(target[~mask] == c)) < 5 for c in classes
            ):
                continue
            masks.append(mask)
            options.append((name, float(cut), quantile))
    if not options:
        return None
    left = np.stack(masks).astype(float)
    cols = np.arange(len(options))
    gains = np.zeros(len(options))
    for train, valid in KFold(3, shuffle=True, random_state=701).split(target):
        train_left = loss[:, train] @ left[:, train].T
        train_total = loss[:, train].sum(axis=1)
        idx_left = train_left.argmin(axis=0)
        idx_right = (train_total[:, None] - train_left).argmin(axis=0)
        valid_left = loss[:, valid] @ left[:, valid].T
        valid_total = loss[:, valid].sum(axis=1)
        split_loss = valid_left[idx_left, cols] + valid_total[idx_right] - valid_left[idx_right, cols]
        gains += valid_total[train_total.argmin()] - split_loss
    best = int(gains.argmax())
    return options[best] if gains[best] > 1e-10 else None
