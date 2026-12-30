"""Measure native stacks and trace FLAML trial libraries for prefix replay."""

import argparse
import json
import multiprocessing as mp
import os
import pickle
import warnings
from copy import deepcopy
from pathlib import Path
from statistics import median
from time import perf_counter

import flaml
import numpy as np
import pandas as pd
from flaml import AutoML, tune
from sklearn.preprocessing import LabelEncoder

from flaml_ensemble._capture import ValidationMetric
from flaml_ensemble._starts import LEARNERS, matches_start, starting_points
from flaml_ensemble.automl import _plain_config
from flaml_ensemble.voting import aligned_proba

from .. import independent_data
from ..run import SETTINGS, THREAD_ENV, _digest, _stack_metadata

ROOT = Path(".cache/specialists")
OUT = Path("results/specialists")
CASES = [(fold, seed) for fold in (0, 5) for seed in (42, 137, 2026)]
STARTS = {0: None, 3: "cost-three", 6: "cost-six"}
PANEL = {}


def settings(kind, seed, size, limit):
    options = SETTINGS | {
        "estimator_list": list(LEARNERS),
        "max_iter": limit,
        "seed": seed,
        "task": "regression" if kind == "regression" else "classification",
        "log_type": "all",
        "hpo_method": "cfo",
        "featurization": "off",
        "custom_hp": {
            name: {
                "n_estimators": {"domain": tune.lograndint(4, 129), "init_value": 4, "low_cost_init_value": 4}
            }
            for name in LEARNERS
        },
    }
    if size:
        options["starting_points"] = starting_points(STARTS[size], kind, limit, LEARNERS, options)
    return options


class AuditSearch(AutoML):
    """Check the dispatch before early stopping changes the effective parameters."""

    def run(self, X, y, info, seed, size, limit):
        args = settings(info["kind"], seed, size, limit)
        self.initial = deepcopy(args.get("starting_points", {}))
        self.prefix = size
        self.trace = []
        self.clock = perf_counter()
        self.fit(X, y, **(args | self.extra))
        self.elapsed = perf_counter() - self.clock
        if not max(size, 15) <= len(self.trace) == self.modelcount <= limit:
            raise RuntimeError(f"Unexpected trial count {len(self.trace)} vs {self.modelcount}")

    def _update_search_state(self, search_state, result, time_used):
        index = len(self.trace)
        name = LEARNERS[index % 3]
        if self._search_states[name] is not search_state:
            raise RuntimeError("Unexpected learner order")
        config = _plain_config(result["config"])
        if index < self.prefix and not matches_start(self.initial[name][index // 3], config):
            raise RuntimeError(f"Starting configuration changed for trial {index}")
        super()._update_search_state(search_state, result, time_used)
        if not np.isfinite(search_state.val_loss):
            raise ValueError(f"Invalid trial {index}")
        self.trace.append((name, config, _plain_config(search_state.config)))

    def _search_sequential(self):
        super()._search_sequential()
        self.search_seconds = perf_counter() - self.clock


class Capture(ValidationMetric):
    def __init__(self, metric, classes, n_folds):
        super().__init__(metric, classes, n_folds)
        self.frames = []

    def __call__(self, X_val, *args, **kwargs):
        if len(self.frames) < self.n_folds:
            self.frames.append(X_val)
        return super().__call__(X_val, *args, **kwargs)


def measured_prediction(fn, X):
    prediction = fn(X)
    row = X.iloc[:1]
    fn(row)
    samples = []
    for _ in range(3):
        start = perf_counter()
        fn(row)
        samples.append(perf_counter() - start)
    return prediction, median(samples)


class Library(AuditSearch):
    """Store validation data and time individual full fits while FLAML owns its training data."""

    def _select_estimator(self, active):
        if len(self.trace) >= 15 and perf_counter() - self.clock >= self.ceiling:
            return None
        return super()._select_estimator(active)

    def _log_trial(self, search_state, estimator):
        super()._log_trial(search_state, estimator)
        prediction = self._state.metric.finish_trial(True)
        if prediction is None:
            raise ValueError("Invalid prediction")
        self.votes.append(prediction)
        self.losses.append(float(search_state.val_loss))
        self.times.append(perf_counter() - self.clock)

    def _search_sequential(self):
        super()._search_sequential()
        self.times[-1] = self.search_seconds
        # The benchmark fits every distinct candidate once for offline replay.
        # A vote pays for only the members it actually uses.
        self._state.time_budget = -1
        self.models = {}
        self.ids = []
        for name, _, config in self.trace:
            signature = _digest([name, config])
            self.ids.append(signature)
            if signature not in self.models:
                begin = perf_counter()
                model, _ = self._state._train_with_config(
                    name, deepcopy(config), self.data_size_full, is_retrain=True
                )
                self.models[signature] = model, perf_counter() - begin
        # Bypass FLAML's redundant single-winner fit in this recording pass.
        self._state.retrain_final = False
        winner = self.ids[int(np.argmin(self.losses))]
        self._trained_estimator = self.models[winner][0]

    def record(self, X, y, test, info, seed, size, folds, ceiling):
        classes = None if info["kind"] == "regression" else np.arange(len(np.unique(y)))
        scorer = Capture(info["metric"], classes, folds)
        self.extra = {
            "metric": scorer,
            "eval_method": "cv" if folds > 1 else "holdout",
            "n_splits": folds if folds > 1 else 5,
            "ensemble": False,
        }
        self.ceiling = ceiling
        self.times, self.losses, self.votes = [], [], []
        self.run(X, y, info, seed, size, 72)
        if len(self.votes) != len(self.trace):
            raise RuntimeError("Incomplete trial library")
        valid = pd.concat(scorer.frames, ignore_index=True)
        target = np.concatenate([f.target for f in scorer.folds])
        if folds > 1 and len(target) != len(y):
            raise ValueError("Incomplete out-of-fold predictions")
        xtest, transform = measured_prediction(self.preprocess, test)
        predictions, refit, latency = {}, {}, {}
        for signature, (model, cost) in self.models.items():
            fn = model.predict if classes is None else lambda x, model=model: aligned_proba(model, x, classes)
            predictions[signature], latency[signature] = measured_prediction(fn, xtest)
            refit[signature] = cost
        return {
            "x": valid,
            "y": target,
            "blocks": [len(f.target) for f in scorer.folds],
            "validation": np.stack(self.votes),
            "losses": self.losses,
            "times": self.times,
            "trace": self.trace,
            "ids": self.ids,
            "test_x": xtest,
            "test_pred": predictions,
            "refit": refit,
            "latency": latency,
            "transform": transform,
        }


def collect(job):
    key, size, fold, seed = job
    info, frame, y, folds = PANEL[key]
    train, test = folds[fold]
    X = frame.iloc[train].reset_index(drop=True)
    X_test = frame.iloc[test].reset_index(drop=True)
    target = y if info["kind"] == "regression" else LabelEncoder().fit_transform(y)
    stack = AuditSearch()
    stack.extra = {"metric": info["metric"], "ensemble": {"n_jobs": 1}}
    stack.run(X, target[train], info, seed, size, 15)
    metadata = _stack_metadata(stack)
    fn = stack.predict if info["kind"] == "regression" else stack.predict_proba
    prediction, latency = measured_prediction(fn, X_test)
    result = {
        "key": key,
        "size": size,
        "fold": fold,
        "seed": seed,
        "metric": info["metric"],
        "name": info["name"],
        "test_y": target[test],
        "input_digest": info["input_sha256"],
        "split": info["folds"][fold]["sha256"],
        "stack": {
            "seconds": stack.elapsed,
            "search": stack.search_seconds,
            "meta": metadata,
            "pred": prediction,
            "latency": latency,
            "trace": stack.trace,
        },
    }
    for mode, count in (("holdout", 1), ("cv", 3)):
        lib = Library().record(X, target[train], X_test, info, seed, size, count, 1.25 * stack.elapsed)
        if lib["trace"][:size] and [t[:2] for t in lib["trace"][:size]] != [
            t[:2] for t in stack.trace[:size]
        ]:
            raise RuntimeError("Requested prefix mismatch")
        result[mode] = lib
    return result


def cache_file(job):
    return ROOT / "libraries" / ("-".join(map(str, job)) + ".pkl")


def worker(job):
    dest = cache_file(job)
    if dest.exists():
        return "cached"
    result = collect(job)
    tmp = dest.with_suffix(".tmp")
    with tmp.open("wb") as handle:
        pickle.dump(result, handle, protocol=5)
    tmp.replace(dest)
    return " ".join(map(str, job)) + " " + str([len(result[k]["times"]) for k in ("holdout", "cv")])


def load_panel(phase):
    if phase == "large":
        from .external import large_panel

        return large_panel()
    data = independent_data.panel()
    frozen = json.loads(Path("results/independent/frozen.json").read_text())["manifest"]
    if set(data) != set(frozen):
        raise RuntimeError("Incomplete panel")
    for k, (info, *_rest) in data.items():
        for field in ("input_sha256", "folds", "data_sha256"):
            if info[field] != frozen[k][field]:
                raise RuntimeError(f"{field} changed on {k}")
    return data


def main():
    global PANEL
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["dev", "large", "smoke"])
    args = parser.parse_args()
    assert flaml.__version__ == "3.1.0" and all(os.getenv(k) == "1" for k in THREAD_ENV)
    warnings.simplefilter("ignore", UserWarning)
    PANEL = load_panel(args.phase)
    (ROOT / "libraries").mkdir(parents=True, exist_ok=True)
    if args.phase == "smoke":
        for key in ("m20", "r17", "b01", "b02", "m06", "r08"):
            item = collect((key, 6, 0, 42))
            print(
                key,
                item["stack"]["seconds"],
                item["holdout"]["trace"][:15] == item["stack"]["trace"],
                [len(item[k]["times"]) for k in ("holdout", "cv")],
                flush=True,
            )
        return
    jobs = [(key, size, fold, seed) for key in PANEL for size in STARTS for fold, seed in CASES]
    # Spread the largest cases across workers and begin with the most expensive tasks.
    jobs.sort(key=lambda job: -PANEL[job[0]][0]["rows"] * PANEL[job[0]][0]["features"])
    begin = perf_counter()
    with mp.get_context("fork").Pool(4) as pool:
        for i, status in enumerate(pool.imap_unordered(worker, jobs), 1):
            if i % 12 == 0 or i == len(jobs):
                print(i, len(jobs), round(perf_counter() - begin, 1), status, flush=True)


if __name__ == "__main__":
    main()
