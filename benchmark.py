"""Compare FLAML's fitted stacks with full-training refits of the same search."""

import argparse
import hashlib
import json
import platform
import warnings
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import numpy as np
from flaml import AutoML
from joblib import parallel_config
from sklearn.ensemble import HistGradientBoostingClassifier, StackingClassifier
from sklearn.metrics import accuracy_score, f1_score, log_loss
from threadpoolctl import threadpool_limits

from fashion_mnist import (
    CLASSES,
    SELECTION_SEED,
    SOURCE_REVISION,
    TRAIN_POOL_ROWS,
    load_data,
    selection_indices,
    training_indices,
)
from report import summarize, write_csv


POOLS = {
    "four": ("lgbm", "rf", "extra_tree", "lrl2"),
    "two": ("lgbm", "lrl2"),
    "one": ("lrl2",),
}


@dataclass(frozen=True)
class Case:
    pool: str
    ensemble: str
    model_history: bool = False
    retrain_full: bool = True

    @property
    def name(self):
        history = "on" if self.model_history else "off"
        refit = "" if self.retrain_full else "-no-retrain"
        return f"{self.pool}-{self.ensemble}{refit}-history-{history}"

    def ensemble_setting(self, seed):
        if self.ensemble == "off":
            return False
        if self.ensemble == "default":
            return True
        setting = {"passthrough": False, "n_jobs": 1}
        if self.ensemble == "boosted-meta":
            setting["final_estimator"] = HistGradientBoostingClassifier(
                max_iter=60, max_depth=3, early_stopping=False, random_state=seed
            )
        return setting


CASES = (
    Case("four", "off"),
    Case("four", "off", model_history=True),
    Case("four", "default"),
    Case("four", "default", model_history=True),
    Case("four", "no-passthrough"),
    Case("four", "boosted-meta"),
    Case("four", "default", retrain_full=False),
    Case("two", "default"),
    Case("one", "default"),
)
CASES_BY_NAME = {case.name: case for case in CASES}


def json_scalar(value):
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"Cannot serialize {type(value).__name__}")


def fit_settings(n_jobs, metric):
    return {
        "task": "classification",
        "metric": metric,
        "eval_method": "holdout",
        "split_ratio": 0.2,
        "time_budget": -1,
        "sample": False,
        "n_jobs": n_jobs,
        "learner_selector": "roundrobin",
        "early_stop": False,
        "featurization": "off",
        "mlflow_logging": False,
        "verbose": 0,
    }


def search_trace(log_path):
    with log_path.open(encoding="utf-8") as stream:
        records = [json.loads(line) for line in stream]
    fields = ("learner", "config", "sample_size", "validation_loss")
    trials = [{field: record[field] for field in fields} for record in records if "record_id" in record]
    if not trials:
        raise RuntimeError(f"No FLAML search trials found in {log_path}")
    encoded = json.dumps(trials, sort_keys=True).encode()
    return len(trials), hashlib.sha256(encoded).hexdigest()


def expected_members(configs, losses):
    """Apply the eligibility rule in AutoML._search in the pinned release."""
    ranked = sorted(configs, key=losses.__getitem__)
    if len(ranked) < 2:
        return []
    cutoff = 4 * losses[ranked[0]]
    return ranked[:2] + [learner for learner in ranked[2:] if losses[learner] < cutoff]


def evaluate(model, split):
    labels = model.predict(split.X)
    probabilities = model.predict_proba(split.X)
    if not np.array_equal(model.classes_, CLASSES):
        raise RuntimeError(f"Unexpected class ordering {model.classes_}")
    return {
        "accuracy": accuracy_score(split.y, labels),
        "macro_f1": f1_score(split.y, labels, average="macro"),
        "log_loss": log_loss(split.y, probabilities, labels=CLASSES),
        "label_sha256": hashlib.sha256(np.asarray(labels, dtype=np.uint8).tobytes()).hexdigest(),
    }


def refit(learner, config, splits, settings):
    train, selection, test = splits
    start = perf_counter()
    model = AutoML()
    model.fit(
        train.X,
        train.y,
        estimator_list=[learner],
        starting_points={learner: config.copy()},
        max_iter=1,
        retrain_full=True,
        ensemble=False,
        model_history=False,
        **settings,
    )
    if model.best_config != config or model.data_size_full != len(train.y):
        raise RuntimeError(f"FLAML did not refit {learner} with its selected configuration and full training data")
    return {
        "fit_seconds": perf_counter() - start,
        "selection": evaluate(model, selection),
        "test": evaluate(model, test),
    }


def run_case(case, *, seed, splits, settings, trials_per_learner, output, refits):
    train, selection, test = splits
    learners = POOLS[case.pool]
    log_path = output / f"{case.name}-seed-{seed}.jsonl"
    automl = AutoML()
    start = perf_counter()
    automl.fit(
        train.X,
        train.y,
        estimator_list=list(learners),
        max_iter=trials_per_learner * len(learners),
        model_history=case.model_history,
        retrain_full=case.retrain_full,
        ensemble=case.ensemble_setting(seed),
        log_file_name=str(log_path),
        log_type="all",
        **settings,
    )
    fit_seconds = perf_counter() - start
    trial_count, trial_digest = search_trace(log_path)
    configs = {learner: config for learner, config in automl.best_config_per_estimator.items() if config}
    if not configs or automl.model is None:
        raise RuntimeError(f"FLAML did not fit a model for {case.name} on seed {seed}")
    losses = {learner: automl.best_loss_per_estimator[learner] for learner in configs}

    # FLAML returns the final stack for the winning learner through this API.
    retained = [
        learner
        for learner in configs
        if learner != automl.best_estimator
        and getattr(automl.best_model_for_estimator(learner), "model", None) is not None
    ]
    model = automl.model
    kind = "single" if case.ensemble == "off" else "fallback"
    members = []
    final_estimator = passthrough = None
    if isinstance(model, StackingClassifier):
        kind = "stack"
        members = list(model.named_estimators_)
        final_estimator = type(model.final_estimator_).__name__
        passthrough = model.passthrough

    result = {
        "case": case.name,
        "seed": seed,
        "settings": {**asdict(case), "estimator_list": learners, "max_iter": trials_per_learner * len(learners)},
        "trial_count": trial_count,
        "trial_sha256": trial_digest,
        "trial_log": log_path.name,
        "fit_seconds": fit_seconds,
        "search_winner": automl.best_estimator,
        "search_losses": losses,
        "best_configs": configs,
        "retained_non_winners": retained,
        "status": kind,
        "members": members,
        "expected_members": expected_members(configs, losses) if case.ensemble != "off" else [],
        "final_estimator": final_estimator,
        "passthrough": passthrough,
        "selection": evaluate(automl, selection),
        "test": evaluate(automl, test),
        "refitted_models": {},
    }
    del automl, model

    for learner, config in configs.items():
        replay_config = {key: value for key, value in config.items() if key != "FLAML_sample_size"}
        cache_key = learner, json.dumps(replay_config, sort_keys=True, default=json_scalar)
        if cache_key not in refits:
            refits[cache_key] = refit(learner, replay_config, splits, settings)
        result["refitted_models"][learner] = refits[cache_key]
    return result


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path(".data"), help="Fashion-MNIST file cache")
    parser.add_argument("--output", type=Path, required=True, help="directory to create for results and trial logs")
    parser.add_argument("--train-rows", type=int, default=12_000, help="development sample size, or 0 for 54,000")
    parser.add_argument("--seeds", type=int, nargs="+", default=[20, 42], help="training sample and AutoML seeds")
    parser.add_argument("--trials-per-learner", type=int, default=3, help="iteration cap per learner")
    parser.add_argument("--jobs", type=int, default=2, help="threads available to each learner")
    parser.add_argument("--search-metric", choices=("accuracy", "log_loss"), default="accuracy")
    parser.add_argument("--case", action="append", choices=CASES_BY_NAME, help="select a case, repeat for more")
    args = parser.parse_args()
    if args.train_rows != 0 and not 100 <= args.train_rows <= TRAIN_POOL_ROWS:
        parser.error(f"--train-rows must be 0 or between 100 and {TRAIN_POOL_ROWS}")
    if any(not 0 <= seed < 2**32 for seed in args.seeds) or len(set(args.seeds)) != len(args.seeds):
        parser.error("--seeds must be distinct unsigned 32-bit integers")
    if args.trials_per_learner < 2 or args.jobs < 1:
        parser.error("--trials-per-learner must be at least 2 and --jobs must be positive")
    if args.case and len(set(args.case)) != len(args.case):
        parser.error("--case cannot be repeated with the same value")
    if args.output.exists():
        parser.error(f"{args.output} already exists. Choose a new output directory.")
    return args


def main():
    args = parse_args()
    cases = [CASES_BY_NAME[name] for name in args.case] if args.case else CASES
    started = datetime.now(timezone.utc).isoformat()
    source_train, test = load_data(args.data_dir)
    pool, validation = selection_indices(source_train.y)
    selection = source_train.take(validation)
    args.output.mkdir(parents=True)

    runs = []
    shared_settings = fit_settings(args.jobs, args.search_metric)
    # Use the same execution backend for Boolean and dictionary ensemble settings.
    with parallel_config(backend="sequential"), threadpool_limits(1, "blas"), threadpool_limits(args.jobs, "openmp"):
        for seed in args.seeds:
            rows = training_indices(source_train.y, pool, args.train_rows, seed)
            splits = source_train.take(rows), selection, test
            settings = {**shared_settings, "seed": seed}
            refits = {}
            for case in cases:
                print(f"Seed {seed} | {case.name}", flush=True)
                run = run_case(
                    case,
                    seed=seed,
                    splits=splits,
                    settings=settings,
                    trials_per_learner=args.trials_per_learner,
                    output=args.output,
                    refits=refits,
                )
                runs.append(run)
                print(f"  {run['status']}, {len(run['members'])} members, {run['fit_seconds']:.1f} s", flush=True)

    result = {
        "started_utc": started,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "versions": {
            package: version(package)
            for package in ("flaml", "scikit-learn", "numpy", "scipy", "pandas", "lightgbm", "xgboost", "joblib", "threadpoolctl")
        },
        "dataset": {
            "name": "Fashion-MNIST",
            "source_revision": SOURCE_REVISION,
            "train_rows": args.train_rows or len(pool),
            "selection_rows": len(selection.y),
            "selection_seed": SELECTION_SEED,
            "test_rows": len(test.y),
        },
        "fit_settings": shared_settings,
        "seeds": args.seeds,
        "trials_per_learner": args.trials_per_learner,
        **summarize(runs),
        "runs": runs,
    }
    with (args.output / "report.json").open("w", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False, default=json_scalar)
        stream.write("\n")
    write_csv(args.output / "summary.csv", result["cases"])
    print(f"Results in {args.output}", flush=True)


if __name__ == "__main__":
    warnings.filterwarnings(
        "ignore",
        message=r"'C' was deprecated in version 1\.10",
        category=FutureWarning,
        module=r"sklearn\.linear_model\._logistic",
    )
    main()
