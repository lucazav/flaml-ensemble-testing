"""Explicit, opt-in choices for ensemble learning and deployment."""

from dataclasses import dataclass
from math import isfinite
from numbers import Real


def _check_number(name, value, *, positive=False):
    if (
        isinstance(value, bool)
        or not isinstance(value, Real)
        or not isfinite(value)
        or value < 0
        or (positive and value == 0)
    ):
        constraint = "positive" if positive else "nonnegative"
        raise ValueError(f"{name} must be a finite {constraint} number")


@dataclass(frozen=True)
class CostPolicy:
    """Choose from the validation frontier using per-member cost estimates.

    Caps apply to the static vote. Latency is measured on one warm row,
    storage is the serialized byte count and training cost estimates the
    final fit from the observed trial. These are selection proxies.
    """

    max_latency_ms: float | None = None
    max_bytes: int | None = None
    max_refit_seconds: float | None = None
    score_tolerance: float = 0.0

    def __post_init__(self):
        for name in ("max_latency_ms", "max_refit_seconds"):
            value = getattr(self, name)
            if value is not None:
                _check_number(name, value, positive=True)
        if self.max_bytes is not None and (type(self.max_bytes) is not int or self.max_bytes < 1):
            raise ValueError("max_bytes must be a positive integer")
        _check_number("score_tolerance", self.score_tolerance)


@dataclass(frozen=True)
class EnsembleOptions:
    """Optional experiments. With no arguments the reference algorithm is used.

    The directed objectives reserve the last fraction of trial slots for
    improving a fixed reference vote. The reference is refreshed by block.
    Bootstrap repeats of zero disable resampling. Use 20 to try the study
    recipe. A cost policy constrains only the vote, not the separate single
    model available through an explicit strategy override.
    """

    accelerated: bool = False
    search_objective: str = "individual"
    ensemble_fraction: float = 0.4
    refresh_interval: int = 6
    diversity_weight: float = 0.01
    corrective: bool = False
    bootstrap_repeats: int = 0
    conditional: bool = False
    conditional_penalty: float = 0.1
    cost_policy: CostPolicy | None = None
    early_exit: bool = False

    def __post_init__(self):
        for name in ("accelerated", "corrective", "conditional", "early_exit"):
            if type(getattr(self, name)) is not bool:
                raise ValueError(f"{name} must be a boolean")
        if self.search_objective not in ("individual", "ensemble", "diversity"):
            raise ValueError("search_objective must be individual, ensemble or diversity")
        _check_number("ensemble_fraction", self.ensemble_fraction, positive=True)
        if self.ensemble_fraction >= 1:
            raise ValueError("ensemble_fraction must be less than one")
        _check_number("diversity_weight", self.diversity_weight)
        _check_number("conditional_penalty", self.conditional_penalty, positive=True)
        if type(self.refresh_interval) is not int or self.refresh_interval < 1:
            raise ValueError("refresh_interval must be a positive integer")
        if type(self.bootstrap_repeats) is not int or self.bootstrap_repeats < 0:
            raise ValueError("bootstrap_repeats must be a nonnegative integer")
        if self.cost_policy is not None and not isinstance(self.cost_policy, CostPolicy):
            raise ValueError("cost_policy must be a CostPolicy or None")
        if self.conditional and (self.early_exit or self.cost_policy is not None):
            raise ValueError(
                "conditional weights require all active members. Disable early_exit and cost_policy."
            )

    def check_fit(self, metric, settings, strategy):
        if self.search_objective != "individual":
            if settings.get("hpo_method", "auto") not in ("auto", "cfo"):
                raise ValueError("Directed search requires hpo_method='cfo'.")
            if settings["learner_selector"] != "roundrobin":
                raise ValueError("Directed search requires learner_selector='roundrobin'.")
        if (self.search_objective != "individual" or self.conditional) and metric not in (
            "rmse",
            "log_loss",
            "roc_auc",
        ):
            raise ValueError("Directed search and conditional voting require rmse, log_loss or roc_auc.")
        if self.cost_policy is not None and strategy != "vote":
            raise ValueError("cost_policy applies to the vote. Use strategy='vote' to enforce it.")
