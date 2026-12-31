"""Independent validation of the frozen adaptive selection rule."""

from pathlib import Path

from ..study105 import CASES as CASES

HERE = Path("benchmarks/prospective")
CACHE = Path(".cache/prospective")
OUT = Path("results/prospective")
ARMS = ("single", "original", "fast", "adaptive", "repeated", "stack", "scaled")
PRIMARY = ("single", "fast", "repeated", "stack", "scaled")
REGIMES = ("trials", "time")


def arms(metric):
    return ARMS[:-1] if metric == "rmse" else ARMS
