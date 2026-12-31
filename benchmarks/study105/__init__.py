"""Research-only ablation of Caruana selection on the previous 105 tasks."""

from pathlib import Path

OUT = Path("results/study105")
CACHE = Path(".cache/study105")
CASES = tuple((fold, seed) for fold in (0, 5) for seed in (42, 137, 2026))
ARMS = (
    "single",
    "stack",
    "original",
    "fast",
    "guard",
    "continuous",
    "metric",
    "regularized",
    "repeated",
    "repeat_reg",
    "stable",
    "full",
    "blend",
)
MULTI = {"repeated", "repeat_reg", "stable", "full"}
