"""Research benchmark for adaptive selection using complementary validation errors."""

from pathlib import Path

from ..shortlist import ARMS as PREVIOUS
from ..shortlist import CASES as CASES

OUT = Path("results/adaptive")
CACHE = Path(".cache/adaptive")
NEW = ("adaptive", "no_cost", "uniform", "fixed5", "same_size")
ARMS = PREVIOUS + NEW
