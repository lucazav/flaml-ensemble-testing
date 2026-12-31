"""Research-only study of repeated validation after shortlisting."""

from pathlib import Path

from ..study105 import ARMS as PREVIOUS
from ..study105 import CASES as CASES

OUT = Path("results/shortlist")
CACHE = Path(".cache/shortlist")
NEW = ("top3", "top5", "top8", "vote5", "screen5")
ARMS = PREVIOUS + NEW
