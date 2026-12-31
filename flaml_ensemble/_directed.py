"""Top-level FLAML subclasses so that directed searches can be pickled."""

from ._guided import GuidedSearchMixin
from .automl import _TrialSearch, _WarmStartSearch


class DirectedSearch(GuidedSearchMixin, _TrialSearch):
    """Directed search with ordinary initialization."""


class DirectedWarmStartSearch(GuidedSearchMixin, _WarmStartSearch):
    """Directed search after an audited portfolio."""
