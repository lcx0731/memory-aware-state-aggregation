"""Finite-state aggregation with exact strong-lumpability and memory audits."""

from .core import Chain, audit, partition, refine, stationary, stationary_projection
from .history import history_forecast, path_law, total_variation
from .reference import hidden_path_law, reference_refinement

__all__ = ["Chain", "audit", "partition", "refine", "stationary", "stationary_projection",
           "history_forecast", "path_law", "total_variation", "hidden_path_law", "reference_refinement"]
