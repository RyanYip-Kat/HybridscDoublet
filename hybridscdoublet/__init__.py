"""hybridscdoublet: hybrid single-cell doublet detection.

Combines a Scrublet-style simulated-doublet + kNN scoring framework with
homotypic-simulation filtering and low-memory PCA-space simulation.
"""

from ._pipeline import detect_doublets

__version__ = "0.1.0"

__all__ = ["detect_doublets"]
