"""Core package for social-distance analysis."""

from .distance import find_violations, pairwise_distances

__all__ = ["find_violations", "pairwise_distances"]
