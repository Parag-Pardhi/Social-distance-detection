from __future__ import annotations

from itertools import combinations
from math import hypot
from typing import Iterable, Sequence

Point = tuple[float, float]


def pairwise_distances(points: Sequence[Point]) -> list[tuple[int, int, float]]:
    """Return Euclidean image-space distance for every unique point pair."""
    result: list[tuple[int, int, float]] = []
    for i, j in combinations(range(len(points)), 2):
        x1, y1 = points[i]
        x2, y2 = points[j]
        result.append((i, j, hypot(x2 - x1, y2 - y1)))
    return result


def find_violations(points: Sequence[Point], threshold: float) -> list[tuple[int, int, float]]:
    """Return pairs whose image-space distance is strictly below threshold."""
    if threshold <= 0:
        raise ValueError("threshold must be greater than zero")
    return [item for item in pairwise_distances(points) if item[2] < threshold]
