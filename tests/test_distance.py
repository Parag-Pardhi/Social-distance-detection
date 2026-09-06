import pytest

from social_distance.distance import find_violations, pairwise_distances


def test_pairwise_distance():
    assert pairwise_distances([(0, 0), (3, 4)]) == [(0, 1, 5.0)]


def test_violation_threshold():
    violations = find_violations([(0, 0), (10, 0), (100, 0)], 20)
    assert violations == [(0, 1, 10.0)]


def test_threshold_must_be_positive():
    with pytest.raises(ValueError):
        find_violations([(0, 0), (1, 1)], 0)
