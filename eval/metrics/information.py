"""Normalized Mutual Information for cluster/label comparison."""

from __future__ import annotations


def normalized_mutual_information(
    labels_a: list[int | str],
    labels_b: list[int | str],
) -> float:
    """Compute Normalized Mutual Information between two label assignments.

    Uses sklearn.metrics.normalized_mutual_info_score.
    Separate file because it breaks the pure-Python pattern of stats.py.
    """
    from sklearn.metrics import normalized_mutual_info_score
    return float(normalized_mutual_info_score(labels_a, labels_b))
