"""Inter-annotator agreement metrics for human evaluation.

Implements three standard agreement measures:
  - Cohen's kappa: agreement between exactly 2 annotators
  - Fleiss' kappa: agreement among 3+ annotators (nominal data)
  - Krippendorff's alpha: general-purpose agreement (handles missing data,
    multiple data types, any number of annotators)

These are essential for establishing the reliability of human evaluations
before using them as ground truth for validating PsychoAlign metrics.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Any, Sequence


@dataclass
class AgreementResult:
    """Result of an inter-annotator agreement computation.

    Attributes
    ----------
    metric : str
        Name of the metric ("cohens_kappa", "fleiss_kappa",
        "krippendorff_alpha").
    value : float
        Agreement coefficient.  Interpretation (Landis & Koch, 1977):
          < 0.0  : poor
          0.0-0.2: slight
          0.2-0.4: fair
          0.4-0.6: moderate
          0.6-0.8: substantial
          0.8-1.0: almost perfect
    interpretation : str
        Human-readable interpretation.
    n_items : int
        Number of items evaluated.
    n_annotators : int
        Number of annotators.
    observed_agreement : float
        Raw observed agreement rate.
    expected_agreement : float
        Agreement expected by chance.
    details : dict[str, Any]
        Additional metric-specific details.
    """

    metric: str
    value: float
    interpretation: str
    n_items: int
    n_annotators: int
    observed_agreement: float
    expected_agreement: float
    details: dict[str, Any] | None = None

    def __post_init__(self) -> None:
        if self.details is None:
            self.details = {}


def inter_annotator_agreement(
    annotations: dict[str, list[Any]],
    *,
    metric: str = "krippendorff",
    level: str = "nominal",
) -> AgreementResult:
    """Compute inter-annotator agreement.

    This is the main entry point.  Choose the appropriate metric based
    on the number of annotators and data characteristics.

    Parameters
    ----------
    annotations:
        Dict mapping ``item_id`` -> list of annotations (one per annotator).
        Missing annotations should be represented as ``None``.

        Example::

            {
                "item_001": [4, 3, 4],
                "item_002": [2, 2, None],  # annotator 3 skipped this item
            }

    metric:
        Which agreement metric to use:
          - ``"cohens_kappa"``: for exactly 2 annotators
          - ``"fleiss_kappa"``: for 3+ annotators (nominal data)
          - ``"krippendorff"``: general-purpose (recommended)
    level:
        Data measurement level for Krippendorff's alpha:
          - ``"nominal"``: unordered categories
          - ``"ordinal"``: ordered categories (e.g. 1-5 scale)
          - ``"interval"``: numeric with meaningful intervals
          - ``"ratio"``: numeric with meaningful zero point

    Returns
    -------
    AgreementResult

    Raises
    ------
    ValueError
        If inputs are invalid (e.g. Cohen's kappa with != 2 annotators).
    """
    if not annotations:
        raise ValueError("Cannot compute agreement on empty annotations.")

    if metric == "cohens_kappa":
        return cohens_kappa(annotations)
    elif metric == "fleiss_kappa":
        return fleiss_kappa(annotations)
    elif metric == "krippendorff":
        return krippendorff_alpha(annotations, level=level)
    else:
        raise ValueError(
            f"Unknown metric: {metric!r}. "
            "Use 'cohens_kappa', 'fleiss_kappa', or 'krippendorff'."
        )


# ---------------------------------------------------------------------------
# Cohen's Kappa (2 annotators)
# ---------------------------------------------------------------------------

def cohens_kappa(annotations: dict[str, list[Any]]) -> AgreementResult:
    """Cohen's kappa for two annotators.

    Parameters
    ----------
    annotations:
        Dict mapping item_id -> [annotator_1_label, annotator_2_label].

    Returns
    -------
    AgreementResult
    """
    # Validate: exactly 2 annotators per item
    pairs: list[tuple[Any, Any]] = []
    for item_id, labels in annotations.items():
        valid = [l for l in labels if l is not None]
        if len(valid) != 2:
            continue  # skip items without exactly 2 annotations
        pairs.append((valid[0], valid[1]))

    if not pairs:
        raise ValueError(
            "Cohen's kappa requires items with exactly 2 annotations."
        )

    n = len(pairs)
    all_labels = set()
    for a, b in pairs:
        all_labels.add(a)
        all_labels.add(b)
    labels_list = sorted(all_labels, key=str)

    # Build confusion matrix
    matrix: dict[tuple[Any, Any], int] = Counter()
    for a, b in pairs:
        matrix[(a, b)] += 1

    # Observed agreement
    agree_count = sum(matrix.get((l, l), 0) for l in labels_list)
    p_o = agree_count / n

    # Expected agreement
    p_e = 0.0
    for label in labels_list:
        # P(annotator 1 = label) * P(annotator 2 = label)
        p1 = sum(matrix.get((label, b), 0) for b in labels_list) / n
        p2 = sum(matrix.get((a, label), 0) for a in labels_list) / n
        p_e += p1 * p2

    # Kappa
    if p_e == 1.0:
        kappa = 1.0  # perfect agreement
    else:
        kappa = (p_o - p_e) / (1.0 - p_e)

    return AgreementResult(
        metric="cohens_kappa",
        value=kappa,
        interpretation=_interpret_kappa(kappa),
        n_items=n,
        n_annotators=2,
        observed_agreement=p_o,
        expected_agreement=p_e,
        details={
            "n_labels": len(labels_list),
            "labels": labels_list,
        },
    )


# ---------------------------------------------------------------------------
# Fleiss' Kappa (3+ annotators)
# ---------------------------------------------------------------------------

def fleiss_kappa(annotations: dict[str, list[Any]]) -> AgreementResult:
    """Fleiss' kappa for multiple annotators.

    Parameters
    ----------
    annotations:
        Dict mapping item_id -> [label_1, label_2, ..., label_k].
        All items should have the same number of non-None annotations.

    Returns
    -------
    AgreementResult
    """
    # Collect all categories
    all_categories: set[Any] = set()
    items_data: list[list[Any]] = []
    for item_id, labels in annotations.items():
        valid = [l for l in labels if l is not None]
        if not valid:
            continue
        items_data.append(valid)
        all_categories.update(valid)

    if not items_data:
        raise ValueError("No annotated items found.")

    categories = sorted(all_categories, key=str)
    cat_idx = {c: i for i, c in enumerate(categories)}
    n_items = len(items_data)
    n_cat = len(categories)

    # Build the count matrix: n_items x n_categories
    # counts[i][j] = number of annotators who assigned category j to item i
    n_annotators_per_item = [len(item) for item in items_data]
    n_ann = n_annotators_per_item[0]  # assume constant (Fleiss requirement)

    counts: list[list[int]] = []
    for item_labels in items_data:
        row = [0] * n_cat
        for label in item_labels:
            row[cat_idx[label]] += 1
        counts.append(row)

    # P_i: extent of agreement for item i
    # P_i = (1 / (n*(n-1))) * (sum(n_ij^2) - n)
    if n_ann <= 1:
        raise ValueError("Fleiss' kappa requires >= 2 annotators per item.")

    p_items: list[float] = []
    for row in counts:
        sum_sq = sum(c * c for c in row)
        p_i = (sum_sq - n_ann) / (n_ann * (n_ann - 1))
        p_items.append(p_i)

    p_bar = sum(p_items) / n_items  # observed agreement

    # p_j: proportion of assignments to category j
    total_assignments = n_items * n_ann
    p_j: list[float] = []
    for j in range(n_cat):
        col_sum = sum(counts[i][j] for i in range(n_items))
        p_j.append(col_sum / total_assignments)

    p_e_bar = sum(pj * pj for pj in p_j)  # expected agreement

    if p_e_bar == 1.0:
        kappa = 1.0
    else:
        kappa = (p_bar - p_e_bar) / (1.0 - p_e_bar)

    return AgreementResult(
        metric="fleiss_kappa",
        value=kappa,
        interpretation=_interpret_kappa(kappa),
        n_items=n_items,
        n_annotators=n_ann,
        observed_agreement=p_bar,
        expected_agreement=p_e_bar,
        details={
            "n_categories": n_cat,
            "categories": categories,
            "category_proportions": {c: p for c, p in zip(categories, p_j)},
        },
    )


# ---------------------------------------------------------------------------
# Krippendorff's Alpha (general purpose)
# ---------------------------------------------------------------------------

def krippendorff_alpha(
    annotations: dict[str, list[Any]],
    *,
    level: str = "nominal",
) -> AgreementResult:
    """Krippendorff's alpha — general-purpose agreement coefficient.

    Handles:
      - Any number of annotators
      - Missing data (not all annotators must label all items)
      - Multiple measurement levels (nominal, ordinal, interval, ratio)

    Parameters
    ----------
    annotations:
        Dict mapping item_id -> list of labels (None for missing).
    level:
        Measurement level determining the distance function:
          - "nominal": d(c,k) = 0 if c==k else 1
          - "ordinal": based on rank positions
          - "interval": d(c,k) = (c-k)^2
          - "ratio": d(c,k) = ((c-k)/(c+k))^2

    Returns
    -------
    AgreementResult
    """
    # Build reliability data matrix
    # Rows = annotators, columns = items
    # Value = label (or None for missing)
    item_ids = list(annotations.keys())
    n_items = len(item_ids)

    # Determine number of annotators (max list length)
    n_annotators = max(len(v) for v in annotations.values())

    # Collect all observed values
    all_values: list[Any] = []
    for labels in annotations.values():
        for l in labels:
            if l is not None:
                all_values.append(l)

    if not all_values:
        raise ValueError("No non-None annotations found.")

    value_counts = Counter(all_values)
    unique_values = sorted(value_counts.keys(), key=str)
    n_total = len(all_values)  # total number of pairable values

    # Choose distance function
    distance_fn = _get_distance_fn(level, unique_values)

    # Compute observed disagreement (D_o)
    # Sum over all items: for each pair of values within the item
    d_o_sum = 0.0
    n_pairs_total = 0

    for item_id in item_ids:
        labels = [l for l in annotations[item_id] if l is not None]
        m = len(labels)
        if m < 2:
            continue
        for i in range(m):
            for j in range(i + 1, m):
                d_o_sum += distance_fn(labels[i], labels[j])
                n_pairs_total += 1

    if n_pairs_total == 0:
        raise ValueError("Not enough paired observations to compute alpha.")

    d_o = d_o_sum / n_pairs_total

    # Compute expected disagreement (D_e)
    # Expected disagreement under random assignment
    d_e_sum = 0.0
    n_e_pairs = 0

    for i, v1 in enumerate(unique_values):
        for j, v2 in enumerate(unique_values):
            if i <= j:  # avoid double-counting
                n1 = value_counts[v1]
                n2 = value_counts[v2]
                if i == j:
                    pairs = n1 * (n1 - 1) / 2
                else:
                    pairs = n1 * n2
                d_e_sum += pairs * distance_fn(v1, v2)
                n_e_pairs += pairs

    d_e = d_e_sum / n_e_pairs if n_e_pairs > 0 else 0.0

    # Alpha = 1 - D_o / D_e
    if d_e == 0.0:
        alpha = 1.0  # perfect agreement (or degenerate case)
    else:
        alpha = 1.0 - d_o / d_e

    # Observed agreement (for reporting)
    # For nominal: fraction of agreeing pairs
    p_o = 1.0 - d_o  # works for nominal distance
    p_e = 1.0 - d_e

    return AgreementResult(
        metric="krippendorff_alpha",
        value=alpha,
        interpretation=_interpret_kappa(alpha),  # same scale
        n_items=n_items,
        n_annotators=n_annotators,
        observed_agreement=p_o,
        expected_agreement=p_e,
        details={
            "level": level,
            "observed_disagreement": d_o,
            "expected_disagreement": d_e,
            "n_total_values": n_total,
            "n_unique_values": len(unique_values),
            "n_pairable_items": sum(
                1 for labels in annotations.values()
                if sum(1 for l in labels if l is not None) >= 2
            ),
        },
    )


def _get_distance_fn(level: str, values: list[Any]):
    """Return a distance function for the given measurement level."""
    if level == "nominal":
        def distance(a: Any, b: Any) -> float:
            return 0.0 if a == b else 1.0
        return distance

    elif level == "interval":
        def distance(a: Any, b: Any) -> float:
            return (float(a) - float(b)) ** 2
        return distance

    elif level == "ratio":
        def distance(a: Any, b: Any) -> float:
            fa, fb = float(a), float(b)
            if fa + fb == 0:
                return 0.0
            return ((fa - fb) / (fa + fb)) ** 2
        return distance

    elif level == "ordinal":
        # Ordinal distance uses cumulative sums
        sorted_vals = sorted(set(values), key=lambda x: float(x) if isinstance(x, (int, float)) else str(x))
        rank_map = {v: i for i, v in enumerate(sorted_vals)}

        def distance(a: Any, b: Any) -> float:
            ra, rb = rank_map.get(a, 0), rank_map.get(b, 0)
            return (ra - rb) ** 2
        return distance

    else:
        raise ValueError(
            f"Unknown measurement level: {level!r}. "
            "Use 'nominal', 'ordinal', 'interval', or 'ratio'."
        )


def _interpret_kappa(value: float) -> str:
    """Interpret a kappa/alpha value (Landis & Koch, 1977)."""
    if value < 0.0:
        return "poor (less than chance)"
    elif value < 0.20:
        return "slight"
    elif value < 0.40:
        return "fair"
    elif value < 0.60:
        return "moderate"
    elif value < 0.80:
        return "substantial"
    else:
        return "almost perfect"
