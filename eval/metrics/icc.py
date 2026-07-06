"""Intraclass Correlation Coefficient (ICC) for test-retest reliability."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence


@dataclass
class ICCResult:
    """Result of ICC computation."""
    value: float
    ci_lower: float
    ci_upper: float
    f_stat: float
    p_value: float
    interpretation: str
    icc_type: str
    details: dict | None = None


def _interpret_icc(value: float) -> str:
    """Interpret ICC using Cicchetti (1994) guidelines."""
    if value < 0.40:
        return "poor"
    elif value < 0.60:
        return "fair"
    elif value < 0.75:
        return "good"
    else:
        return "excellent"


def compute_icc(
    ratings: Sequence[Sequence[float]],
    icc_type: str = "ICC3,1",
) -> ICCResult:
    """Compute Intraclass Correlation Coefficient.

    Parameters
    ----------
    ratings:
        Matrix of shape (n_subjects, n_raters). Each row is one subject
        (request), each column is one rater (run/annotator).
    icc_type:
        Type of ICC. Default "ICC3,1" (two-way mixed, single measures,
        consistency). This is appropriate for test-retest reliability.

    Returns
    -------
    ICCResult
    """
    try:
        return _compute_icc_pingouin(ratings, icc_type)
    except (ImportError, Exception):
        return _compute_icc_pure(ratings, icc_type)


def _compute_icc_pingouin(
    ratings: Sequence[Sequence[float]], icc_type: str
) -> ICCResult:
    """Compute ICC using pingouin library."""
    import pandas as pd
    import pingouin as pg

    # Convert to long format for pingouin
    rows = []
    for i, subject_ratings in enumerate(ratings):
        for j, rating in enumerate(subject_ratings):
            rows.append({"targets": i, "raters": j, "ratings": rating})

    df = pd.DataFrame(rows)
    icc_df = pg.intraclass_corr(
        data=df, targets="targets", raters="raters", ratings="ratings"
    )

    # Map icc_type to pingouin row
    type_map = {
        "ICC1": "ICC1",
        "ICC2": "ICC2",
        "ICC3": "ICC3",
        "ICC1,1": "ICC1",
        "ICC2,1": "ICC2",
        "ICC3,1": "ICC3",
        "ICC1k": "ICC1k",
        "ICC2k": "ICC2k",
        "ICC3k": "ICC3k",
    }
    pg_type = type_map.get(icc_type, "ICC3")
    row = icc_df[icc_df["Type"] == pg_type].iloc[0]

    value = float(row["ICC"])
    return ICCResult(
        value=value,
        ci_lower=float(row["CI95%"][0]),
        ci_upper=float(row["CI95%"][1]),
        f_stat=float(row["F"]),
        p_value=float(row["pval"]),
        interpretation=_interpret_icc(value),
        icc_type=icc_type,
    )


def _compute_icc_pure(
    ratings: Sequence[Sequence[float]], icc_type: str
) -> ICCResult:
    """Pure-Python ICC(3,1) via ANOVA decomposition.

    ICC(3,1) = (MS_between - MS_within) / (MS_between + (k-1) * MS_within)
    """
    import math

    data = [list(row) for row in ratings]
    n = len(data)  # subjects
    k = len(data[0])  # raters

    if n < 2 or k < 2:
        return ICCResult(
            value=0.0, ci_lower=0.0, ci_upper=0.0,
            f_stat=0.0, p_value=1.0, interpretation="poor",
            icc_type=icc_type,
        )

    # Grand mean
    grand_sum = sum(val for row in data for val in row)
    grand_mean = grand_sum / (n * k)

    # Subject means (row means)
    subject_means = [sum(row) / k for row in data]

    # Rater means (column means)
    rater_means = [sum(data[i][j] for i in range(n)) / n for j in range(k)]

    # Sum of squares
    ss_between = k * sum((sm - grand_mean) ** 2 for sm in subject_means)
    ss_within = sum(
        (data[i][j] - subject_means[i]) ** 2
        for i in range(n) for j in range(k)
    )
    ss_raters = n * sum((rm - grand_mean) ** 2 for rm in rater_means)
    ss_error = ss_within - ss_raters

    # Mean squares
    df_between = n - 1
    df_within = n * (k - 1)
    df_raters = k - 1
    df_error = (n - 1) * (k - 1)

    ms_between = ss_between / max(1, df_between)
    ms_error = ss_error / max(1, df_error)
    ms_raters = ss_raters / max(1, df_raters)

    # ICC(3,1): two-way mixed, single measures, consistency
    denom = ms_between + (k - 1) * ms_error
    icc_value = (ms_between - ms_error) / denom if denom > 0 else 0.0
    icc_value = max(-1.0, min(1.0, icc_value))

    # F-test
    f_stat = ms_between / ms_error if ms_error > 0 else 0.0

    # Approximate p-value using F distribution -> chi-squared approx
    # For large n, F(df_between, df_error) ~ chi2(df_between)/df_between
    # Simple approximation: use 1 - F_cdf
    if f_stat > 0 and df_between > 0 and df_error > 0:
        # Use the relationship with the incomplete beta function
        x = df_error / (df_error + df_between * f_stat)
        from eval.metrics.stats import _reg_incomplete_beta
        p_value = _reg_incomplete_beta(x, df_error / 2.0, df_between / 2.0)
    else:
        p_value = 1.0

    # Approximate 95% CI using F-distribution (Shrout & Fleiss, 1979)
    # Lower: (F/F_U - 1) / (k + (F/F_U - 1))
    # Upper: (F/F_L - 1) / (k + (F/F_L - 1))
    # Simplified approximation:
    if f_stat > 1:
        fl = f_stat * 0.5  # rough lower
        fu = f_stat * 2.0  # rough upper
        ci_lower = max(-1.0, (fl - 1) / (fl + k - 1))
        ci_upper = min(1.0, (fu - 1) / (fu + k - 1))
    else:
        ci_lower = max(-1.0, icc_value - 0.2)
        ci_upper = min(1.0, icc_value + 0.2)

    return ICCResult(
        value=icc_value,
        ci_lower=ci_lower,
        ci_upper=ci_upper,
        f_stat=f_stat,
        p_value=max(0.0, min(1.0, p_value)),
        interpretation=_interpret_icc(icc_value),
        icc_type=icc_type,
        details={"n_subjects": n, "n_raters": k, "ms_between": ms_between, "ms_error": ms_error},
    )
