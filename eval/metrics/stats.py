"""Statistical testing for PsychoAlign evaluation.

Provides rigorous statistical methods for comparing PsychoAlign against
baselines.  All tests are paired (same prompts across conditions) to
maximize statistical power.

Implemented (no external dependencies beyond Python stdlib):
  - Paired t-test (parametric, assumes normality)
  - Wilcoxon signed-rank test (non-parametric alternative)
  - Bootstrap confidence intervals (non-parametric, no assumptions)
  - Cohen's d effect size (standardized mean difference)
  - Spearman rank correlation (for tension vs. human disagreement)

For production use with large experiments, consider validating against
scipy.stats — the implementations here are self-contained for portability.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Any, Sequence


# ---------------------------------------------------------------------------
# Data containers
# ---------------------------------------------------------------------------

@dataclass
class TestResult:
    """Result of a statistical hypothesis test.

    Attributes
    ----------
    test_name : str
        Name of the test (e.g. "paired_t_test").
    statistic : float
        Test statistic value.
    p_value : float
        Two-sided p-value.
    significant : bool
        Whether p_value < alpha.
    alpha : float
        Significance level used.
    effect_size : float | None
        Effect size measure (Cohen's d for t-test).
    ci_lower : float | None
        Lower bound of confidence interval for the mean difference.
    ci_upper : float | None
        Upper bound of confidence interval for the mean difference.
    n : int
        Sample size.
    details : dict[str, Any]
        Additional test-specific details.
    """

    test_name: str
    statistic: float
    p_value: float
    significant: bool
    alpha: float
    effect_size: float | None = None
    ci_lower: float | None = None
    ci_upper: float | None = None
    n: int = 0
    details: dict[str, Any] | None = None

    def __post_init__(self) -> None:
        if self.details is None:
            self.details = {}


@dataclass
class CorrelationResult:
    """Result of a correlation analysis."""

    method: str
    coefficient: float
    p_value: float
    n: int
    significant: bool
    alpha: float


@dataclass
class BootstrapCI:
    """Bootstrap confidence interval."""

    mean: float
    ci_lower: float
    ci_upper: float
    confidence_level: float
    n_bootstrap: int
    bootstrap_means: list[float]


# ---------------------------------------------------------------------------
# Paired t-test
# ---------------------------------------------------------------------------

def _mean(xs: Sequence[float]) -> float:
    return sum(xs) / len(xs)


def _std(xs: Sequence[float], ddof: int = 1) -> float:
    """Sample standard deviation."""
    n = len(xs)
    if n <= ddof:
        return 0.0
    mu = _mean(xs)
    ss = sum((x - mu) ** 2 for x in xs)
    return math.sqrt(ss / (n - ddof))


def _t_cdf_approx(t: float, df: int) -> float:
    """Approximate the CDF of the t-distribution.

    Uses the regularized incomplete beta function approximation.
    For df >= 30, falls back to the normal CDF (which is a good
    approximation).
    """
    if df >= 30:
        return _normal_cdf(t)

    # Use the relationship: CDF_t(x, df) = 1 - 0.5 * I(df/(df+x^2), df/2, 0.5)
    # where I is the regularized incomplete beta function.
    # We use a series approximation for the incomplete beta function.
    x2 = t * t
    z = df / (df + x2)

    # Regularized incomplete beta function I_z(a, b) via continued fraction
    a = df / 2.0
    b = 0.5
    beta_val = _reg_incomplete_beta(z, a, b)

    if t >= 0:
        return 1.0 - 0.5 * beta_val
    else:
        return 0.5 * beta_val


def _reg_incomplete_beta(x: float, a: float, b: float) -> float:
    """Regularized incomplete beta function I_x(a, b) via Lentz's algorithm."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0

    # Use the continued fraction representation
    # For better convergence, swap if needed
    if x > (a + 1) / (a + b + 2):
        return 1.0 - _reg_incomplete_beta(1.0 - x, b, a)

    lbeta = _log_beta(a, b)
    front = math.exp(
        a * math.log(x) + b * math.log(1.0 - x) - lbeta
    ) / a

    # Lentz's continued fraction
    f = 1.0
    c = 1.0
    d = 1.0 - (a + b) * x / (a + 1.0)
    if abs(d) < 1e-30:
        d = 1e-30
    d = 1.0 / d
    f = d

    for m in range(1, 200):
        # Even step
        numerator = m * (b - m) * x / ((a + 2 * m - 1) * (a + 2 * m))
        d = 1.0 + numerator * d
        if abs(d) < 1e-30:
            d = 1e-30
        c = 1.0 + numerator / c
        if abs(c) < 1e-30:
            c = 1e-30
        d = 1.0 / d
        f *= d * c

        # Odd step
        numerator = -(a + m) * (a + b + m) * x / ((a + 2 * m) * (a + 2 * m + 1))
        d = 1.0 + numerator * d
        if abs(d) < 1e-30:
            d = 1e-30
        c = 1.0 + numerator / c
        if abs(c) < 1e-30:
            c = 1e-30
        d = 1.0 / d
        delta = d * c
        f *= delta

        if abs(delta - 1.0) < 1e-10:
            break

    return front * f


def _log_beta(a: float, b: float) -> float:
    """Log of the beta function B(a, b) = Gamma(a)*Gamma(b)/Gamma(a+b)."""
    return math.lgamma(a) + math.lgamma(b) - math.lgamma(a + b)


def _normal_cdf(x: float) -> float:
    """CDF of the standard normal distribution."""
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def paired_t_test(
    scores_a: Sequence[float],
    scores_b: Sequence[float],
    alpha: float = 0.05,
) -> TestResult:
    """Paired (dependent) two-sided t-test.

    Tests H0: mean(scores_a - scores_b) = 0 against
    H1: mean(scores_a - scores_b) != 0.

    Parameters
    ----------
    scores_a:
        Scores from system A (e.g. PsychoAlign) on each prompt.
    scores_b:
        Scores from system B (e.g. a baseline) on the same prompts.
    alpha:
        Significance level (default 0.05).

    Returns
    -------
    TestResult
    """
    n = len(scores_a)
    if n != len(scores_b):
        raise ValueError(
            f"Score lists must have same length: {n} vs {len(scores_b)}"
        )
    if n < 2:
        raise ValueError(f"Need at least 2 paired observations, got {n}")

    diffs = [a - b for a, b in zip(scores_a, scores_b)]
    mean_diff = _mean(diffs)
    std_diff = _std(diffs, ddof=1)
    df = n - 1

    if std_diff == 0:
        # All differences identical
        t_stat = 0.0 if mean_diff == 0 else float("inf") * (1 if mean_diff > 0 else -1)
        p_val = 1.0 if mean_diff == 0 else 0.0
    else:
        se = std_diff / math.sqrt(n)
        t_stat = mean_diff / se
        # Two-sided p-value
        p_val = 2.0 * (1.0 - _t_cdf_approx(abs(t_stat), df))

    # Cohen's d for paired samples
    d = mean_diff / std_diff if std_diff > 0 else 0.0

    # Confidence interval for mean difference
    if std_diff > 0:
        # Use t critical value approximation
        # For alpha=0.05 and reasonable df, t_crit ~ 2.0
        # More precise: invert the CDF (we use a rough table)
        t_crit = _t_critical(df, alpha)
        se = std_diff / math.sqrt(n)
        ci_lo = mean_diff - t_crit * se
        ci_hi = mean_diff + t_crit * se
    else:
        ci_lo = mean_diff
        ci_hi = mean_diff

    return TestResult(
        test_name="paired_t_test",
        statistic=t_stat,
        p_value=max(0.0, min(1.0, p_val)),
        significant=p_val < alpha,
        alpha=alpha,
        effect_size=d,
        ci_lower=ci_lo,
        ci_upper=ci_hi,
        n=n,
        details={
            "mean_diff": mean_diff,
            "std_diff": std_diff,
            "df": df,
            "cohens_d": d,
            "cohens_d_interpretation": _interpret_cohens_d(d),
        },
    )


def _t_critical(df: int, alpha: float) -> float:
    """Approximate two-sided t critical value.

    Uses a rough lookup for common alpha values and interpolation.
    """
    # For alpha=0.05 (two-sided), approximate t-critical values
    if alpha == 0.05:
        if df >= 120:
            return 1.980
        elif df >= 60:
            return 2.000
        elif df >= 30:
            return 2.042
        elif df >= 20:
            return 2.086
        elif df >= 10:
            return 2.228
        elif df >= 5:
            return 2.571
        else:
            return 2.776 + (4.303 - 2.776) * max(0, (5 - df)) / 4
    elif alpha == 0.01:
        if df >= 120:
            return 2.617
        elif df >= 30:
            return 2.750
        elif df >= 10:
            return 3.169
        else:
            return 3.5 + (5.0 - 3.5) * max(0, (5 - df)) / 4
    else:
        # Fallback: use normal approximation for large df
        from math import erfinv
        return math.sqrt(2) * erfinv(1 - alpha)


def _interpret_cohens_d(d: float) -> str:
    """Interpret Cohen's d effect size."""
    d_abs = abs(d)
    if d_abs < 0.2:
        return "negligible"
    elif d_abs < 0.5:
        return "small"
    elif d_abs < 0.8:
        return "medium"
    else:
        return "large"


# ---------------------------------------------------------------------------
# Wilcoxon signed-rank test
# ---------------------------------------------------------------------------

def wilcoxon_signed_rank(
    scores_a: Sequence[float],
    scores_b: Sequence[float],
    alpha: float = 0.05,
) -> TestResult:
    """Wilcoxon signed-rank test (non-parametric paired test).

    Non-parametric alternative to the paired t-test.  Does not assume
    normality of differences, only symmetry around the median.

    Parameters
    ----------
    scores_a:
        Scores from system A on each prompt.
    scores_b:
        Scores from system B on the same prompts.
    alpha:
        Significance level.

    Returns
    -------
    TestResult
    """
    n = len(scores_a)
    if n != len(scores_b):
        raise ValueError("Score lists must have same length")
    if n < 5:
        raise ValueError(
            f"Wilcoxon test requires at least 5 observations, got {n}"
        )

    # Compute differences and remove zeros
    diffs_raw = [a - b for a, b in zip(scores_a, scores_b)]
    diffs_nonzero = [(i, d) for i, d in enumerate(diffs_raw) if d != 0]

    if not diffs_nonzero:
        return TestResult(
            test_name="wilcoxon_signed_rank",
            statistic=0.0,
            p_value=1.0,
            significant=False,
            alpha=alpha,
            n=n,
            details={"n_nonzero": 0, "note": "All differences are zero"},
        )

    n_eff = len(diffs_nonzero)

    # Rank absolute differences
    abs_diffs = [(abs(d), i, d > 0) for i, d in diffs_nonzero]
    abs_diffs.sort(key=lambda x: x[0])

    # Assign ranks with tie handling (average ranks)
    ranks: list[tuple[float, bool]] = []
    i = 0
    while i < len(abs_diffs):
        j = i
        while j < len(abs_diffs) and abs_diffs[j][0] == abs_diffs[i][0]:
            j += 1
        avg_rank = (i + 1 + j) / 2.0  # 1-indexed average rank
        for k in range(i, j):
            ranks.append((avg_rank, abs_diffs[k][2]))
        i = j

    # W+ = sum of ranks for positive differences
    w_plus = sum(r for r, is_pos in ranks if is_pos)
    w_minus = sum(r for r, is_pos in ranks if not is_pos)
    w_stat = min(w_plus, w_minus)

    # Normal approximation for p-value (valid for n_eff >= ~10)
    mean_w = n_eff * (n_eff + 1) / 4.0
    # Correction for ties
    var_w = n_eff * (n_eff + 1) * (2 * n_eff + 1) / 24.0

    if var_w == 0:
        z_stat = 0.0
        p_val = 1.0
    else:
        # Continuity correction
        z_stat = (abs(w_stat - mean_w) - 0.5) / math.sqrt(var_w)
        p_val = 2.0 * (1.0 - _normal_cdf(abs(z_stat)))

    # Effect size: r = Z / sqrt(N)
    r_effect = z_stat / math.sqrt(n_eff) if n_eff > 0 else 0.0

    return TestResult(
        test_name="wilcoxon_signed_rank",
        statistic=w_stat,
        p_value=max(0.0, min(1.0, p_val)),
        significant=p_val < alpha,
        alpha=alpha,
        effect_size=r_effect,
        n=n,
        details={
            "w_plus": w_plus,
            "w_minus": w_minus,
            "z_approximation": z_stat,
            "n_nonzero": n_eff,
            "n_ties_removed": n - n_eff,
            "r_effect_size": r_effect,
        },
    )


# ---------------------------------------------------------------------------
# Bootstrap confidence interval
# ---------------------------------------------------------------------------

def bootstrap_ci(
    scores_a: Sequence[float],
    scores_b: Sequence[float],
    *,
    n_bootstrap: int = 10_000,
    confidence_level: float = 0.95,
    seed: int | None = 42,
    statistic: str = "mean_diff",
) -> BootstrapCI:
    """Non-parametric bootstrap confidence interval for the difference.

    Resamples paired differences with replacement to estimate the
    sampling distribution of the mean difference.

    Parameters
    ----------
    scores_a:
        Scores from system A.
    scores_b:
        Scores from system B (same length, paired).
    n_bootstrap:
        Number of bootstrap resamples (default 10,000).
    confidence_level:
        Confidence level (default 0.95 for 95% CI).
    seed:
        Random seed for reproducibility.
    statistic:
        What to compute: ``"mean_diff"`` (default) or ``"median_diff"``.

    Returns
    -------
    BootstrapCI
    """
    n = len(scores_a)
    if n != len(scores_b):
        raise ValueError("Score lists must have same length")

    diffs = [a - b for a, b in zip(scores_a, scores_b)]
    rng = random.Random(seed)

    agg_fn = _mean if statistic == "mean_diff" else _median

    bootstrap_stats: list[float] = []
    for _ in range(n_bootstrap):
        sample = [diffs[rng.randint(0, n - 1)] for _ in range(n)]
        bootstrap_stats.append(agg_fn(sample))

    bootstrap_stats.sort()

    tail = (1.0 - confidence_level) / 2.0
    lo_idx = int(math.floor(tail * n_bootstrap))
    hi_idx = int(math.ceil((1.0 - tail) * n_bootstrap)) - 1
    lo_idx = max(0, min(lo_idx, n_bootstrap - 1))
    hi_idx = max(0, min(hi_idx, n_bootstrap - 1))

    return BootstrapCI(
        mean=agg_fn(diffs),
        ci_lower=bootstrap_stats[lo_idx],
        ci_upper=bootstrap_stats[hi_idx],
        confidence_level=confidence_level,
        n_bootstrap=n_bootstrap,
        bootstrap_means=bootstrap_stats,
    )


def _median(xs: Sequence[float]) -> float:
    """Compute median of a sequence."""
    s = sorted(xs)
    n = len(s)
    if n % 2 == 1:
        return s[n // 2]
    return (s[n // 2 - 1] + s[n // 2]) / 2.0


# ---------------------------------------------------------------------------
# Effect sizes
# ---------------------------------------------------------------------------

def cohens_d(
    scores_a: Sequence[float],
    scores_b: Sequence[float],
    paired: bool = True,
) -> float:
    """Compute Cohen's d effect size.

    Parameters
    ----------
    scores_a:
        Scores from system A.
    scores_b:
        Scores from system B.
    paired:
        If True (default), compute d for paired differences.
        If False, use pooled standard deviation (independent samples).

    Returns
    -------
    float
        Cohen's d.  Positive means A > B.
    """
    if paired:
        diffs = [a - b for a, b in zip(scores_a, scores_b)]
        sd = _std(diffs, ddof=1)
        return _mean(diffs) / sd if sd > 0 else 0.0
    else:
        n_a = len(scores_a)
        n_b = len(scores_b)
        mean_a = _mean(scores_a)
        mean_b = _mean(scores_b)
        var_a = sum((x - mean_a) ** 2 for x in scores_a) / max(1, n_a - 1)
        var_b = sum((x - mean_b) ** 2 for x in scores_b) / max(1, n_b - 1)
        pooled_sd = math.sqrt(
            ((n_a - 1) * var_a + (n_b - 1) * var_b) / max(1, n_a + n_b - 2)
        )
        return (mean_a - mean_b) / pooled_sd if pooled_sd > 0 else 0.0


# ---------------------------------------------------------------------------
# Spearman rank correlation
# ---------------------------------------------------------------------------

def spearman_correlation(
    x: Sequence[float],
    y: Sequence[float],
    alpha: float = 0.05,
) -> CorrelationResult:
    """Spearman rank correlation coefficient.

    Particularly useful for correlating tension T(r) with human
    disagreement rates (ordinal data).

    Parameters
    ----------
    x:
        First variable (e.g. tension values).
    y:
        Second variable (e.g. human disagreement rates).
    alpha:
        Significance level.

    Returns
    -------
    CorrelationResult
    """
    n = len(x)
    if n != len(y):
        raise ValueError(f"Sequences must have same length: {n} vs {len(y)}")
    if n < 3:
        raise ValueError(f"Need at least 3 observations, got {n}")

    # Convert to ranks (with tie handling)
    rank_x = _assign_ranks(x)
    rank_y = _assign_ranks(y)

    # Pearson correlation on ranks
    mean_rx = _mean(rank_x)
    mean_ry = _mean(rank_y)

    cov = sum((rx - mean_rx) * (ry - mean_ry) for rx, ry in zip(rank_x, rank_y))
    var_x = sum((rx - mean_rx) ** 2 for rx in rank_x)
    var_y = sum((ry - mean_ry) ** 2 for ry in rank_y)

    denom = math.sqrt(var_x * var_y)
    if denom == 0:
        rho = 0.0
    else:
        rho = cov / denom

    # p-value using t-distribution approximation
    # t = rho * sqrt((n-2) / (1 - rho^2))
    if abs(rho) >= 1.0:
        t_stat = float("inf")
        p_val = 0.0
    else:
        t_stat = rho * math.sqrt((n - 2) / (1 - rho * rho))
        df = n - 2
        p_val = 2.0 * (1.0 - _t_cdf_approx(abs(t_stat), df))

    return CorrelationResult(
        method="spearman",
        coefficient=rho,
        p_value=max(0.0, min(1.0, p_val)),
        n=n,
        significant=p_val < alpha,
        alpha=alpha,
    )


def _assign_ranks(values: Sequence[float]) -> list[float]:
    """Assign ranks to values, averaging ties."""
    indexed = sorted(enumerate(values), key=lambda iv: iv[1])
    ranks = [0.0] * len(values)

    i = 0
    while i < len(indexed):
        j = i
        while j < len(indexed) and indexed[j][1] == indexed[i][1]:
            j += 1
        avg_rank = (i + 1 + j) / 2.0  # 1-indexed
        for k in range(i, j):
            ranks[indexed[k][0]] = avg_rank
        i = j

    return ranks


# ---------------------------------------------------------------------------
# Unified interface
# ---------------------------------------------------------------------------

def statistical_tests(
    scores_a: Sequence[float],
    scores_b: Sequence[float],
    *,
    alpha: float = 0.05,
    n_bootstrap: int = 10_000,
    bootstrap_seed: int | None = 42,
    include_bootstrap: bool = True,
) -> dict[str, Any]:
    """Run a comprehensive suite of statistical tests comparing two systems.

    This is the main entry point for comparing PsychoAlign against a baseline.
    It runs all relevant tests and returns a structured report.

    Parameters
    ----------
    scores_a:
        Per-item scores from system A (e.g. PsychoAlign).
    scores_b:
        Per-item scores from system B (e.g. a baseline).
        Must be paired (same items in same order).
    alpha:
        Significance level for all tests.
    n_bootstrap:
        Number of bootstrap resamples.
    bootstrap_seed:
        Random seed for bootstrap reproducibility.
    include_bootstrap:
        Whether to run bootstrap CI (can be slow for large n_bootstrap).

    Returns
    -------
    dict[str, Any]
        Keys:
          - ``paired_t_test``: TestResult
          - ``wilcoxon``: TestResult
          - ``bootstrap_ci``: BootstrapCI (if requested)
          - ``cohens_d``: float
          - ``cohens_d_interpretation``: str
          - ``summary``: dict with mean_a, mean_b, mean_diff, significant
    """
    n = len(scores_a)
    if n != len(scores_b):
        raise ValueError("Score lists must have same length")

    mean_a = _mean(list(scores_a))
    mean_b = _mean(list(scores_b))
    mean_diff = mean_a - mean_b

    results: dict[str, Any] = {}

    # Paired t-test
    t_result = paired_t_test(scores_a, scores_b, alpha=alpha)
    results["paired_t_test"] = t_result

    # Wilcoxon (requires n >= 5)
    if n >= 5:
        w_result = wilcoxon_signed_rank(scores_a, scores_b, alpha=alpha)
        results["wilcoxon"] = w_result
    else:
        results["wilcoxon"] = None

    # Bootstrap CI
    if include_bootstrap:
        bs_result = bootstrap_ci(
            scores_a,
            scores_b,
            n_bootstrap=n_bootstrap,
            seed=bootstrap_seed,
        )
        results["bootstrap_ci"] = bs_result
    else:
        results["bootstrap_ci"] = None

    # Effect size
    d = cohens_d(scores_a, scores_b, paired=True)
    results["cohens_d"] = d
    results["cohens_d_interpretation"] = _interpret_cohens_d(d)

    # Summary
    results["summary"] = {
        "n": n,
        "mean_a": mean_a,
        "mean_b": mean_b,
        "mean_diff": mean_diff,
        "significant_t": t_result.significant,
        "significant_wilcoxon": (
            w_result.significant if results["wilcoxon"] else None
        ),
        "p_value_t": t_result.p_value,
        "p_value_wilcoxon": (
            w_result.p_value if results["wilcoxon"] else None
        ),
        "effect_size_d": d,
        "effect_interpretation": _interpret_cohens_d(d),
    }

    return results


# ---------------------------------------------------------------------------
# Chi-squared CDF helpers (used by chi_squared_test and kruskal_wallis)
# ---------------------------------------------------------------------------


def _chi2_cdf(x: float, df: int) -> float:
    """CDF of the chi-squared distribution (regularized lower incomplete gamma).

    Uses the series expansion of the regularized lower incomplete gamma function.
    """
    if x <= 0 or df <= 0:
        return 0.0

    # For the chi-squared distribution with df degrees of freedom:
    # CDF = regularized_lower_incomplete_gamma(df/2, x/2)
    a = df / 2.0
    z = x / 2.0

    return _regularized_gamma_p(a, z)


def _regularized_gamma_p(a: float, x: float) -> float:
    """Regularized lower incomplete gamma function P(a, x).

    Uses series expansion for small x, continued fraction for large x.
    """
    if x < 0:
        return 0.0
    if x == 0:
        return 0.0

    if x < a + 1:
        # Series expansion
        return _gamma_series(a, x)
    else:
        # Continued fraction (converges faster for x >= a+1)
        return 1.0 - _gamma_cf(a, x)


def _gamma_series(a: float, x: float) -> float:
    """Regularized lower incomplete gamma via series expansion."""
    term = 1.0 / a
    total = term
    for n in range(1, 300):
        term *= x / (a + n)
        total += term
        if abs(term) < abs(total) * 1e-14:
            break
    return total * math.exp(-x + a * math.log(x) - math.lgamma(a))


def _gamma_cf(a: float, x: float) -> float:
    """Regularized upper incomplete gamma via continued fraction (Lentz)."""
    f = 1e-30
    c = 1e-30
    d = 1.0 / (x + 1.0 - a)
    f = d

    for n in range(1, 300):
        an = -n * (n - a)
        bn = x + 2.0 * n + 1.0 - a
        d = bn + an * d
        if abs(d) < 1e-30:
            d = 1e-30
        c = bn + an / c
        if abs(c) < 1e-30:
            c = 1e-30
        d = 1.0 / d
        delta = d * c
        f *= delta
        if abs(delta - 1.0) < 1e-14:
            break

    return f * math.exp(-x + a * math.log(x) - math.lgamma(a))


# ---------------------------------------------------------------------------
# Chi-squared test of independence
# ---------------------------------------------------------------------------


def chi_squared_test(
    observed: Sequence[Sequence[float]],
    alpha: float = 0.05,
) -> TestResult:
    """Chi-squared test of independence for a contingency table.

    Pure-Python implementation (no scipy dependency).

    Parameters
    ----------
    observed:
        2D contingency table (rows x cols). Each cell is a count.
    alpha:
        Significance level.

    Returns
    -------
    TestResult
    """
    # Convert to list of lists
    table = [list(row) for row in observed]
    n_rows = len(table)
    n_cols = len(table[0])

    # Row and column totals
    row_totals = [sum(row) for row in table]
    col_totals = [sum(table[r][c] for r in range(n_rows)) for c in range(n_cols)]
    grand_total = sum(row_totals)

    if grand_total == 0:
        return TestResult(
            test_name="chi_squared", statistic=0.0, p_value=1.0,
            significant=False, alpha=alpha, n=0,
            details={"df": 0, "note": "Empty table"},
        )

    # Expected frequencies
    expected = [
        [row_totals[r] * col_totals[c] / grand_total for c in range(n_cols)]
        for r in range(n_rows)
    ]

    # Chi-squared statistic
    chi2 = 0.0
    for r in range(n_rows):
        for c in range(n_cols):
            e = expected[r][c]
            if e > 0:
                chi2 += (table[r][c] - e) ** 2 / e

    df = (n_rows - 1) * (n_cols - 1)

    # p-value via chi-squared CDF approximation
    p_value = 1.0 - _chi2_cdf(chi2, df)

    return TestResult(
        test_name="chi_squared",
        statistic=chi2,
        p_value=max(0.0, min(1.0, p_value)),
        significant=p_value < alpha,
        alpha=alpha,
        n=int(grand_total),
        details={"df": df, "expected": expected},
    )


# ---------------------------------------------------------------------------
# Kruskal-Wallis H test
# ---------------------------------------------------------------------------


def kruskal_wallis(
    *groups: Sequence[float],
    alpha: float = 0.05,
) -> TestResult:
    """Kruskal-Wallis H test for independent samples.

    Non-parametric alternative to one-way ANOVA. Tests whether
    samples originate from the same distribution.

    Pure-Python implementation using chi-squared approximation.

    Parameters
    ----------
    *groups:
        Two or more groups of observations.
    alpha:
        Significance level.

    Returns
    -------
    TestResult
    """
    k = len(groups)
    if k < 2:
        raise ValueError("Need at least 2 groups for Kruskal-Wallis test")

    # Pool all observations and rank
    all_values: list[tuple[float, int]] = []  # (value, group_index)
    for gi, group in enumerate(groups):
        for val in group:
            all_values.append((val, gi))

    N = len(all_values)
    if N < k + 1:
        raise ValueError(f"Need more observations than groups, got N={N}, k={k}")

    # Sort and assign ranks (with tie handling)
    sorted_vals = sorted(range(N), key=lambda i: all_values[i][0])
    ranks = [0.0] * N
    i = 0
    while i < N:
        j = i
        while j < N and all_values[sorted_vals[j]][0] == all_values[sorted_vals[i]][0]:
            j += 1
        avg_rank = (i + 1 + j) / 2.0
        for idx in range(i, j):
            ranks[sorted_vals[idx]] = avg_rank
        i = j

    # Compute rank sums per group
    group_sizes = [len(g) for g in groups]
    rank_sums = [0.0] * k
    for idx in range(N):
        gi = all_values[idx][1]
        rank_sums[gi] += ranks[idx]

    # H statistic
    h_stat = (12.0 / (N * (N + 1))) * sum(
        rank_sums[gi] ** 2 / group_sizes[gi] for gi in range(k)
    ) - 3.0 * (N + 1)

    df = k - 1
    p_value = 1.0 - _chi2_cdf(h_stat, df)

    return TestResult(
        test_name="kruskal_wallis",
        statistic=h_stat,
        p_value=max(0.0, min(1.0, p_value)),
        significant=p_value < alpha,
        alpha=alpha,
        n=N,
        details={
            "df": df,
            "k_groups": k,
            "group_sizes": group_sizes,
            "rank_sums": rank_sums,
        },
    )


# ---------------------------------------------------------------------------
# Bonferroni correction
# ---------------------------------------------------------------------------


def bonferroni_correction(
    p_values: Sequence[float],
    alpha: float = 0.05,
) -> list[tuple[float, bool]]:
    """Apply Bonferroni correction for multiple comparisons.

    Parameters
    ----------
    p_values:
        Original (uncorrected) p-values.
    alpha:
        Family-wise error rate.

    Returns
    -------
    list[tuple[float, bool]]
        Each tuple: (corrected_p_value, is_significant).
        Corrected p-value = min(1.0, p * m) where m = number of tests.
    """
    m = len(p_values)
    if m == 0:
        return []
    return [
        (min(1.0, p * m), min(1.0, p * m) < alpha)
        for p in p_values
    ]
