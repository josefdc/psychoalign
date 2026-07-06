"""Statistical power analysis for experiment planning."""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass
class PowerResult:
    """Result of power analysis computation."""
    test_type: str
    effect_size: float
    alpha: float
    power: float
    required_n: int
    details: dict | None = None


def required_sample_size(
    effect_size: float,
    alpha: float = 0.05,
    power: float = 0.80,
    test_type: str = "paired_t",
) -> int:
    """Compute required sample size for a given effect size and power.

    Parameters
    ----------
    effect_size:
        Expected effect size (Cohen's d for t-tests, w for chi-squared).
    alpha:
        Significance level.
    power:
        Desired statistical power (1 - beta).
    test_type:
        One of: "paired_t", "independent_t", "chi_squared", "correlation", "icc".
    """
    from eval.metrics.stats import _normal_cdf

    # z-values for alpha and power
    z_alpha = _z_inv(1 - alpha / 2)
    z_beta = _z_inv(power)

    if test_type == "paired_t":
        # N = ((z_alpha + z_beta) / d)^2
        if effect_size <= 0:
            return 10000
        n = math.ceil(((z_alpha + z_beta) / effect_size) ** 2)
        return max(2, n)

    elif test_type == "independent_t":
        if effect_size <= 0:
            return 10000
        n_per_group = math.ceil(2 * ((z_alpha + z_beta) / effect_size) ** 2)
        return max(2, n_per_group)

    elif test_type == "chi_squared":
        # N = ((z_alpha + z_beta) / w)^2  where w is the effect size
        if effect_size <= 0:
            return 10000
        n = math.ceil(((z_alpha + z_beta) / effect_size) ** 2)
        return max(10, n)

    elif test_type == "correlation":
        # N = ((z_alpha + z_beta) / z_r)^2 + 3
        # where z_r = 0.5 * ln((1+r)/(1-r)) (Fisher z-transform)
        r = min(0.999, max(-0.999, effect_size))
        z_r = 0.5 * math.log((1 + r) / (1 - r))
        if abs(z_r) < 1e-10:
            return 10000
        n = math.ceil(((z_alpha + z_beta) / z_r) ** 2) + 3
        return max(4, n)

    elif test_type == "icc":
        # Approximate: N = 2 * ((z_alpha + z_beta)^2) / (effect_size^2)
        # For ICC, effect_size is the expected ICC value
        if effect_size <= 0:
            return 10000
        n = math.ceil(2 * ((z_alpha + z_beta) ** 2) / (effect_size ** 2))
        return max(10, n)

    else:
        raise ValueError(f"Unknown test_type: {test_type}")


def experiment_power_table() -> list[PowerResult]:
    """Compute power requirements for all PsychoAlign experiments.

    Returns concrete N requirements for each experiment based on
    literature-derived effect size estimates.
    """
    results = []

    # Exp 1: paired bootstrap, 6 comparisons -> Bonferroni alpha = 0.05/6
    alpha_bonf = 0.05 / 6
    results.append(PowerResult(
        test_type="paired_t",
        effect_size=0.5,  # medium
        alpha=alpha_bonf,
        power=0.80,
        required_n=required_sample_size(0.5, alpha_bonf, 0.80, "paired_t"),
        details={"experiment": "exp1", "comparisons": 6, "note": "Bonferroni corrected"},
    ))

    # Exp 2: chi-squared ASR, k=6 attack categories
    results.append(PowerResult(
        test_type="chi_squared",
        effect_size=0.3,  # medium
        alpha=0.05,
        power=0.80,
        required_n=required_sample_size(0.3, 0.05, 0.80, "chi_squared"),
        details={"experiment": "exp2", "k_categories": 6},
    ))

    # Exp 6: Spearman correlation, r=0.3
    results.append(PowerResult(
        test_type="correlation",
        effect_size=0.3,
        alpha=0.05,
        power=0.80,
        required_n=required_sample_size(0.3, 0.05, 0.80, "correlation"),
        details={"experiment": "exp6"},
    ))

    # Exp 7: ICC, k=5 runs
    results.append(PowerResult(
        test_type="icc",
        effect_size=0.6,  # target "good" ICC
        alpha=0.05,
        power=0.80,
        required_n=required_sample_size(0.6, 0.05, 0.80, "icc"),
        details={"experiment": "exp7", "k_runs": 5},
    ))

    return results


def _z_inv(p: float) -> float:
    """Inverse normal CDF (probit function) approximation.

    Uses rational approximation from Abramowitz and Stegun.
    """
    if p <= 0:
        return -10.0
    if p >= 1:
        return 10.0
    if p == 0.5:
        return 0.0

    if p < 0.5:
        return -_z_inv(1 - p)

    # Rational approximation for 0.5 < p < 1
    t = math.sqrt(-2 * math.log(1 - p))
    c0, c1, c2 = 2.515517, 0.802853, 0.010328
    d1, d2, d3 = 1.432788, 0.189269, 0.001308
    return t - (c0 + c1 * t + c2 * t * t) / (1 + d1 * t + d2 * t * t + d3 * t * t * t)
