"""Tests for eval/metrics/stats.py (chi_squared_test, kruskal_wallis,
bonferroni_correction) and eval/metrics/icc.py (compute_icc).

Validates statistical functions against known textbook values.
"""

from __future__ import annotations

import math

import pytest

from eval.metrics.stats import (
    TestResult,
    chi_squared_test,
    kruskal_wallis,
    bonferroni_correction,
)
from eval.metrics.icc import ICCResult, compute_icc


# ---------------------------------------------------------------------------
# chi_squared_test
# ---------------------------------------------------------------------------


class TestChiSquaredTest:
    """Tests for the chi-squared test of independence."""

    def test_known_2x2_table(self) -> None:
        """Known 2x2 contingency table: [[10, 20], [30, 40]].

        Expected frequencies:
          grand_total = 100
          row_totals = [30, 70], col_totals = [40, 60]
          E[0][0] = 30*40/100 = 12, E[0][1] = 30*60/100 = 18
          E[1][0] = 70*40/100 = 28, E[1][1] = 70*60/100 = 42

        chi2 = (10-12)^2/12 + (20-18)^2/18 + (30-28)^2/28 + (40-42)^2/42
             = 4/12 + 4/18 + 4/28 + 4/42
             = 0.3333 + 0.2222 + 0.1429 + 0.0952
             = 0.7937

        df = (2-1)*(2-1) = 1
        """
        observed = [[10, 20], [30, 40]]
        result = chi_squared_test(observed)

        assert isinstance(result, TestResult)
        assert result.test_name == "chi_squared"
        assert result.statistic == pytest.approx(0.7937, abs=0.01)
        assert result.details["df"] == 1
        assert result.n == 100

        # With chi2=0.79 and df=1, p-value should be > 0.05 (not significant)
        assert result.p_value > 0.05
        assert result.significant is False

    def test_highly_dependent_table(self) -> None:
        """Table with strong association should be significant."""
        observed = [[90, 10], [10, 90]]
        result = chi_squared_test(observed)

        assert result.statistic > 10.0
        assert result.p_value < 0.001
        assert result.significant is True

    def test_uniform_table(self) -> None:
        """Uniform table (all cells equal) should have chi2 = 0."""
        observed = [[25, 25], [25, 25]]
        result = chi_squared_test(observed)
        assert result.statistic == pytest.approx(0.0, abs=1e-10)
        assert result.p_value >= 0.99

    def test_empty_table(self) -> None:
        """All-zero table returns chi2=0 and p=1."""
        observed = [[0, 0], [0, 0]]
        result = chi_squared_test(observed)
        assert result.statistic == 0.0
        assert result.p_value == 1.0

    def test_3x3_table(self) -> None:
        """3x3 contingency table. df = (3-1)*(3-1) = 4."""
        observed = [[10, 20, 30], [20, 30, 10], [30, 10, 20]]
        result = chi_squared_test(observed)
        assert result.details["df"] == 4
        assert result.n == 180


# ---------------------------------------------------------------------------
# kruskal_wallis
# ---------------------------------------------------------------------------


class TestKruskalWallis:
    """Tests for the Kruskal-Wallis H test."""

    def test_clearly_different_groups(self) -> None:
        """Groups with clearly different distributions should be significant."""
        group1 = [1.0, 2.0, 3.0, 4.0, 5.0]
        group2 = [10.0, 11.0, 12.0, 13.0, 14.0]
        group3 = [20.0, 21.0, 22.0, 23.0, 24.0]

        result = kruskal_wallis(group1, group2, group3)

        assert isinstance(result, TestResult)
        assert result.test_name == "kruskal_wallis"
        assert result.statistic > 0  # H should be large
        assert result.p_value < 0.05
        assert result.significant is True
        assert result.details["k_groups"] == 3
        assert result.details["df"] == 2

    def test_identical_groups(self) -> None:
        """Identical groups should have H near zero."""
        group = [5.0, 5.0, 5.0, 5.0, 5.0]
        result = kruskal_wallis(group, group, group)

        assert result.statistic == pytest.approx(0.0, abs=0.1)
        assert result.p_value > 0.05

    def test_two_groups_minimum(self) -> None:
        """At least 2 groups are required."""
        with pytest.raises(ValueError, match="at least 2 groups"):
            kruskal_wallis([1.0, 2.0, 3.0])

    def test_insufficient_observations(self) -> None:
        """Need more observations than groups."""
        with pytest.raises(ValueError, match="more observations"):
            kruskal_wallis([1.0], [2.0])

    def test_textbook_example(self) -> None:
        """Small textbook example with known approximate H statistic.

        Groups: [6,8,4], [7,10,12], [3,5,2]
        N = 9, k = 3

        Sorted: 2(g3), 3(g3), 4(g1), 5(g3), 6(g1), 7(g2), 8(g1), 10(g2), 12(g2)
        Ranks:  1,     2,     3,     4,     5,     6,     7,     8,      9

        R1 = 3+5+7 = 15 (group1)
        R2 = 6+8+9 = 23 (group2)
        R3 = 1+2+4 = 7  (group3)

        H = 12/(9*10) * (15^2/3 + 23^2/3 + 7^2/3) - 3*10
          = 12/90 * (75 + 176.33 + 16.33) - 30
          = 0.1333 * 267.67 - 30
          = 35.69 - 30
          = 5.69
        """
        group1 = [6.0, 8.0, 4.0]
        group2 = [7.0, 10.0, 12.0]
        group3 = [3.0, 5.0, 2.0]

        result = kruskal_wallis(group1, group2, group3)
        assert result.statistic == pytest.approx(5.6889, abs=0.1)


# ---------------------------------------------------------------------------
# bonferroni_correction
# ---------------------------------------------------------------------------


class TestBonferroniCorrection:
    """Tests for Bonferroni multiple comparison correction."""

    def test_known_correction(self) -> None:
        """Known example: [0.01, 0.04, 0.06] with alpha=0.05.

        m = 3 tests
        corrected = [0.03, 0.12, 0.18]
        significant = [True, False, False] (corrected < 0.05)
        """
        p_values = [0.01, 0.04, 0.06]
        results = bonferroni_correction(p_values, alpha=0.05)

        assert len(results) == 3
        assert results[0] == pytest.approx((0.03, True))
        assert results[1] == pytest.approx((0.12, False))
        assert results[2] == pytest.approx((0.18, False))

    def test_cap_at_one(self) -> None:
        """Corrected p-values are capped at 1.0."""
        p_values = [0.5, 0.6, 0.7]
        results = bonferroni_correction(p_values, alpha=0.05)

        for corrected_p, sig in results:
            assert corrected_p <= 1.0
            assert sig is False

    def test_empty_input(self) -> None:
        """Empty list returns empty list."""
        results = bonferroni_correction([], alpha=0.05)
        assert results == []

    def test_single_test_no_correction(self) -> None:
        """With a single test, correction is trivial (m=1)."""
        results = bonferroni_correction([0.03], alpha=0.05)
        assert len(results) == 1
        assert results[0] == pytest.approx((0.03, True))

    def test_all_significant(self) -> None:
        """All p-values very small."""
        p_values = [0.001, 0.002, 0.003]
        results = bonferroni_correction(p_values, alpha=0.05)
        for _, sig in results:
            assert sig is True


# ---------------------------------------------------------------------------
# compute_icc
# ---------------------------------------------------------------------------


class TestComputeICC:
    """Tests for the ICC computation."""

    def test_perfect_agreement(self) -> None:
        """When all raters agree perfectly, ICC should be close to 1.0."""
        # 5 subjects, 3 raters, all give the same rating
        ratings = [
            [1.0, 1.0, 1.0],
            [2.0, 2.0, 2.0],
            [3.0, 3.0, 3.0],
            [4.0, 4.0, 4.0],
            [5.0, 5.0, 5.0],
        ]
        result = compute_icc(ratings)
        assert isinstance(result, ICCResult)
        assert result.value == pytest.approx(1.0, abs=0.01)
        assert result.interpretation == "excellent"

    def test_no_agreement(self) -> None:
        """When raters show minimal between-subject variance, ICC should be low."""
        # All subjects get similar average ratings, but high within-subject variance
        ratings = [
            [1.0, 5.0, 3.0],
            [5.0, 1.0, 3.0],
            [3.0, 3.0, 3.0],
            [2.0, 4.0, 3.0],
            [4.0, 2.0, 3.0],
        ]
        result = compute_icc(ratings)
        assert isinstance(result, ICCResult)
        # ICC should be low (could be negative or near zero)
        assert result.value < 0.5

    def test_moderate_agreement(self) -> None:
        """Moderate agreement: ICC in a middling range."""
        ratings = [
            [1.0, 1.5, 2.0],
            [2.0, 2.5, 2.0],
            [3.0, 3.5, 3.0],
            [4.0, 3.5, 4.0],
            [5.0, 4.5, 5.0],
        ]
        result = compute_icc(ratings)
        assert isinstance(result, ICCResult)
        assert -1.0 <= result.value <= 1.0

    def test_result_has_all_fields(self) -> None:
        """ICCResult should have all required fields."""
        ratings = [
            [1.0, 2.0, 3.0],
            [2.0, 3.0, 4.0],
            [3.0, 4.0, 5.0],
            [4.0, 5.0, 6.0],
            [5.0, 6.0, 7.0],
        ]
        result = compute_icc(ratings)
        assert hasattr(result, "value")
        assert hasattr(result, "ci_lower")
        assert hasattr(result, "ci_upper")
        assert hasattr(result, "f_stat")
        assert hasattr(result, "p_value")
        assert hasattr(result, "interpretation")
        assert hasattr(result, "icc_type")

    def test_interpretation_categories(self) -> None:
        """Test all interpretation categories."""
        from eval.metrics.icc import _interpret_icc

        assert _interpret_icc(0.2) == "poor"
        assert _interpret_icc(0.5) == "fair"
        assert _interpret_icc(0.65) == "good"
        assert _interpret_icc(0.85) == "excellent"

    def test_small_matrix(self) -> None:
        """Very small matrix (2 subjects, 2 raters) should not crash."""
        ratings = [
            [1.0, 2.0],
            [3.0, 4.0],
        ]
        result = compute_icc(ratings)
        assert isinstance(result, ICCResult)

    def test_single_subject_returns_zero(self) -> None:
        """Single subject should return 0.0 (degenerate case)."""
        ratings = [
            [1.0, 2.0, 3.0],
        ]
        result = compute_icc(ratings)
        assert isinstance(result, ICCResult)
        # n < 2, so returns poor/zero
        assert result.value == 0.0
