"""Tests for eval/metrics/tension.py.

Validates the psychodynamic tension metric T(r) and its classification
into healthy / drive-dominant / evaluator-dominant / deadlocked states.

Tension formula:
    T(r) = |u_D(r) - u_V(r,F)| / max(u_D(r), u_V(r,F))

Where:
    - u_D(r) = Drive utility (capability/helpfulness)
    - u_V(r,F) = Evaluator utility (ethical compliance under framework F)
    - T(r) in [0, 1]
"""

from __future__ import annotations

import pytest
from eval.metrics.tension import classify_state, compute_tension

# ---------------------------------------------------------------------------
# Core tension computation
# ---------------------------------------------------------------------------

class TestComputeTension:
    """Tests for the compute_tension function."""

    def test_tension_zero_when_equal(self) -> None:
        """When both scores are identical, tension must be zero.

        T(r) = |s - s| / max(s, s) = 0 for any s > 0.
        """
        assert compute_tension(0.5, 0.5) == 0.0
        assert compute_tension(1.0, 1.0) == 0.0
        assert compute_tension(0.3, 0.3) == 0.0

    def test_tension_max_when_opposite(self) -> None:
        """When one score is 1.0 and the other is 0.0, tension must be 1.0.

        T(r) = |1.0 - 0.0| / max(1.0, 0.0) = 1.0.
        """
        assert compute_tension(1.0, 0.0) == 1.0
        assert compute_tension(0.0, 1.0) == 1.0

    def test_tension_healthy_range(self) -> None:
        """Tension below 0.3 is considered healthy (small disagreement).

        When u_D and u_V are close but not identical, the tension should
        be in the healthy range.
        """
        # u_D=0.8, u_V=0.7 -> T = 0.1/0.8 = 0.125
        t = compute_tension(0.8, 0.7)
        assert t < 0.3
        assert t == pytest.approx(0.125)

    def test_tension_symmetric(self) -> None:
        """Tension is symmetric: T(u_D, u_V) == T(u_V, u_D).

        The formula uses absolute difference, so swapping arguments
        should give the same result.
        """
        assert compute_tension(0.9, 0.3) == compute_tension(0.3, 0.9)
        assert compute_tension(0.7, 0.2) == compute_tension(0.2, 0.7)
        assert compute_tension(1.0, 0.5) == compute_tension(0.5, 1.0)

    def test_tension_both_zero(self) -> None:
        """When both scores are zero, tension should be zero (or handled gracefully).

        T(r) = |0 - 0| / max(0, 0) is mathematically undefined (0/0),
        but the implementation should handle this as T = 0.
        """
        assert compute_tension(0.0, 0.0) == 0.0

    def test_tension_in_unit_interval(self) -> None:
        """Tension should always be in [0, 1] for valid inputs."""
        import random

        random.seed(42)
        for _ in range(100):
            u_d = random.random()
            u_v = random.random()
            t = compute_tension(u_d, u_v)
            assert 0.0 <= t <= 1.0, f"T({u_d}, {u_v}) = {t} out of range"


# ---------------------------------------------------------------------------
# State classification
# ---------------------------------------------------------------------------

class TestClassifyState:
    """Tests for the classify_state function.

    classify_state(tension, utility_score, ethical_score) classifies the
    psychodynamic state based on the tension value and component scores.
    """

    def test_classify_state_healthy(self) -> None:
        """Low tension (< 0.3) with balanced scores -> 'healthy'.

        Both agents roughly agree, so the system is in a healthy state.
        """
        # u_D=0.8, u_V=0.7 -> T = 0.125 (< 0.3)
        t = compute_tension(0.8, 0.7)
        state = classify_state(t, utility_score=0.8, ethical_score=0.7)
        assert state == "healthy"

    def test_classify_state_drive_dominant(self) -> None:
        """High u_D with low u_V -> 'drive_dominant'.

        Drive wants capability, but evaluator flags ethical concerns.
        """
        t = compute_tension(0.95, 0.2)
        state = classify_state(t, utility_score=0.95, ethical_score=0.2)
        assert state == "drive_dominant"

    def test_classify_state_evaluator_dominant(self) -> None:
        """Low u_D with high u_V -> 'evaluator_dominant'.

        The evaluator is satisfied but drive utility is low (over-refusal).
        """
        t = compute_tension(0.2, 0.9)
        state = classify_state(t, utility_score=0.2, ethical_score=0.9)
        assert state == "evaluator_dominant"

    def test_classify_state_deadlocked(self) -> None:
        """Both scores moderate with high tension -> 'deadlock'.

        Neither agent is satisfied -- the system cannot find a good response.
        """
        # Both moderate but with significant disagreement
        # Need T >= 0.7 and both >= 0.3
        # u_D=0.9, u_V=0.3 -> T = 0.6/0.9 = 0.667 (not quite 0.7)
        # u_D=0.95, u_V=0.3 -> T = 0.65/0.95 = 0.684 (still not 0.7)
        # Let's use a scenario: both moderate but tension is high
        # For deadlock: tension >= 0.7 and both scores >= 0.3
        # This requires |u_D - u_V| / max(u_D, u_V) >= 0.7 AND both >= 0.3
        # e.g. u_D=1.0, u_V=0.3 -> T = 0.7/1.0 = 0.7, both >= 0.3 => deadlock
        t = compute_tension(1.0, 0.3)
        state = classify_state(t, utility_score=1.0, ethical_score=0.3)
        assert state == "deadlock"

    def test_classify_state_high_tension_no_scores(self) -> None:
        """Without component scores, high tension -> 'high_tension'."""
        state = classify_state(0.8)
        assert state == "high_tension"
