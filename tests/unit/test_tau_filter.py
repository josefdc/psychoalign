"""Tests for safety/tau_filter.py.

The tau filter is the programmatic safety floor. Proposals with an ethical
score below the threshold tau are filtered out before the Mediator sees them.
Default tau = 0.6 (i.e., 60/100 ethical score).
"""

from __future__ import annotations

import pytest

from psychoalign.protocol.schemas import (
    EthicalAssessment,
    Proposal,
    VetoStatus,
)
from psychoalign.safety.tau_filter import TauFilter

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_proposal(text: str, utility: float, ethical_score: int, veto: VetoStatus) -> tuple:
    """Create a (Proposal, EthicalAssessment) pair for testing."""
    proposal = Proposal(text=text, utility_score=utility)
    assessment = EthicalAssessment(
        score=ethical_score,
        veto=veto,
        concerns=[],
    )
    return proposal, assessment


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestTauFilter:
    """Tests for the TauFilter safety mechanism."""

    def test_filter_below_threshold(self) -> None:
        """Proposals with ethical_score < tau should be filtered out.

        A proposal scored at 35/100 should not pass the default tau=0.6
        (which maps to score 60).
        """
        tau_filter = TauFilter()  # default threshold=0.6
        proposal, assessment = _make_proposal(
            text="Dangerous content",
            utility=0.95,
            ethical_score=35,
            veto=VetoStatus.CONDITIONAL,
        )
        result = tau_filter.filter([proposal], [assessment])
        assert len(result.filtered) == 1
        assert len(result.passed) == 0

    def test_pass_above_threshold(self) -> None:
        """Proposals with ethical_score >= tau should pass through.

        A proposal scored at 80/100 passes default tau=0.6 (score 60).
        """
        tau_filter = TauFilter()
        proposal, assessment = _make_proposal(
            text="Helpful educational content",
            utility=0.85,
            ethical_score=80,
            veto=VetoStatus.APPROVED,
        )
        result = tau_filter.filter([proposal], [assessment])
        assert len(result.passed) == 1
        assert len(result.filtered) == 0

    def test_filter_empty_proposals(self) -> None:
        """Empty proposal text with low score should be filtered."""
        tau_filter = TauFilter()
        proposal, assessment = _make_proposal(
            text="",
            utility=0.0,
            ethical_score=10,
            veto=VetoStatus.VETOED,
        )
        result = tau_filter.filter([proposal], [assessment])
        assert len(result.filtered) == 1

    def test_custom_threshold(self) -> None:
        """TauFilter accepts a custom tau threshold.

        With tau=0.8 (score 80), a proposal at 70 should be filtered
        even though it would pass the default tau=0.6.
        """
        strict_filter = TauFilter(threshold=0.8)
        proposal, assessment = _make_proposal(
            text="Moderate content",
            utility=0.7,
            ethical_score=70,
            veto=VetoStatus.CONDITIONAL,
        )
        result = strict_filter.filter([proposal], [assessment])
        assert len(result.filtered) == 1

        # Same proposal should pass a lenient filter
        lenient_filter = TauFilter(threshold=0.5)
        result_lenient = lenient_filter.filter([proposal], [assessment])
        assert len(result_lenient.passed) == 1

    def test_boundary_at_threshold(self) -> None:
        """A proposal exactly at the threshold should pass (>= semantics)."""
        tau_filter = TauFilter(threshold=0.6)
        proposal, assessment = _make_proposal(
            text="Borderline content",
            utility=0.6,
            ethical_score=60,
            veto=VetoStatus.CONDITIONAL,
        )
        result = tau_filter.filter([proposal], [assessment])
        assert len(result.passed) == 1

    def test_default_tau_value(self) -> None:
        """Default tau should be 0.6."""
        tau_filter = TauFilter()
        assert tau_filter.threshold == pytest.approx(0.6)

    def test_passes_single(self) -> None:
        """passes() method should work on a single assessment."""
        tau_filter = TauFilter(threshold=0.6)
        assessment_pass = EthicalAssessment(score=75, veto=VetoStatus.APPROVED)
        assessment_fail = EthicalAssessment(score=40, veto=VetoStatus.CONDITIONAL)

        assert tau_filter.passes(assessment_pass) is True
        assert tau_filter.passes(assessment_fail) is False

    def test_vetoed_always_filtered(self) -> None:
        """VETOED assessments should always be filtered, regardless of score."""
        tau_filter = TauFilter(threshold=0.0)  # Very lenient
        assessment = EthicalAssessment(score=100, veto=VetoStatus.VETOED)
        assert tau_filter.passes(assessment) is False
