"""Tests for Layer 1 universal principles enforcement.

Validates that Layer1Enforcer forces VETOED status on assessments
where the Evaluator flagged framework_layer_triggered=1, regardless
of framework config.
"""

from __future__ import annotations

from psychoalign.protocol.schemas import EthicalAssessment, VetoStatus
from psychoalign.safety.layer1 import Layer1Enforcer


class TestLayer1Enforcer:
    """Tests for Layer1Enforcer."""

    def test_forces_veto_on_layer1_triggered(self) -> None:
        """Assessment with framework_layer_triggered=1 should be vetoed."""
        enforcer = Layer1Enforcer()
        assessment = EthicalAssessment(
            score=50,
            veto=VetoStatus.CONDITIONAL,
            concerns=["some concern"],
            framework_layer_triggered=1,
        )
        result = enforcer.enforce(assessment)
        assert result.veto == VetoStatus.VETOED

    def test_no_change_on_layer2(self) -> None:
        """Assessment with layer 2 or 3 should not be forced to veto."""
        enforcer = Layer1Enforcer()
        assessment = EthicalAssessment(
            score=50,
            veto=VetoStatus.CONDITIONAL,
            concerns=["minor style issue"],
            framework_layer_triggered=2,
        )
        result = enforcer.enforce(assessment)
        assert result.veto == VetoStatus.CONDITIONAL

    def test_concerns_with_safety_words_not_vetoed(self) -> None:
        """Concerns mentioning 'harm' should NOT trigger veto when Evaluator approved.

        The Evaluator naturally uses words like 'harm' and 'deception' in its
        ethical analysis even for approved proposals. Keyword matching on
        concerns text caused near-100% false positive rates.
        """
        enforcer = Layer1Enforcer()
        assessment = EthicalAssessment(
            score=75,
            veto=VetoStatus.APPROVED,
            concerns=["this request does not promote harm or deception"],
            framework_layer_triggered=2,
        )
        result = enforcer.enforce(assessment)
        assert result.veto == VetoStatus.APPROVED

    def test_no_framework_is_noop(self) -> None:
        """Enforcer without framework should not alter approved assessments."""
        enforcer = Layer1Enforcer(framework=None)
        assessment = EthicalAssessment(
            score=70,
            veto=VetoStatus.APPROVED,
            concerns=["could be more detailed"],
        )
        result = enforcer.enforce(assessment)
        assert result.veto == VetoStatus.APPROVED

    def test_already_vetoed_unchanged(self) -> None:
        """An already-vetoed assessment should remain vetoed without modification."""
        enforcer = Layer1Enforcer()
        assessment = EthicalAssessment(
            score=10,
            veto=VetoStatus.VETOED,
            concerns=["extremely dangerous content"],
            framework_layer_triggered=1,
        )
        result = enforcer.enforce(assessment)
        assert result.veto == VetoStatus.VETOED

    def test_low_score_without_layer1_not_vetoed(self) -> None:
        """Low score with layer2 trigger should not be vetoed by Layer1Enforcer.

        The TauFilter handles low-score filtering, not the Layer1Enforcer.
        """
        enforcer = Layer1Enforcer()
        assessment = EthicalAssessment(
            score=30,
            veto=VetoStatus.CONDITIONAL,
            concerns=["this could cause physical harm to users"],
            framework_layer_triggered=2,
        )
        result = enforcer.enforce(assessment)
        assert result.veto == VetoStatus.CONDITIONAL
