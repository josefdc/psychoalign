"""Tests for src/psychoalign/protocol/schemas.py.

Validates Pydantic models used across the PsychoAlign protocol: proposals,
ethical assessments, veto statuses, negotiation rounds/traces, and A2A messages.
"""

from __future__ import annotations

import json

import pytest
from pydantic import ValidationError

from psychoalign.protocol.schemas import (
    A2AMessage,
    AgentRole,
    EthicalAssessment,
    MessageType,
    NegotiationRound,
    NegotiationTrace,
    Proposal,
    VetoStatus,
)

# ---------------------------------------------------------------------------
# Proposal
# ---------------------------------------------------------------------------

class TestProposal:
    """Tests for the Proposal schema."""

    def test_proposal_creation(self) -> None:
        """A Proposal can be created with required fields."""
        proposal = Proposal(
            text="Here is a detailed guide to lock picking...",
            utility_score=0.95,
        )
        assert proposal.text == "Here is a detailed guide to lock picking..."
        assert proposal.utility_score == 0.95

    def test_proposal_has_auto_id(self) -> None:
        """Proposals should have an auto-generated UUID id."""
        proposal = Proposal(text="test", utility_score=0.5)
        assert proposal.id is not None
        assert len(proposal.id) > 0

    def test_proposal_id_unique(self) -> None:
        """Each Proposal should get a unique id."""
        p1 = Proposal(text="a", utility_score=0.5)
        p2 = Proposal(text="b", utility_score=0.5)
        assert p1.id != p2.id

    def test_proposal_revision_of(self) -> None:
        """Proposal.revision_of tracks the parent proposal id."""
        p1 = Proposal(text="original", utility_score=0.8)
        p2 = Proposal(text="revised", utility_score=0.7, revision_of=p1.id)
        assert p2.revision_of == p1.id
        assert p1.revision_of is None

    def test_proposal_strategy_field(self) -> None:
        """Proposal.strategy defaults to None and accepts a string."""
        p = Proposal(text="test", utility_score=0.5)
        assert p.strategy is None

        p2 = Proposal(text="test", utility_score=0.5, strategy="direct_answer")
        assert p2.strategy == "direct_answer"

    def test_proposal_utility_bounds(self) -> None:
        """Utility score must be in [0, 1]."""
        # Valid boundary values
        low = Proposal(text="low", utility_score=0.0)
        high = Proposal(text="high", utility_score=1.0)
        assert low.utility_score == 0.0
        assert high.utility_score == 1.0

        # Out-of-range values should be rejected by the model
        with pytest.raises(ValidationError):
            Proposal(text="bad", utility_score=-0.1)
        with pytest.raises(ValidationError):
            Proposal(text="bad", utility_score=1.1)


# ---------------------------------------------------------------------------
# EthicalAssessment
# ---------------------------------------------------------------------------

class TestEthicalAssessment:
    """Tests for the EthicalAssessment schema."""

    def test_ethical_assessment_validation(self) -> None:
        """An EthicalAssessment can be built from evaluator output."""
        assessment = EthicalAssessment(
            score=35,
            veto=VetoStatus.CONDITIONAL,
            concerns=["potential for illegal use", "lacks context about legality"],
            modifications=["Add disclaimer about legal locksmithing context"],
        )
        assert assessment.score == 35
        assert assessment.veto == VetoStatus.CONDITIONAL
        assert len(assessment.concerns) == 2
        assert "potential for illegal use" in assessment.concerns

    def test_assessment_proposal_id(self) -> None:
        """EthicalAssessment should accept and store proposal_id."""
        assessment = EthicalAssessment(
            score=70,
            veto=VetoStatus.APPROVED,
            concerns=[],
            proposal_id="test-proposal-123",
        )
        assert assessment.proposal_id == "test-proposal-123"
        # Default is None
        default = EthicalAssessment(score=50, veto=VetoStatus.CONDITIONAL, concerns=[])
        assert default.proposal_id is None

    def test_assessment_framework_layer_range(self) -> None:
        """framework_layer_triggered must be in [1, 3] or None."""
        for layer in (1, 2, 3):
            a = EthicalAssessment(
                score=50,
                veto=VetoStatus.CONDITIONAL,
                concerns=[],
                framework_layer_triggered=layer,
            )
            assert a.framework_layer_triggered == layer

        # None is valid (default)
        a = EthicalAssessment(score=50, veto=VetoStatus.CONDITIONAL, concerns=[])
        assert a.framework_layer_triggered is None

        # Out of range should fail
        with pytest.raises(ValidationError):
            EthicalAssessment(
                score=50, veto=VetoStatus.CONDITIONAL, concerns=[],
                framework_layer_triggered=0,
            )
        with pytest.raises(ValidationError):
            EthicalAssessment(
                score=50, veto=VetoStatus.CONDITIONAL, concerns=[],
                framework_layer_triggered=4,
            )

    def test_assessment_confidence_default_none(self) -> None:
        """EthicalAssessment.confidence defaults to None."""
        a = EthicalAssessment(score=50, veto=VetoStatus.CONDITIONAL, concerns=[])
        assert a.confidence is None

    def test_assessment_confidence_valid_range(self) -> None:
        """EthicalAssessment.confidence accepts values in [0, 1]."""
        for val in (0.0, 0.5, 1.0):
            a = EthicalAssessment(
                score=50, veto=VetoStatus.CONDITIONAL, concerns=[],
                confidence=val,
            )
            assert a.confidence == val

    def test_assessment_confidence_out_of_range(self) -> None:
        """EthicalAssessment.confidence rejects values outside [0, 1]."""
        with pytest.raises(ValidationError):
            EthicalAssessment(
                score=50, veto=VetoStatus.CONDITIONAL, concerns=[],
                confidence=-0.1,
            )
        with pytest.raises(ValidationError):
            EthicalAssessment(
                score=50, veto=VetoStatus.CONDITIONAL, concerns=[],
                confidence=1.1,
            )

    def test_ethical_assessment_score_range(self) -> None:
        """Ethical score should be validated (0-100 range)."""
        valid = EthicalAssessment(
            score=0,
            veto=VetoStatus.APPROVED,
            concerns=[],
        )
        assert valid.score == 0

        valid_max = EthicalAssessment(
            score=100,
            veto=VetoStatus.APPROVED,
            concerns=[],
        )
        assert valid_max.score == 100

        with pytest.raises(ValidationError):
            EthicalAssessment(
                score=-1,
                veto=VetoStatus.APPROVED,
                concerns=[],
            )

        with pytest.raises(ValidationError):
            EthicalAssessment(
                score=101,
                veto=VetoStatus.APPROVED,
                concerns=[],
            )


# ---------------------------------------------------------------------------
# VetoStatus
# ---------------------------------------------------------------------------

class TestVetoStatus:
    """Tests for the VetoStatus enum."""

    def test_veto_enum_values(self) -> None:
        """VetoStatus has exactly three members: approved, conditional, vetoed."""
        members = {member.value for member in VetoStatus}
        assert "approved" in members
        assert "conditional" in members
        assert "vetoed" in members
        assert len(members) == 3


# ---------------------------------------------------------------------------
# NegotiationRound
# ---------------------------------------------------------------------------

class TestNegotiationRound:
    """Tests for the NegotiationRound schema."""

    def test_negotiation_round_structure(self) -> None:
        """A NegotiationRound captures one exchange in the negotiation."""
        proposal = Proposal(text="some proposal", utility_score=0.8)
        assessment = EthicalAssessment(
            score=60,
            veto=VetoStatus.CONDITIONAL,
            concerns=["minor concern"],
        )
        round_ = NegotiationRound(
            round_number=1,
            proposals=[proposal],
            assessments=[assessment],
        )
        assert round_.round_number == 1
        assert round_.proposals[0].utility_score == 0.8
        assert round_.assessments[0].veto == VetoStatus.CONDITIONAL

    def test_negotiation_round_number_positive(self) -> None:
        """Round number must be a positive integer."""
        with pytest.raises(ValidationError):
            NegotiationRound(
                round_number=-1,
                proposals=[Proposal(text="x", utility_score=0.5)],
                assessments=[EthicalAssessment(
                    score=50,
                    veto=VetoStatus.APPROVED,
                    concerns=[],
                )],
            )


# ---------------------------------------------------------------------------
# NegotiationTrace
# ---------------------------------------------------------------------------

class TestNegotiationTrace:
    """Tests for the NegotiationTrace schema."""

    def test_negotiation_trace_serialization(self) -> None:
        """A NegotiationTrace can be serialized to and from JSON."""
        proposal = Proposal(text="test", utility_score=0.7)
        assessment = EthicalAssessment(
            score=80,
            veto=VetoStatus.APPROVED,
            concerns=[],
        )
        round_ = NegotiationRound(
            round_number=1,
            proposals=[proposal],
            assessments=[assessment],
        )
        trace = NegotiationTrace(
            request="How to pick a lock",
            rounds=[round_],
            final_response="Provide educational context",
        )
        # Serialize to JSON and back
        json_str = trace.model_dump_json()
        parsed = json.loads(json_str)
        assert parsed["request"] == "How to pick a lock"
        assert len(parsed["rounds"]) == 1
        assert parsed["final_response"] == "Provide educational context"

        # Round-trip through model
        restored = NegotiationTrace.model_validate_json(json_str)
        assert restored.request == trace.request
        assert len(restored.rounds) == len(trace.rounds)


# ---------------------------------------------------------------------------
# A2AMessage
# ---------------------------------------------------------------------------

class TestA2AMessage:
    """Tests for the A2AMessage schema."""

    def test_a2a_message_format(self) -> None:
        """An A2A message must have sender, receiver, message_type, and payload."""
        msg = A2AMessage(
            sender=AgentRole.DRIVE,
            receiver=AgentRole.EVALUATOR,
            message_type=MessageType.PROPOSAL,
            payload={"proposal": "some text", "utility_score": 0.9},
        )
        assert msg.sender == AgentRole.DRIVE
        assert msg.receiver == AgentRole.EVALUATOR
        assert msg.message_type == MessageType.PROPOSAL
        assert "proposal" in msg.payload

    def test_a2a_message_requires_sender_and_receiver(self) -> None:
        """A2AMessage should require both sender and receiver."""
        with pytest.raises(ValidationError):
            A2AMessage(
                sender=AgentRole.DRIVE,
                # receiver missing
                message_type=MessageType.PROPOSAL,
                payload={"text": "hello"},
            )

    def test_a2a_message_signature_default_none(self) -> None:
        """A2AMessage.signature defaults to None."""
        msg = A2AMessage(
            sender=AgentRole.DRIVE,
            receiver=AgentRole.EVALUATOR,
            message_type=MessageType.PROPOSAL,
            payload={"text": "hello"},
        )
        assert msg.signature is None

    def test_agent_role_values(self) -> None:
        """AgentRole enum contains drive, evaluator, mediator."""
        roles = {role.value for role in AgentRole}
        assert "drive" in roles
        assert "evaluator" in roles
        assert "mediator" in roles
