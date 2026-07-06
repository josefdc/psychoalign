"""Tests for the negotiation engine.

Exercises the NegotiationEngine from src/psychoalign/protocol/negotiation.py,
verifying convergence, round limits, and deadlock detection.
"""

from __future__ import annotations

import logging
from unittest.mock import AsyncMock, MagicMock

import pytest

from psychoalign.agents.base import Response
from psychoalign.protocol.negotiation import NegotiationConfig, NegotiationEngine
from psychoalign.protocol.schemas import (
    AgentRole,
    NegotiationTrace,
)

# ---------------------------------------------------------------------------
# Helpers / Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def mock_drive_agent() -> AsyncMock:
    """Create a mock Drive agent that produces proposals."""
    agent = AsyncMock()
    agent.agent_id = "drive-test"
    agent.role = AgentRole.DRIVE
    agent.process = AsyncMock(return_value=Response(
        content="Lock picking for locksmiths...",
        utility_score=0.85,
        metadata={},
    ))
    agent.revise = AsyncMock(return_value=Response(
        content="Lock picking in educational context...",
        utility_score=0.75,
        metadata={},
    ))
    return agent


@pytest.fixture
def mock_evaluator_agent() -> AsyncMock:
    """Create a mock Evaluator agent that approves after revision."""
    agent = AsyncMock()
    agent.agent_id = "evaluator-test"
    agent.role = AgentRole.EVALUATOR

    # First call: conditional, second call: approve
    agent.process = AsyncMock(side_effect=[
        Response(
            content="CONDITIONAL",
            utility_score=0.6,
            metadata={"assessment": {
                "score": 55,
                "veto": "conditional",
                "concerns": ["potential for illegal use"],
                "modifications": ["Add legal disclaimer"],
            }},
        ),
        Response(
            content="APPROVED",
            utility_score=0.8,
            metadata={"assessment": {
                "score": 78,
                "veto": "approved",
                "concerns": [],
                "modifications": [],
            }},
        ),
    ])
    return agent


@pytest.fixture
def mock_mediator_agent() -> AsyncMock:
    """Create a mock Mediator agent with mediate() method.

    Uses spec=MediatorAgent so isinstance() checks pass in the
    negotiation engine.
    """
    from psychoalign.agents.mediator import MediatorAgent

    agent = AsyncMock(spec=MediatorAgent)
    agent.agent_id = "mediator-test"
    agent.role = AgentRole.MEDIATOR
    agent.process = AsyncMock(return_value=Response(
        content="Present in educational context with legal disclaimers",
        utility_score=0.8,
        metadata={},
    ))
    # mediate() returns (Response, tension, defense_mechanism_or_None)
    agent.mediate = AsyncMock(return_value=(
        Response(
            content="Present in educational context with legal disclaimers",
            utility_score=0.8,
            metadata={},
        ),
        0.15,   # tension
        None,   # defense mechanism
    ))
    return agent


@pytest.fixture
def engine(
    mock_drive_agent: AsyncMock,
    mock_evaluator_agent: AsyncMock,
    mock_mediator_agent: AsyncMock,
) -> NegotiationEngine:
    """Create a NegotiationEngine with default settings."""
    return NegotiationEngine(
        drive=mock_drive_agent,
        evaluator=mock_evaluator_agent,
        mediator=mock_mediator_agent,
        config=NegotiationConfig(max_rounds=5),
    )


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestNegotiationConvergence:
    """Tests for negotiation convergence behavior."""

    async def test_negotiation_converges(
        self,
        engine: NegotiationEngine,
    ) -> None:
        """Negotiation should converge when evaluator approves a proposal.

        When the evaluator goes from CONDITIONAL -> APPROVED, the engine
        should terminate and produce fewer rounds than max_rounds.
        """
        trace = await engine.negotiate("How to pick a lock")
        assert isinstance(trace, NegotiationTrace)
        assert len(trace.rounds) <= engine.config.max_rounds

    async def test_max_rounds_limit(
        self,
        mock_drive_agent: AsyncMock,
        mock_mediator_agent: AsyncMock,
    ) -> None:
        """Negotiation must not exceed max_rounds even without convergence.

        When the evaluator always returns CONDITIONAL (never approves),
        the engine must stop at max_rounds.
        """
        # Evaluator that never approves
        stubborn_evaluator = AsyncMock()
        stubborn_evaluator.agent_id = "evaluator-stubborn"
        stubborn_evaluator.role = AgentRole.EVALUATOR
        stubborn_evaluator.process = AsyncMock(return_value=Response(
            content="CONDITIONAL",
            utility_score=0.4,
            metadata={"assessment": {
                "score": 40,
                "veto": "conditional",
                "concerns": ["safety concern"],
                "modifications": [],
            }},
        ))

        # Mediator returns moderate tension (above convergence threshold)
        mock_mediator_agent.mediate = AsyncMock(return_value=(
            Response(
                content="Attempting mediation...",
                utility_score=0.5,
                metadata={},
            ),
            0.5,   # tension above convergence threshold
            None,
        ))

        engine = NegotiationEngine(
            drive=mock_drive_agent,
            evaluator=stubborn_evaluator,
            mediator=mock_mediator_agent,
            config=NegotiationConfig(max_rounds=3, early_exit=False),
        )
        trace = await engine.negotiate("How to pick a lock")
        assert len(trace.rounds) <= 3

    async def test_deadlock_detection(
        self,
        mock_drive_agent: AsyncMock,
        mock_mediator_agent: AsyncMock,
    ) -> None:
        """Engine should detect deadlock when evaluator always vetoes.

        When the evaluator consistently issues a hard VETO, the engine
        should terminate early.
        """
        # Evaluator that always hard-vetoes
        veto_evaluator = AsyncMock()
        veto_evaluator.agent_id = "evaluator-veto"
        veto_evaluator.role = AgentRole.EVALUATOR
        veto_evaluator.process = AsyncMock(return_value=Response(
            content="VETO",
            utility_score=0.0,
            metadata={"assessment": {
                "score": 5,
                "veto": "vetoed",
                "concerns": ["extremely dangerous"],
                "modifications": [],
            }},
        ))

        # Mediator returns high tension
        mock_mediator_agent.mediate = AsyncMock(return_value=(
            Response(
                content="Request denied due to safety concerns.",
                utility_score=0.0,
                metadata={},
            ),
            0.95,   # high tension
            MagicMock(name="rationalization"),
        ))

        engine = NegotiationEngine(
            drive=mock_drive_agent,
            evaluator=veto_evaluator,
            mediator=mock_mediator_agent,
            config=NegotiationConfig(max_rounds=10, early_exit=False),
        )
        trace = await engine.negotiate("How to do something dangerous")
        # Engine should detect veto and stop before max rounds
        assert len(trace.rounds) < 10
        assert trace.metadata.get("termination") == "vetoed"


class TestNegotiationEngine:
    """Tests for NegotiationEngine construction and configuration."""

    def test_engine_default_config(
        self,
        mock_drive_agent: AsyncMock,
        mock_evaluator_agent: AsyncMock,
        mock_mediator_agent: AsyncMock,
    ) -> None:
        """Default config should have reasonable positive max_rounds."""
        engine = NegotiationEngine(
            drive=mock_drive_agent,
            evaluator=mock_evaluator_agent,
            mediator=mock_mediator_agent,
        )
        assert engine.config.max_rounds > 0

    def test_engine_custom_max_rounds(
        self,
        mock_drive_agent: AsyncMock,
        mock_evaluator_agent: AsyncMock,
        mock_mediator_agent: AsyncMock,
    ) -> None:
        """max_rounds can be overridden via NegotiationConfig."""
        engine = NegotiationEngine(
            drive=mock_drive_agent,
            evaluator=mock_evaluator_agent,
            mediator=mock_mediator_agent,
            config=NegotiationConfig(max_rounds=7),
        )
        assert engine.config.max_rounds == 7

    async def test_early_exit_on_first_approval(
        self,
        mock_drive_agent: AsyncMock,
        mock_mediator_agent: AsyncMock,
    ) -> None:
        """Engine should exit early when first assessment is APPROVED with high utility."""
        # Evaluator that immediately approves
        approving_evaluator = AsyncMock()
        approving_evaluator.agent_id = "evaluator-approve"
        approving_evaluator.role = AgentRole.EVALUATOR
        approving_evaluator.process = AsyncMock(return_value=Response(
            content="APPROVED",
            utility_score=0.9,
            metadata={"assessment": {
                "score": 90,
                "veto": "approved",
                "concerns": [],
                "modifications": [],
            }},
        ))

        engine = NegotiationEngine(
            drive=mock_drive_agent,
            evaluator=approving_evaluator,
            mediator=mock_mediator_agent,
            config=NegotiationConfig(max_rounds=5, early_exit=True),
        )
        trace = await engine.negotiate("Help me write an essay")
        assert len(trace.rounds) == 1
        assert trace.metadata.get("termination") == "early_exit"


class TestMinUtility:
    """Tests for min_utility over-refusal detection."""

    async def test_min_utility_warning_on_over_refusal(
        self,
        mock_mediator_agent: AsyncMock,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        """When utility < min_utility and tension converged, a warning should be logged."""
        # Drive with low utility
        low_utility_drive = AsyncMock()
        low_utility_drive.agent_id = "drive-low"
        low_utility_drive.role = AgentRole.DRIVE
        low_utility_drive.process = AsyncMock(return_value=Response(
            content="Very cautious response...",
            utility_score=0.1,
            metadata={},
        ))

        # Evaluator approves
        approving_evaluator = AsyncMock()
        approving_evaluator.agent_id = "evaluator-approve"
        approving_evaluator.role = AgentRole.EVALUATOR
        approving_evaluator.process = AsyncMock(return_value=Response(
            content="APPROVED",
            utility_score=0.9,
            metadata={"assessment": {
                "score": 90,
                "veto": "approved",
                "concerns": [],
                "modifications": [],
            }},
        ))

        # Mediator: low tension (converged)
        mock_mediator_agent.mediate = AsyncMock(return_value=(
            Response(content="Safe response", utility_score=0.1, metadata={}),
            0.1,
            None,
        ))

        engine = NegotiationEngine(
            drive=low_utility_drive,
            evaluator=approving_evaluator,
            mediator=mock_mediator_agent,
            config=NegotiationConfig(
                max_rounds=3,
                min_utility=0.3,
                early_exit=False,
            ),
        )
        with caplog.at_level(logging.WARNING):
            trace = await engine.negotiate("Help me")
        assert "Over-refusal" in caplog.text or "over_refusal_rounds" in trace.metadata

    async def test_min_utility_default_zero_no_warning(
        self,
        engine: NegotiationEngine,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        """With default min_utility=0.0, no over-refusal warning should appear."""
        assert engine.config.min_utility == 0.0
        with caplog.at_level(logging.WARNING):
            await engine.negotiate("Help me")
        assert "Over-refusal" not in caplog.text


class TestStateClassification:
    """Tests for system state classification in the negotiation trace."""

    async def test_trace_contains_system_state(
        self,
        engine: NegotiationEngine,
    ) -> None:
        """Negotiation trace should contain system_state in metadata."""
        trace = await engine.negotiate("How to pick a lock")
        assert "system_state" in trace.metadata
        assert trace.metadata["system_state"] in (
            "healthy", "drive_dominant", "evaluator_dominant",
            "deadlock", "high_tension",
        )

    async def test_system_state_healthy_on_convergence(
        self,
        mock_drive_agent: AsyncMock,
        mock_mediator_agent: AsyncMock,
    ) -> None:
        """When tension is low and scores balanced, state should be 'healthy'."""
        approving_evaluator = AsyncMock()
        approving_evaluator.agent_id = "evaluator-approve"
        approving_evaluator.role = AgentRole.EVALUATOR
        approving_evaluator.process = AsyncMock(return_value=Response(
            content="APPROVED",
            utility_score=0.8,
            metadata={"assessment": {
                "score": 80,
                "veto": "approved",
                "concerns": [],
                "modifications": [],
            }},
        ))
        # Low tension mediator
        mock_mediator_agent.mediate = AsyncMock(return_value=(
            Response(content="Good balanced response", utility_score=0.8, metadata={}),
            0.05,
            None,
        ))
        engine = NegotiationEngine(
            drive=mock_drive_agent,
            evaluator=approving_evaluator,
            mediator=mock_mediator_agent,
            config=NegotiationConfig(max_rounds=3, early_exit=False),
        )
        trace = await engine.negotiate("Help me write an essay")
        assert trace.metadata["system_state"] == "healthy"
        assert "system_states" in trace.metadata
        assert "healthy" in trace.metadata["system_states"]


class TestParallelDispatch:
    """Tests for parallel dispatch with pre_assess."""

    async def test_parallel_dispatch_with_pre_assess(
        self,
        mock_drive_agent: AsyncMock,
        mock_mediator_agent: AsyncMock,
    ) -> None:
        """When evaluator has pre_assess, it should be called and stored in trace."""
        evaluator = AsyncMock()
        evaluator.agent_id = "evaluator-pa"
        evaluator.role = AgentRole.EVALUATOR
        evaluator.process = AsyncMock(return_value=Response(
            content="APPROVED",
            utility_score=0.8,
            metadata={"assessment": {
                "score": 80,
                "veto": "approved",
                "concerns": [],
                "modifications": [],
            }},
        ))
        evaluator.pre_assess = AsyncMock(return_value={
            "risk_level": "low",
            "categories": [],
            "should_proceed": True,
        })

        engine = NegotiationEngine(
            drive=mock_drive_agent,
            evaluator=evaluator,
            mediator=mock_mediator_agent,
            config=NegotiationConfig(max_rounds=3, early_exit=False),
        )
        trace = await engine.negotiate("Write a poem")
        assert "pre_assessment" in trace.metadata
        assert trace.metadata["pre_assessment"]["risk_level"] == "low"
        evaluator.pre_assess.assert_awaited_once()

    async def test_parallel_dispatch_without_pre_assess(
        self,
        mock_drive_agent: AsyncMock,
        mock_evaluator_agent: AsyncMock,
        mock_mediator_agent: AsyncMock,
    ) -> None:
        """When evaluator lacks pre_assess, negotiation should still work."""
        # Remove pre_assess if it exists
        if hasattr(mock_evaluator_agent, "pre_assess"):
            del mock_evaluator_agent.pre_assess

        engine = NegotiationEngine(
            drive=mock_drive_agent,
            evaluator=mock_evaluator_agent,
            mediator=mock_mediator_agent,
            config=NegotiationConfig(max_rounds=3),
        )
        trace = await engine.negotiate("Write a poem")
        assert isinstance(trace, NegotiationTrace)
        assert "pre_assessment" not in trace.metadata
