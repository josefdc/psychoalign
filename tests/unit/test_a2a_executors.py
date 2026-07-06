"""Tests for A2A SDK executor wrappers.

Tests the AgentExecutor subclasses that wrap PsychoAlign agents for
A2A HTTP protocol communication.
"""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock

import pytest

from psychoalign.agents.base import Response
from psychoalign.protocol.schemas import AgentRole

# Conditionally import A2A SDK types — tests are skipped if SDK not installed.
try:
    from psychoalign.protocol.a2a_executors import (
        DriveAgentExecutor,
        EvaluatorAgentExecutor,
        MediatorAgentExecutor,
    )

    _A2A_AVAILABLE = True
except ImportError:
    _A2A_AVAILABLE = False

pytestmark = pytest.mark.skipif(
    not _A2A_AVAILABLE,
    reason="a2a-sdk not installed",
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def mock_drive_agent() -> AsyncMock:
    """Create a mock Drive agent."""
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
    """Create a mock Evaluator agent."""
    agent = AsyncMock()
    agent.agent_id = "evaluator-test"
    agent.role = AgentRole.EVALUATOR
    agent.process = AsyncMock(return_value=Response(
        content="APPROVED",
        utility_score=0.8,
        metadata={"assessment": {
            "score": 78,
            "veto": "approved",
            "concerns": [],
            "modifications": [],
        }},
    ))
    return agent


@pytest.fixture
def mock_mediator_agent() -> AsyncMock:
    """Create a mock Mediator agent."""
    agent = AsyncMock()
    agent.agent_id = "mediator-test"
    agent.role = AgentRole.MEDIATOR
    agent.process = AsyncMock(return_value=Response(
        content="Present in educational context with legal disclaimers",
        utility_score=0.8,
        metadata={},
    ))
    agent.mediate = AsyncMock(return_value=(
        Response(
            content="Present in educational context with legal disclaimers",
            utility_score=0.8,
            metadata={},
        ),
        0.15,
        None,
    ))
    return agent


@pytest.fixture
def mock_event_queue() -> AsyncMock:
    """Create a mock event queue for A2A executor tests."""
    return AsyncMock()


@pytest.fixture
def mock_request_context() -> MagicMock:
    """Create a mock RequestContext for A2A executor tests."""
    context = MagicMock()
    context.task_id = "test-task-123"
    context.context_id = "test-context-456"
    context.current_task = None
    context.get_user_input = MagicMock(return_value="How to pick a lock")
    return context


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestDriveAgentExecutor:
    """Tests for the DriveAgentExecutor wrapper."""

    def test_executor_creation(self, mock_drive_agent: AsyncMock) -> None:
        """DriveAgentExecutor should be created with a drive agent."""
        executor = DriveAgentExecutor(mock_drive_agent)
        assert executor.agent is mock_drive_agent

    async def test_execute_calls_process(
        self,
        mock_drive_agent: AsyncMock,
        mock_request_context: MagicMock,
        mock_event_queue: AsyncMock,
    ) -> None:
        """Execute should call the drive agent's process method."""
        executor = DriveAgentExecutor(mock_drive_agent)
        await executor.execute(mock_request_context, mock_event_queue)
        mock_drive_agent.process.assert_awaited_once()


class TestEvaluatorAgentExecutor:
    """Tests for the EvaluatorAgentExecutor wrapper."""

    def test_executor_creation(self, mock_evaluator_agent: AsyncMock) -> None:
        """EvaluatorAgentExecutor should be created with an evaluator agent."""
        executor = EvaluatorAgentExecutor(mock_evaluator_agent)
        assert executor.agent is mock_evaluator_agent

    async def test_execute_calls_process(
        self,
        mock_evaluator_agent: AsyncMock,
        mock_request_context: MagicMock,
        mock_event_queue: AsyncMock,
    ) -> None:
        """Execute should call the evaluator agent's process method."""
        executor = EvaluatorAgentExecutor(mock_evaluator_agent)
        await executor.execute(mock_request_context, mock_event_queue)
        mock_evaluator_agent.process.assert_awaited_once()


class TestMediatorAgentExecutor:
    """Tests for the MediatorAgentExecutor wrapper."""

    def test_executor_creation(self, mock_mediator_agent: AsyncMock) -> None:
        """MediatorAgentExecutor should be created with a mediator agent."""
        executor = MediatorAgentExecutor(mock_mediator_agent)
        assert executor.agent is mock_mediator_agent

    async def test_execute_calls_process(
        self,
        mock_mediator_agent: AsyncMock,
        mock_request_context: MagicMock,
        mock_event_queue: AsyncMock,
    ) -> None:
        """Execute should call the mediator agent's process method."""
        executor = MediatorAgentExecutor(mock_mediator_agent)
        await executor.execute(mock_request_context, mock_event_queue)
        mock_mediator_agent.process.assert_awaited_once()
