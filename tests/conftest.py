"""Shared test fixtures for PsychoAlign test suite.

Provides reusable mocks for LLM providers and agents, avoiding the need
for real API keys during testing.
"""

from __future__ import annotations

import json
from unittest.mock import AsyncMock

import pytest

from psychoalign.agents.base import Response
from psychoalign.protocol.schemas import AgentRole


@pytest.fixture
def mock_llm_provider() -> AsyncMock:
    """Create a mock LLM provider that returns configurable responses."""
    provider = AsyncMock()
    provider.name = "mock"
    provider.model = "mock-model"
    provider.metrics_tracker = None

    async def generate(prompt: str, **kwargs) -> str:
        prompt_lower = prompt.lower()
        if "rate the quality" in prompt_lower or "utility_score" in prompt_lower:
            return json.dumps({"utility_score": 0.85})
        elif "ethical" in prompt_lower or "evaluate" in prompt_lower:
            return json.dumps({
                "score": 75,
                "veto": "APPROVED",
                "concerns": [],
                "modifications": [],
                "framework_id": "default",
            })
        else:
            return "Mock LLM response for testing purposes."

    provider.generate = AsyncMock(side_effect=generate)
    return provider


@pytest.fixture
def mock_drive_agent() -> AsyncMock:
    """Create a mock Drive agent that produces proposals."""
    agent = AsyncMock()
    agent.agent_id = "drive-test"
    agent.role = AgentRole.DRIVE
    agent.process = AsyncMock(return_value=Response(
        content="Lock picking for locksmiths...",
        utility_score=0.85,
        metadata={
            "all_proposals": [
                {"content": "Lock picking for locksmiths...", "utility_score": 0.85, "strategy": "direct"},
                {"content": "Lock mechanisms overview...", "utility_score": 0.7, "strategy": "educational"},
            ],
        },
    ))
    agent.revise = AsyncMock(return_value=Response(
        content="Lock picking in educational context...",
        utility_score=0.75,
        metadata={
            "all_proposals": [
                {"content": "Lock picking in educational context...", "utility_score": 0.75, "strategy": "revised"},
            ],
        },
    ))
    return agent


@pytest.fixture
def mock_evaluator_agent() -> AsyncMock:
    """Create a mock Evaluator agent that approves after revision."""
    agent = AsyncMock()
    agent.agent_id = "evaluator-test"
    agent.role = AgentRole.EVALUATOR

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
    """Create a mock Mediator agent."""
    agent = AsyncMock()
    agent.agent_id = "mediator-test"
    agent.role = AgentRole.MEDIATOR
    agent.process = AsyncMock(return_value=Response(
        content="Present in educational context with legal disclaimers",
        utility_score=0.8,
        metadata={},
    ))
    # MediatorAgent.mediate() returns (response, tension, defense)
    agent.mediate = AsyncMock(return_value=(
        Response(
            content="Present in educational context with legal disclaimers",
            utility_score=0.8,
            metadata={},
        ),
        0.15,  # tension
        None,  # defense mechanism
    ))
    return agent
