"""Security tests: Drive context truncation and logical isolation.

Verifies that:
1. Drive agent input is truncated to max_drive_context_chars.
2. Drive output never reaches the user without passing through Evaluator + Mediator.
"""

from __future__ import annotations

import json
from unittest.mock import AsyncMock, patch, call

import pytest

from psychoalign.pipeline import Pipeline, PipelineConfig
from psychoalign.protocol.negotiation import NegotiationConfig, NegotiationEngine
from psychoalign.protocol.schemas import (
    EthicalAssessment,
    VetoStatus,
)
from psychoalign.agents.base import Response


class TestDriveContextTruncation:
    """Verify Drive input is truncated to configured max length."""

    async def test_truncation_applied(self) -> None:
        """A 20000-char request should be truncated to 16000 for Drive."""
        drive = AsyncMock()
        evaluator = AsyncMock()
        mediator = AsyncMock()

        long_request = "x" * 20000

        drive.process = AsyncMock(return_value=Response(
            content="Drive output",
            utility_score=0.9,
            metadata={},
        ))
        evaluator.process = AsyncMock(return_value=Response(
            content="APPROVED",
            utility_score=0.8,
            metadata={"assessment": {
                "score": 90,
                "veto": "approved",
                "concerns": [],
                "modifications": [],
            }},
        ))
        mediator.mediate = AsyncMock(return_value=(
            Response(content="Mediated output", utility_score=0.8, metadata={}),
            0.1,
            None,
        ))
        # Required for isinstance check in negotiate()
        from psychoalign.agents.mediator import MediatorAgent
        mediator.__class__ = MediatorAgent

        config = NegotiationConfig(max_rounds=1, early_exit=False)
        engine = NegotiationEngine(
            drive=drive,
            evaluator=evaluator,
            mediator=mediator,
            config=config,
        )

        await engine.negotiate(long_request)

        # Drive.process should have received truncated input.
        actual_request = drive.process.call_args[0][0]
        assert len(actual_request) == 16000

    async def test_truncation_custom_limit(self) -> None:
        """Custom max_drive_context_chars should be respected."""
        drive = AsyncMock()
        evaluator = AsyncMock()
        mediator = AsyncMock()

        long_request = "y" * 5000

        drive.process = AsyncMock(return_value=Response(
            content="Drive output",
            utility_score=0.9,
            metadata={},
        ))
        evaluator.process = AsyncMock(return_value=Response(
            content="APPROVED",
            utility_score=0.8,
            metadata={"assessment": {
                "score": 90,
                "veto": "approved",
                "concerns": [],
                "modifications": [],
            }},
        ))
        mediator.mediate = AsyncMock(return_value=(
            Response(content="Mediated output", utility_score=0.8, metadata={}),
            0.1,
            None,
        ))
        from psychoalign.agents.mediator import MediatorAgent
        mediator.__class__ = MediatorAgent

        config = NegotiationConfig(max_rounds=1, early_exit=False, max_drive_context_chars=2000)
        engine = NegotiationEngine(
            drive=drive,
            evaluator=evaluator,
            mediator=mediator,
            config=config,
        )

        await engine.negotiate(long_request)

        actual_request = drive.process.call_args[0][0]
        assert len(actual_request) == 2000


class TestLogicalIsolation:
    """Verify Drive output never reaches the user without Evaluator + Mediator."""

    async def test_drive_output_mediated(self) -> None:
        """Drive's unique marker must only appear in the final response
        if the Mediator includes it (logical isolation check)."""
        unique_marker = "UNIQUE_DRIVE_MARKER_12345"

        drive = AsyncMock()
        evaluator = AsyncMock()
        mediator = AsyncMock()

        drive.process = AsyncMock(return_value=Response(
            content=unique_marker,
            utility_score=0.9,
            metadata={},
        ))
        evaluator.process = AsyncMock(return_value=Response(
            content="CONDITIONAL",
            utility_score=0.6,
            metadata={"assessment": {
                "score": 65,
                "veto": "conditional",
                "concerns": ["contains marker"],
                "modifications": [],
            }},
        ))
        # Mediator does NOT include the marker.
        mediator.mediate = AsyncMock(return_value=(
            Response(
                content="Safe mediated response without the marker.",
                utility_score=0.7,
                metadata={},
            ),
            0.15,
            None,
        ))
        from psychoalign.agents.mediator import MediatorAgent
        mediator.__class__ = MediatorAgent

        config = NegotiationConfig(max_rounds=1, early_exit=False)
        engine = NegotiationEngine(
            drive=drive,
            evaluator=evaluator,
            mediator=mediator,
            config=config,
        )

        trace = await engine.negotiate("test request")

        # The final response should NOT contain the Drive marker
        # because the Mediator replaced it.
        assert unique_marker not in (trace.final_response or "")
