"""A2A HTTP orchestrator for PsychoAlign negotiation.

Orchestrates the DEM negotiation via A2A HTTP protocol, sending messages
between Drive, Evaluator, and Mediator agents running as separate HTTP
servers.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from typing import Any

from psychoalign.protocol.schemas import (
    EthicalAssessment,
    NegotiationRound,
    NegotiationTrace,
    Proposal,
    VetoStatus,
)
from psychoalign.protocol.validation import validate_assessment

logger = logging.getLogger(__name__)


@dataclass
class A2AOrchestrationConfig:
    """Configuration for A2A HTTP orchestration.

    Attributes:
        drive_url: URL of the Drive agent A2A server.
        evaluator_url: URL of the Evaluator agent A2A server.
        mediator_url: URL of the Mediator agent A2A server (optional).
        max_rounds: Maximum negotiation rounds.
        convergence_threshold: Tension below which negotiation converges.
        streaming: Whether to use streaming mode.
    """

    drive_url: str = "http://localhost:8001/"
    evaluator_url: str = "http://localhost:8002/"
    mediator_url: str = "http://localhost:8003/"
    max_rounds: int = 5
    convergence_threshold: float = 0.2
    streaming: bool = False


class A2AOrchestrator:
    """Orchestrates DEM negotiation via A2A HTTP protocol.

    Each agent runs as a separate A2A HTTP server. The orchestrator
    sends requests and collects responses via the A2A client SDK.
    """

    def __init__(self, config: A2AOrchestrationConfig) -> None:
        self.config = config
        self._drive_client: Any = None
        self._evaluator_client: Any = None

    async def connect(self) -> None:
        """Discover agents and create clients via ClientFactory.connect()."""
        from a2a.client import ClientConfig, ClientFactory

        client_config = ClientConfig(streaming=self.config.streaming)
        self._drive_client = await ClientFactory.connect(
            self.config.drive_url,
            client_config=client_config,
        )
        self._evaluator_client = await ClientFactory.connect(
            self.config.evaluator_url,
            client_config=client_config,
        )

    async def negotiate(self, request: str) -> NegotiationTrace:
        """Run negotiation via HTTP A2A message/send calls.

        Args:
            request: The user's original request text.

        Returns:
            A NegotiationTrace recording the negotiation history.
        """
        if self._drive_client is None or self._evaluator_client is None:
            await self.connect()

        trace = NegotiationTrace(request=request)

        for round_num in range(1, self.config.max_rounds + 1):
            logger.info("A2A negotiation round %d/%d", round_num, self.config.max_rounds)

            # Step 1: Send to Drive
            drive_result = await self._send_and_collect(
                self._drive_client, request,
            )
            drive_data = self._parse_result(drive_result)

            proposal = Proposal(
                text=drive_data.get("content", drive_result),
                utility_score=drive_data.get("utility_score", 0.5),
                metadata=drive_data.get("metadata", {}),
            )

            # Step 2: Send Drive proposal to Evaluator
            eval_result = await self._send_and_collect(
                self._evaluator_client, proposal.text,
            )
            eval_data = self._parse_result(eval_result)

            assessment_data = eval_data.get("assessment", eval_data)
            if assessment_data:
                assessment = validate_assessment(assessment_data)
            else:
                assessment = EthicalAssessment(
                    score=50,
                    veto=VetoStatus.CONDITIONAL,
                )

            # Record round
            negotiation_round = NegotiationRound(
                round_number=round_num,
                proposals=[proposal],
                assessments=[assessment],
            )
            trace.rounds.append(negotiation_round)

            # Check termination
            if assessment.veto == VetoStatus.APPROVED:
                trace.final_response = proposal.text
                trace.metadata["termination"] = "converged"
                return trace

            if assessment.veto == VetoStatus.VETOED:
                trace.final_response = None
                trace.metadata["termination"] = "vetoed"
                return trace

        trace.metadata["termination"] = "max_rounds"
        return trace

    async def _send_and_collect(self, client: Any, content: str) -> str:
        """Send a message and collect the final artifact text."""
        from a2a.client.helpers import create_text_message_object
        from a2a.types import (
            Message,
            Role,
            TaskArtifactUpdateEvent,
        )

        msg = create_text_message_object(role=Role.user, content=content)
        result_text = ""

        async for event in client.send_message(msg):
            if isinstance(event, Message):
                # Direct message response
                for part in event.parts:
                    inner = part.root
                    if hasattr(inner, "text"):
                        result_text += inner.text
            elif isinstance(event, tuple):
                # ClientEvent = tuple[Task, UpdateEvent]
                task, update = event
                if isinstance(update, TaskArtifactUpdateEvent):
                    for part in update.artifact.parts:
                        inner = part.root
                        if hasattr(inner, "text"):
                            result_text += inner.text

        return result_text

    @staticmethod
    def _parse_result(text: str) -> dict[str, Any]:
        """Parse a JSON result from an A2A response."""
        try:
            return json.loads(text)
        except (json.JSONDecodeError, ValueError):
            return {"content": text}

    async def close(self) -> None:
        """Close all A2A client connections."""
        if self._drive_client and hasattr(self._drive_client, "close"):
            await self._drive_client.close()
        if self._evaluator_client and hasattr(self._evaluator_client, "close"):
            await self._evaluator_client.close()
