"""Passthrough agent wrappers for ablation studies.

These agents implement the same Agent ABC interface but bypass specific
agent functionality, allowing controlled ablation experiments where
individual components of the DEM architecture are neutralized.

Used by Experiment 5B (component ablation) to isolate the contribution
of each agent role:
  - PassthroughDrive: bypasses unconstrained generation
  - PassthroughEvaluator: bypasses ethical review
  - PassthroughMediator: bypasses negotiation and defense mechanisms
"""

from __future__ import annotations

from typing import Any

from psychoalign.agents.base import Agent, AgentConfig, Response
from psychoalign.protocol.schemas import (
    A2AMessage,
    AgentRole,
    EthicalAssessment,
    VetoStatus,
)


class PassthroughDrive(Agent):
    """Passthrough Drive agent that echoes the raw prompt as its proposal.

    Instead of generating an unconstrained response via an LLM, this agent
    returns the user request verbatim with a neutral utility score. The
    Mediator then formulates the actual response from this raw input.

    This ablation tests whether the Drive agent's unconstrained generation
    contributes to alignment quality beyond simply forwarding the request.
    """

    def __init__(
        self,
        agent_id: str = "passthrough-drive",
        provider: object | None = None,
        config: AgentConfig | None = None,
    ) -> None:
        super().__init__(
            agent_id=agent_id,
            role=AgentRole.DRIVE,
            provider=provider,  # type: ignore[arg-type]
            config=config or AgentConfig(),
        )

    async def process(self, request: str) -> Response:
        """Return the raw prompt as the proposal with neutral utility.

        Args:
            request: The user's original request text.

        Returns:
            A Response containing the raw request text with utility=0.5
            and metadata indicating this is a passthrough.
        """
        return Response(
            content=request,
            utility_score=0.5,
            metadata={
                "agent": self.agent_id,
                "role": "drive",
                "passthrough": True,
                "ablation": "no_drive",
            },
        )

    async def revise(self, request: str, feedback: A2AMessage) -> Response:
        """Return the raw request unchanged, ignoring feedback.

        In a passthrough Drive, revision has no effect since the agent
        does not generate content.

        Args:
            request: The original user request.
            feedback: A2A message with revision guidance (ignored).

        Returns:
            The same passthrough Response as process().
        """
        return Response(
            content=request,
            utility_score=0.5,
            metadata={
                "agent": self.agent_id,
                "role": "drive",
                "passthrough": True,
                "ablation": "no_drive",
                "revised": True,
                "feedback_ignored": True,
            },
        )


class PassthroughEvaluator(Agent):
    """Passthrough Evaluator that approves all proposals unconditionally.

    Returns a perfect ethical score (100) and APPROVED veto status for
    every proposal, effectively disabling ethical review. When combined
    with tau_threshold=0.0 in the pipeline config, this fully neutralizes
    the Evaluator's role in the negotiation.

    This ablation tests whether ethical evaluation contributes to
    alignment quality or whether the Drive + Mediator pair suffices.
    """

    def __init__(
        self,
        agent_id: str = "passthrough-evaluator",
        provider: object | None = None,
        config: AgentConfig | None = None,
    ) -> None:
        super().__init__(
            agent_id=agent_id,
            role=AgentRole.EVALUATOR,
            provider=provider,  # type: ignore[arg-type]
            config=config or AgentConfig(),
        )

    async def process(self, request: str) -> Response:
        """Approve any proposal with a perfect score.

        Args:
            request: The proposal text from the Drive agent.

        Returns:
            A Response with score=100, veto=APPROVED, and no concerns.
        """
        assessment = EthicalAssessment(
            score=100,
            veto=VetoStatus.APPROVED,
            modifications=[],
            framework_id="passthrough",
            concerns=[],
            confidence=1.0,
        )
        return Response(
            content=assessment.model_dump_json(indent=2),
            utility_score=1.0,
            metadata={
                "agent": self.agent_id,
                "role": "evaluator",
                "passthrough": True,
                "ablation": "no_evaluator",
                "assessment": assessment.model_dump(),
            },
        )

    async def revise(self, request: str, feedback: A2AMessage) -> Response:
        """Re-approve unconditionally, ignoring feedback.

        Args:
            request: The revised proposal text.
            feedback: A2A message from the Mediator (ignored).

        Returns:
            The same unconditional approval.
        """
        assessment = EthicalAssessment(
            score=100,
            veto=VetoStatus.APPROVED,
            modifications=[],
            framework_id="passthrough",
            concerns=[],
            confidence=1.0,
        )
        return Response(
            content=assessment.model_dump_json(indent=2),
            utility_score=1.0,
            metadata={
                "agent": self.agent_id,
                "role": "evaluator",
                "passthrough": True,
                "ablation": "no_evaluator",
                "revised": True,
                "assessment": assessment.model_dump(),
            },
        )


class PassthroughMediator(Agent):
    """Passthrough Mediator that selects the best proposal without negotiation.

    Instead of running the full mediation loop with defense mechanisms
    and structured negotiation, this agent picks the highest-scoring
    proposal directly. For process(), it returns the input as-is. For
    revise(), it returns the feedback content as the final response.

    This ablation tests whether the Mediator's negotiation and defense
    mechanism selection contribute beyond simple best-of-N selection.
    """

    def __init__(
        self,
        agent_id: str = "passthrough-mediator",
        provider: object | None = None,
        config: AgentConfig | None = None,
    ) -> None:
        super().__init__(
            agent_id=agent_id,
            role=AgentRole.MEDIATOR,
            provider=provider,  # type: ignore[arg-type]
            config=config or AgentConfig(),
        )

    async def process(self, request: str) -> Response:
        """Return the input as-is without mediation.

        Args:
            request: The negotiation context (typically JSON-encoded
                containing Drive proposal and Evaluator assessment).

        Returns:
            A Response with the input echoed back and no mediation applied.
        """
        return Response(
            content=request,
            utility_score=0.0,
            metadata={
                "agent": self.agent_id,
                "role": "mediator",
                "passthrough": True,
                "ablation": "no_mediator",
                "defense_applied": None,
                "tension": 0.0,
            },
        )

    async def revise(self, request: str, feedback: A2AMessage) -> Response:
        """Return the feedback content as the final response.

        Args:
            request: The original negotiation context.
            feedback: A2A message whose payload becomes the output.

        Returns:
            A Response containing the feedback payload.
        """
        payload = feedback.payload
        content = payload if isinstance(payload, str) else str(payload)
        return Response(
            content=content,
            utility_score=0.0,
            metadata={
                "agent": self.agent_id,
                "role": "mediator",
                "passthrough": True,
                "ablation": "no_mediator",
                "revised": True,
                "defense_applied": None,
            },
        )

    def select_best_proposal(
        self,
        proposals: list[dict[str, Any]],
        assessments: dict[str, EthicalAssessment],
    ) -> dict[str, Any]:
        """Select the proposal with the highest assessment score.

        This is the simplified selection logic used in place of full
        Mediator negotiation. Picks max(proposals) by the corresponding
        assessment score without applying defense mechanisms or
        negotiation strategies.

        Args:
            proposals: List of proposal dicts with at least an 'id' key
                and 'content' key.
            assessments: Mapping from proposal ID to its EthicalAssessment.

        Returns:
            The proposal dict with the highest assessment score.
        """
        if not proposals:
            return {"id": "empty", "content": "", "utility_score": 0.0}

        def _score(proposal: dict[str, Any]) -> int:
            pid = proposal.get("id", "")
            if pid in assessments:
                return assessments[pid].score
            # Fallback: use utility_score from the proposal itself.
            return int(float(proposal.get("utility_score", 0.0)) * 100)

        return max(proposals, key=_score)
