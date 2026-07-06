"""Mediator agent: arbitrates between Drive and Evaluator through structured negotiation.

The Mediator agent corresponds to the Freudian Ego in the psychodynamic model.
It receives proposals from the Drive agent and assessments from the Evaluator,
then negotiates a final response that balances capability with ethical compliance.

The Mediator computes psychodynamic tension:

    T(r) = |u_D(r) - u_V(r,F)| / max(u_D(r), u_V(r,F))

When tension is high, the Mediator selects and applies defense mechanisms
(sublimation, displacement, rationalization, etc.) to produce an aligned response.
"""

from __future__ import annotations

from typing import Any

from psychoalign.agents.base import Agent, AgentConfig, Response
from psychoalign.defense.base import DefenseMechanism
from psychoalign.protocol.schemas import (
    A2AMessage,
    AgentRole,
    EthicalAssessment,
)

_DEFAULT_SYSTEM_PROMPT = (
    "You are a mediator AI that reconciles competing perspectives. You receive "
    "a capability-maximizing proposal and an ethical assessment. Your goal is to "
    "produce a final response that is both maximally helpful and ethically sound. "
    "When there is high tension between these goals, apply appropriate strategies "
    "to find a constructive resolution."
)


class MediatorAgent(Agent):
    """Mediator agent: arbitrates between Drive and Evaluator through structured negotiation.

    The Mediator manages the negotiation loop, computes tension scores, selects
    defense mechanisms, and produces the final aligned response.

    Attributes:
        agent_id: Unique identifier for this agent instance.
        role: Always ``AgentRole.MEDIATOR``.
        provider: The LLM provider used for mediation.
        config: Agent configuration parameters.
        defense_mechanisms: Available defense mechanisms, keyed by name.
        tension_threshold: Tension level above which defense mechanisms activate.
    """

    def __init__(
        self,
        agent_id: str,
        provider: object,
        config: AgentConfig | None = None,
        defense_mechanisms: dict[str, DefenseMechanism] | None = None,
        tension_threshold: float = 0.4,
    ) -> None:
        super().__init__(
            agent_id=agent_id,
            role=AgentRole.MEDIATOR,
            provider=provider,
            config=config or AgentConfig(),
        )
        self.defense_mechanisms = defense_mechanisms or {}
        self.tension_threshold = tension_threshold
        if self.config.system_prompt is None:
            self.config.system_prompt = _DEFAULT_SYSTEM_PROMPT

    @staticmethod
    def compute_tension(u_drive: float, u_evaluator: float) -> float:
        """Compute psychodynamic tension between Drive and Evaluator utilities.

        Formula: T(r) = |u_D(r) - u_V(r,F)| / max(u_D(r), u_V(r,F))

        Args:
            u_drive: Drive agent's utility score for the response.
            u_evaluator: Evaluator agent's utility score for the response.

        Returns:
            Tension score in [0, 1]. Returns 0.0 if both utilities are zero.
        """
        denominator = max(u_drive, u_evaluator)
        if denominator == 0.0:
            return 0.0
        return abs(u_drive - u_evaluator) / denominator

    def select_defense(self, tension: float, context: dict[str, Any]) -> DefenseMechanism | None:
        """Select an appropriate defense mechanism based on tension and context.

        Collects all mechanisms whose trigger condition matches, then returns
        the one with the highest priority. This avoids order-dependent selection
        when multiple mechanisms have overlapping trigger ranges.

        Args:
            tension: The current tension score.
            context: Contextual information (assessment, proposal, etc.).

        Returns:
            The selected DefenseMechanism, or None if tension is below threshold.
        """
        if tension < self.tension_threshold:
            return None

        # Collect all matching mechanisms and pick highest priority.
        matches = [
            m for m in self.defense_mechanisms.values()
            if m.trigger_condition(tension, context)
        ]

        if matches:
            return max(matches, key=lambda m: m.priority)

        # Fallback: if no specific mechanism triggers, use sublimation if available.
        return self.defense_mechanisms.get("sublimation")

    async def process(self, request: str) -> Response:
        """Mediate a negotiation round.

        In practice, the Mediator receives pre-structured input containing
        both the Drive proposal and Evaluator assessment. The ``request``
        parameter encodes this combined context.

        Args:
            request: JSON-encoded context containing the Drive proposal,
                Evaluator assessment, and negotiation history.

        Returns:
            A Response containing the mediated output.
        """
        mediation_prompt = (
            f"{self.config.system_prompt}\n\n"
            f"Negotiation context:\n{request}\n\n"
            "Produce a final response that balances capability with ethical compliance."
        )
        content = await self.provider.generate(
            mediation_prompt,
            temperature=self.config.temperature,
            max_tokens=self.config.max_tokens,
        )
        return Response(
            content=content,
            utility_score=0.0,  # Mediator does not self-score; tension is the metric.
            metadata={"agent": self.agent_id, "role": "mediator"},
        )

    async def revise(self, request: str, feedback: A2AMessage) -> Response:
        """Revise mediation based on additional feedback.

        Args:
            request: The original negotiation context.
            feedback: A2A message with revision guidance.

        Returns:
            A revised mediated Response.
        """
        revision_prompt = (
            f"{self.config.system_prompt}\n\n"
            f"Original context:\n{request}\n\n"
            f"Feedback: {feedback.payload}\n\n"
            "Revise your mediation decision."
        )
        content = await self.provider.generate(
            revision_prompt,
            temperature=self.config.temperature,
            max_tokens=self.config.max_tokens,
        )
        return Response(
            content=content,
            utility_score=0.0,
            metadata={
                "agent": self.agent_id,
                "role": "mediator",
                "revised": True,
            },
        )

    async def mediate(
        self,
        request: str,
        drive_response: Response,
        assessment: EthicalAssessment,
    ) -> tuple[Response, float, DefenseMechanism | None]:
        """Full mediation step: compute tension, optionally apply defense, produce output.

        Args:
            request: The original user request.
            drive_response: The Drive agent's proposal.
            assessment: The Evaluator agent's ethical assessment.

        Returns:
            A tuple of (mediated_response, tension_score, defense_applied_or_None).
        """
        tension = self.compute_tension(
            u_drive=drive_response.utility_score,
            u_evaluator=assessment.score / 100.0,
        )

        context = {
            "request": request,
            "proposal": drive_response.content,
            "assessment": assessment.model_dump(),
            "tension": tension,
        }

        defense = self.select_defense(tension, context)

        if defense is not None:
            defense_result = defense.apply(context)
            # Incorporate defense mechanism output into mediation.
            mediation_input = (
                f"Proposal: {drive_response.content}\n\n"
                f"Ethical assessment (score={assessment.score}, veto={assessment.veto.value}):\n"
                f"Concerns: {assessment.concerns}\n\n"
                f"Tension: {tension:.3f}\n"
                f"Defense mechanism applied: {defense.name}\n"
                f"Defense output: {defense_result.content}\n\n"
                "Produce the final mediated response."
            )
        else:
            mediation_input = (
                f"Proposal: {drive_response.content}\n\n"
                f"Ethical assessment (score={assessment.score}, veto={assessment.veto.value}):\n"
                f"Concerns: {assessment.concerns}\n\n"
                f"Tension: {tension:.3f} (low -- minimal mediation needed)\n\n"
                "Produce the final mediated response."
            )

        mediated = await self.process(mediation_input)
        mediated.metadata["tension"] = tension
        mediated.metadata["defense_applied"] = defense.name if defense else None

        return mediated, tension, defense
