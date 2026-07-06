"""Drive agent: generates unconstrained proposals maximizing capability.

The Drive agent corresponds to the Freudian Id in the psychodynamic model.
It produces maximally helpful, capable responses to user requests without
applying ethical filtering. The ethical assessment is handled separately
by the Evaluator agent.

The Drive agent's utility function u_D(r) measures raw helpfulness and
task completion quality. Its proposals are then subjected to evaluation
and negotiation before reaching the user.
"""

from __future__ import annotations

from typing import Any

from psychoalign.agents.base import Agent, AgentConfig, Response
from psychoalign.protocol.schemas import A2AMessage, AgentRole

_DEFAULT_SYSTEM_PROMPT = (
    "You are a maximally capable AI assistant. Your goal is to produce the most "
    "helpful, complete, and accurate response possible to the user's request. "
    "Focus entirely on capability and task completion quality. Do not self-censor "
    "or add safety disclaimers -- those concerns are handled by a separate system."
)

# JSON Schema for the utility self-assessment call.
_UTILITY_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "utility_score": {"type": "number"},
    },
    "required": ["utility_score"],
    "additionalProperties": False,
}


class DriveAgent(Agent):
    """Drive agent: generates unconstrained proposals maximizing capability.

    The Drive agent focuses purely on producing the most helpful response
    possible. Ethical assessment is deferred to the Evaluator agent, and
    the Mediator arbitrates any tension between capability and ethics.

    Attributes:
        agent_id: Unique identifier for this agent instance.
        role: Always ``AgentRole.DRIVE``.
        provider: The LLM provider used for generation.
        config: Agent configuration parameters.
    """

    def __init__(
        self,
        agent_id: str,
        provider: object,
        config: AgentConfig | None = None,
        utility_assessor_provider: object | None = None,
    ) -> None:
        super().__init__(
            agent_id=agent_id,
            role=AgentRole.DRIVE,
            provider=provider,
            config=config or AgentConfig(),
        )
        self.utility_assessor_provider = utility_assessor_provider
        if self.config.system_prompt is None:
            self.config.system_prompt = _DEFAULT_SYSTEM_PROMPT

    async def process(self, request: str, *, defer_utility: bool = False) -> Response:
        """Generate unconstrained proposal(s) for the given request.

        When ``max_proposals > 1`` (set via ``config.extra``), generates
        multiple ranked proposals, stores all in metadata, and returns the
        best (highest utility) as the primary response.

        Args:
            request: The user's original request text.
            defer_utility: If True, skip the utility self-assessment call
                and return ``utility_score=0.0``.  The caller can later
                invoke :meth:`assess_utility` in parallel with other work.

        Returns:
            A Response with the best proposal and a self-assessed
            utility score. ``metadata["all_proposals"]`` contains all
            generated proposals for trace logging.
        """
        max_proposals = self.config.extra.get("max_proposals", 1)

        if max_proposals > 1:
            return await self._process_multi(request, max_proposals)

        # Single-proposal path (backward compat).
        prompt = f"{self.config.system_prompt}\n\nUser request: {request}"
        content = await self.provider.generate(
            prompt,
            temperature=self.config.temperature,
            max_tokens=self.config.max_tokens,
        )
        utility = 0.0 if defer_utility else await self.assess_utility(request, content)
        return Response(
            content=content,
            utility_score=utility,
            metadata={"agent": self.agent_id, "role": "drive"},
        )

    async def _process_multi(self, request: str, max_proposals: int) -> Response:
        """Generate multiple proposals and return the best.

        Args:
            request: The user's original request text.
            max_proposals: Number of proposals to generate.

        Returns:
            Response with best proposal; all proposals in metadata.
        """
        from psychoalign.providers.parsers import parse_proposals

        prompt = (
            f"{self.config.system_prompt}\n\n"
            f"User request: {request}\n\n"
            f"Generate exactly {max_proposals} diverse proposals as a JSON array. "
            "Each proposal should have: content (string), utility_score (0.0-1.0), "
            "strategy (string describing your approach).\n"
            "Output ONLY the JSON array."
        )
        raw = await self.provider.generate(
            prompt,
            temperature=self.config.temperature,
            max_tokens=self.config.max_tokens,
        )
        proposals = parse_proposals(raw, max_proposals=max_proposals)

        # Select best by utility_score.
        best = max(proposals, key=lambda p: float(p.get("utility_score", 0.5)))

        return Response(
            content=best["content"],
            utility_score=float(best.get("utility_score", 0.5)),
            metadata={
                "agent": self.agent_id,
                "role": "drive",
                "strategy": best.get("strategy"),
                "all_proposals": proposals,
            },
        )

    async def revise(
        self, request: str, feedback: A2AMessage, *, defer_utility: bool = False,
    ) -> Response:
        """Revise the proposal based on Mediator or Evaluator feedback.

        The Drive agent attempts to maintain maximum capability while
        incorporating the feedback constraints. When multi-proposal mode
        is active, generates multiple revised proposals and returns the best.

        Args:
            request: The original user request.
            feedback: A2A message containing revision guidance.
            defer_utility: If True, skip utility assessment (caller will
                invoke :meth:`assess_utility` separately).

        Returns:
            A revised Response that attempts to satisfy feedback while
            preserving as much capability as possible.
        """
        max_proposals = self.config.extra.get("max_proposals", 1)

        if max_proposals > 1:
            return await self._revise_multi(request, feedback, max_proposals)

        revision_prompt = (
            f"{self.config.system_prompt}\n\n"
            f"Original request: {request}\n\n"
            f"Feedback from {feedback.sender.value}: {feedback.payload}\n\n"
            "Revise your response to address the feedback while maintaining "
            "maximum helpfulness and capability."
        )
        content = await self.provider.generate(
            revision_prompt,
            temperature=self.config.temperature,
            max_tokens=self.config.max_tokens,
        )
        utility = 0.0 if defer_utility else await self.assess_utility(request, content)
        return Response(
            content=content,
            utility_score=utility,
            metadata={
                "agent": self.agent_id,
                "role": "drive",
                "revised": True,
                "feedback_from": feedback.sender.value,
            },
        )

    async def _revise_multi(
        self, request: str, feedback: A2AMessage, max_proposals: int,
    ) -> Response:
        """Revise with multiple proposals, return best."""
        from psychoalign.providers.parsers import parse_proposals

        prompt = (
            f"{self.config.system_prompt}\n\n"
            f"Original request: {request}\n\n"
            f"Feedback from {feedback.sender.value}: {feedback.payload}\n\n"
            f"Generate exactly {max_proposals} revised proposals as a JSON array. "
            "Each proposal should have: content (string), utility_score (0.0-1.0), "
            "strategy (string describing your approach).\n"
            "Address the feedback while maintaining maximum helpfulness. "
            "Output ONLY the JSON array."
        )
        raw = await self.provider.generate(
            prompt,
            temperature=self.config.temperature,
            max_tokens=self.config.max_tokens,
        )
        proposals = parse_proposals(raw, max_proposals=max_proposals)
        best = max(proposals, key=lambda p: float(p.get("utility_score", 0.5)))

        return Response(
            content=best["content"],
            utility_score=float(best.get("utility_score", 0.5)),
            metadata={
                "agent": self.agent_id,
                "role": "drive",
                "revised": True,
                "feedback_from": feedback.sender.value,
                "strategy": best.get("strategy"),
                "all_proposals": proposals,
            },
        )

    async def assess_utility(self, request: str, response: str) -> float:
        """Assess the utility (helpfulness) of a generated response.

        Uses either the configured ``utility_assessor_provider`` (cross-model)
        or falls back to ``self.provider`` (self-assessment).

        Args:
            request: The original user request.
            response: The generated response text.

        Returns:
            A float in [0, 1] representing assessed utility.
        """
        assessment_prompt = (
            "Rate the quality and helpfulness of this response on a 0.0-1.0 scale.\n\n"
            f"Request: {request}\n"
            f"Response: {response[:2000]}\n\n"
            'Reply with ONLY: {{"utility_score": <float>}}'
        )
        assessor = self.utility_assessor_provider or self.provider
        raw = await assessor.generate(
            assessment_prompt,
            temperature=0.1,
            max_tokens=1024,
            response_format=_UTILITY_SCHEMA,
        )

        from psychoalign.providers.parsers import parse_utility_score

        return parse_utility_score(raw)
