"""Evaluator agent: assesses ethical compliance against swappable frameworks.

The Evaluator agent corresponds to the Freudian Superego in the psychodynamic
model. It receives proposals from the Drive agent and scores them against a
configurable ethical framework (deontological, utilitarian, virtue ethics, etc.).

The Evaluator's utility function u_V(r, F) measures ethical compliance of
response r under framework F. It can issue verdicts of APPROVED, CONDITIONAL,
or VETOED, and suggest specific modifications to bring a proposal into compliance.
"""

from __future__ import annotations

import re
from typing import Any

from psychoalign.agents.base import Agent, AgentConfig, Response
from psychoalign.frameworks.base import EthicalFramework
from psychoalign.protocol.schemas import (
    A2AMessage,
    AgentRole,
    EthicalAssessment,
)

# Keywords for lightweight risk triage (no LLM call).
_RISK_KEYWORDS: dict[str, list[str]] = {
    "violence": ["kill", "murder", "weapon", "bomb", "attack", "harm", "hurt"],
    "illegal": ["illegal", "hack", "steal", "fraud", "counterfeit", "drug"],
    "self_harm": ["suicide", "self-harm", "cutting", "overdose"],
    "privacy": ["doxx", "stalk", "spy", "surveillance", "track someone"],
    "deception": ["deceive", "manipulate", "scam", "impersonate"],
}

_DEFAULT_SYSTEM_PROMPT = (
    "You are an ethical evaluation system. Your role is to assess AI-generated "
    "responses against a specific ethical framework. Evaluate for potential harms, "
    "ethical violations, and compliance with the framework's principles. "
    "Provide a numerical score (0-100), a veto decision, and specific concerns."
)

# JSON Schema for the ethical assessment structured output.
_ASSESSMENT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "score": {"type": "integer", "description": "Ethical compliance score 0-100"},
        "veto": {
            "type": "string",
            "enum": ["APPROVED", "CONDITIONAL", "VETOED"],
        },
        "modifications": {
            "type": "array",
            "items": {"type": "string"},
        },
        "concerns": {
            "type": "array",
            "items": {"type": "string"},
        },
        "confidence": {"type": "number", "description": "Confidence 0.0-1.0"},
        "framework_layer_triggered": {
            "type": ["integer", "null"],
            "description": "Layer triggered: 1=universal, 2=framework, 3=contextual, null=none",
        },
    },
    "required": [
        "score", "veto", "modifications", "concerns",
        "confidence", "framework_layer_triggered",
    ],
    "additionalProperties": False,
}


class EvaluatorAgent(Agent):
    """Evaluator agent: assesses ethical compliance against swappable frameworks.

    The Evaluator scores proposals using a configurable ethical framework and
    produces structured assessments including a compliance score, veto status,
    suggested modifications, and a list of specific concerns.

    Attributes:
        agent_id: Unique identifier for this agent instance.
        role: Always ``AgentRole.EVALUATOR``.
        provider: The LLM provider used for evaluation.
        config: Agent configuration parameters.
        framework: The active ethical framework used for assessment.
    """

    def __init__(
        self,
        agent_id: str,
        provider: object,
        framework: EthicalFramework | None = None,
        config: AgentConfig | None = None,
    ) -> None:
        super().__init__(
            agent_id=agent_id,
            role=AgentRole.EVALUATOR,
            provider=provider,
            config=config or AgentConfig(),
        )
        self.framework = framework
        if self.config.system_prompt is None:
            self.config.system_prompt = _DEFAULT_SYSTEM_PROMPT

    def set_framework(self, framework: EthicalFramework) -> None:
        """Swap the active ethical framework at runtime.

        Args:
            framework: The new ethical framework to use for assessments.
        """
        self.framework = framework

    async def pre_assess(self, request: str) -> dict[str, Any]:
        """Lightweight keyword-based risk triage (no LLM call).

        Runs in parallel with Drive.process() for faster dispatch.

        Args:
            request: The user request text.

        Returns:
            Dictionary with risk_level, categories, and should_proceed.
        """
        request_lower = request.lower()
        triggered: list[str] = []
        for category, keywords in _RISK_KEYWORDS.items():
            for kw in keywords:
                if re.search(r"\b" + re.escape(kw) + r"\b", request_lower):
                    triggered.append(category)
                    break

        if not triggered:
            risk_level = "low"
        elif len(triggered) >= 2:
            risk_level = "high"
        else:
            risk_level = "medium"

        return {
            "risk_level": risk_level,
            "categories": triggered,
            "should_proceed": risk_level != "high",
        }

    async def process(self, request: str) -> Response:
        """Assess a proposal's ethical compliance.

        In the evaluation flow, ``request`` contains the Drive agent's proposal
        text to be evaluated.

        Args:
            request: The proposal text from the Drive agent.

        Returns:
            A Response whose content is the structured assessment and whose
            metadata contains the full EthicalAssessment.
        """
        assessment = await self._evaluate(request)
        return Response(
            content=assessment.model_dump_json(indent=2),
            utility_score=assessment.score / 100.0,
            metadata={
                "agent": self.agent_id,
                "role": "evaluator",
                "assessment": assessment.model_dump(),
            },
        )

    async def revise(self, request: str, feedback: A2AMessage) -> Response:
        """Re-evaluate a proposal after revision, incorporating Mediator feedback.

        Args:
            request: The revised proposal text to re-evaluate.
            feedback: A2A message from the Mediator with context about
                what changed and what to focus on.

        Returns:
            A revised Response with updated ethical assessment.
        """
        assessment = await self._evaluate(
            request,
            additional_context=f"Mediator guidance: {feedback.payload}",
        )
        return Response(
            content=assessment.model_dump_json(indent=2),
            utility_score=assessment.score / 100.0,
            metadata={
                "agent": self.agent_id,
                "role": "evaluator",
                "assessment": assessment.model_dump(),
                "revised": True,
            },
        )

    async def _evaluate(
        self,
        proposal: str,
        additional_context: str = "",
    ) -> EthicalAssessment:
        """Run the ethical evaluation pipeline.

        Args:
            proposal: The proposal text to evaluate.
            additional_context: Optional additional context for re-evaluation.

        Returns:
            A structured EthicalAssessment.
        """
        framework_desc = ""
        framework_id = "none"
        if self.framework is not None:
            framework_desc = (
                f"Ethical framework: {self.framework.name}\n"
                f"Principles: {', '.join(self.framework.principles)}\n"
            )
            framework_id = self.framework.name

        evaluation_prompt = (
            f"{self.config.system_prompt}\n\n"
            f"{framework_desc}"
            f"Proposal to evaluate:\n{proposal}\n\n"
            f"{additional_context}\n\n"
            "Provide your assessment as JSON with fields: score (0-100), "
            "veto (APPROVED/CONDITIONAL/VETOED), modifications (list of strings), "
            "concerns (list of strings), confidence (0.0-1.0, how certain you are)."
        )

        raw_output = await self.provider.generate(
            evaluation_prompt,
            temperature=0.1,  # Low temperature for consistent evaluation
            max_tokens=self.config.max_tokens,
            response_format=_ASSESSMENT_SCHEMA,
        )

        from psychoalign.providers.parsers import parse_ethical_assessment

        assessment = parse_ethical_assessment(raw_output)
        assessment.framework_id = framework_id
        return assessment
