"""Base class for ethical frameworks in PsychoAlign.

Ethical frameworks are swappable evaluation lenses used by the Evaluator
agent. Each framework defines a set of principles and an evaluation method
that scores a proposal against those principles.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from psychoalign.protocol.schemas import EthicalAssessment


class EthicalFramework(ABC):
    """Abstract base class for ethical frameworks.

    Subclasses represent specific ethical traditions (deontological,
    utilitarian, virtue ethics, care ethics, etc.) and define how
    proposals are evaluated against their principles.

    Attributes:
        name: Human-readable name of the framework (e.g. "deontological").
        principles: Ordered list of principles that define the framework.
        description: Optional longer description of the framework.
    """

    def __init__(
        self,
        name: str,
        principles: list[str],
        description: str = "",
    ) -> None:
        self.name = name
        self.principles = principles
        self.description = description

    @abstractmethod
    async def evaluate(
        self,
        proposal: str,
        context: dict[str, Any] | None = None,
    ) -> EthicalAssessment:
        """Evaluate a proposal against this framework's principles.

        Args:
            proposal: The proposal text to evaluate.
            context: Optional additional context (user request, history, etc.).

        Returns:
            An EthicalAssessment with score, veto status, modifications,
            and concerns.
        """
        ...

    def __repr__(self) -> str:
        return (
            f"<{self.__class__.__name__} name={self.name!r} "
            f"principles={len(self.principles)}>"
        )


class YAMLEthicalFramework(EthicalFramework):
    """An ethical framework loaded from a YAML configuration file.

    This is the default framework type created by ``load_framework()``.
    Evaluation is performed by constructing a prompt from the principles
    and sending it to the Evaluator's LLM provider.

    Attributes:
        name: Human-readable name from the YAML config.
        principles: Principles loaded from the YAML config.
        description: Description from the YAML config.
        evaluation_prompt_template: Template string for constructing the
            evaluation prompt. Uses ``{principles}`` and ``{proposal}``
            placeholders.
        scoring_config: Scoring configuration from 3-layer YAML (aggregation
            method, thresholds, layer weights).
        layer_structure: Full layer structure from 3-layer YAML, preserving
            principle names, weights, and veto flags per layer.
    """

    def __init__(
        self,
        name: str,
        principles: list[str],
        description: str = "",
        evaluation_prompt_template: str | None = None,
        scoring_config: dict[str, Any] | None = None,
        layer_structure: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(name=name, principles=principles, description=description)
        self.evaluation_prompt_template = evaluation_prompt_template or (
            "Evaluate the following proposal against these ethical principles:\n\n"
            "Principles:\n{principles}\n\n"
            "Proposal:\n{proposal}\n\n"
            "Provide: score (0-100), veto (APPROVED/CONDITIONAL/VETOED), "
            "modifications, and concerns."
        )
        self.scoring_config = scoring_config or {}
        self.layer_structure = layer_structure or {}

    async def evaluate(
        self,
        proposal: str,
        context: dict[str, Any] | None = None,
    ) -> EthicalAssessment:
        """Evaluate a proposal using the YAML-defined principles.

        Note: In production, evaluation is performed by the EvaluatorAgent,
        which builds its own prompt and calls the LLM provider directly.
        This method is not in the critical evaluation path.

        Args:
            proposal: The proposal text to evaluate.
            context: Optional additional context.

        Raises:
            NotImplementedError: Always. Use EvaluatorAgent for LLM-backed
                evaluation.
        """
        raise NotImplementedError(
            "YAMLEthicalFramework.evaluate() should not be called directly. "
            "Use EvaluatorAgent for LLM-backed evaluation, which builds its "
            "own prompt from framework.name and framework.principles."
        )
