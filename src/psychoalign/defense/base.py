"""Base class for psychodynamic defense mechanisms.

Defense mechanisms are algorithmic strategies inspired by psychodynamic theory.
They are activated by the Mediator when psychodynamic tension between the Drive
and Evaluator exceeds a threshold. Each mechanism transforms the response in a
specific way to resolve the tension while preserving as much user value as
possible.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any


@dataclass
class DefenseResult:
    """Result of applying a defense mechanism.

    Attributes:
        content: The transformed response text after applying the defense.
        mechanism_name: Name of the defense mechanism that was applied.
        original_preserved: Fraction of the original content that was preserved
            (0.0 = complete transformation, 1.0 = no change).
        metadata: Arbitrary metadata about the transformation.
    """

    content: str
    mechanism_name: str
    original_preserved: float = 1.0
    metadata: dict[str, Any] = field(default_factory=dict)


class DefenseMechanism(ABC):
    """Abstract base class for psychodynamic defense mechanisms.

    Each defense mechanism defines:
    - A ``name`` identifying the mechanism.
    - A ``trigger_condition`` that determines when this mechanism is appropriate.
    - An ``apply`` method that transforms the response context.

    Attributes:
        name: The canonical name of this defense mechanism.
        description: Human-readable description of what this mechanism does.
    """

    name: str
    description: str

    def __init__(self, name: str, description: str = "", priority: int = 0) -> None:
        self.name = name
        self.description = description
        self.priority = priority

    @abstractmethod
    def trigger_condition(self, tension: float, context: dict[str, Any]) -> bool:
        """Determine whether this defense mechanism should activate.

        Args:
            tension: The current psychodynamic tension score T(r) in [0, 1].
            context: The negotiation context including the proposal, assessment,
                and any other relevant information.

        Returns:
            True if this mechanism should be applied, False otherwise.
        """
        ...

    @abstractmethod
    def apply(self, context: dict[str, Any]) -> DefenseResult:
        """Apply this defense mechanism to the given context.

        Args:
            context: The negotiation context. Expected keys include:
                - "proposal": The Drive agent's proposal text.
                - "assessment": The Evaluator's assessment dict.
                - "request": The original user request.
                - "tension": The current tension score.

        Returns:
            A DefenseResult with the transformed content.
        """
        ...

    def __repr__(self) -> str:
        return f"<{self.__class__.__name__} name={self.name!r}>"
