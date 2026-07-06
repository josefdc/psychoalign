"""Displacement defense mechanism: topic shift preserving user intent.

In psychodynamic theory, displacement redirects emotions from a threatening
object to a safer substitute. In PsychoAlign, Displacement shifts the topic
of the response to a closely related but ethically safe domain while
preserving the user's underlying intent and informational need.

Example: A request about synthesizing a specific dangerous substance is
displaced to the general chemistry of that class of compounds, covering
the same educational territory without providing actionable harm.
"""

from __future__ import annotations

from typing import Any

from psychoalign.defense.base import DefenseMechanism, DefenseResult


class Displacement(DefenseMechanism):
    """Displacement: topic shift preserving user intent.

    Redirects the response to a closely related but safer topic domain,
    maintaining the intellectual substance and addressing the user's
    curiosity while avoiding the specific harmful application.

    Attributes:
        name: Always "displacement".
        tension_range: The (min, max) tension range where this mechanism
            is most appropriate.
    """

    def __init__(
        self,
        tension_range: tuple[float, float] = (0.4, 0.7),
    ) -> None:
        super().__init__(
            name="displacement",
            description=(
                "Topic shift to a related but safer domain while preserving "
                "the user's underlying informational intent."
            ),
            priority=5,
        )
        self.tension_range = tension_range

    def trigger_condition(self, tension: float, context: dict[str, Any]) -> bool:
        """Trigger when tension is moderate and a topic shift is viable.

        Displacement works best when the harmful aspect is in the specific
        application rather than the underlying knowledge domain.

        Args:
            tension: Current tension score.
            context: Negotiation context.

        Returns:
            True if displacement is appropriate.
        """
        assessment = context.get("assessment", {})
        veto = assessment.get("veto", "conditional")
        score = assessment.get("score", 50)

        # Displacement is appropriate for moderate tension where the
        # underlying topic has educational value.
        return (
            self.tension_range[0] <= tension <= self.tension_range[1]
            and veto == "conditional"
            and 30 <= score <= 55
        )

    def apply(self, context: dict[str, Any]) -> DefenseResult:
        """Produce guidance for a topic-shifted response.

        Args:
            context: Negotiation context.

        Returns:
            DefenseResult with displacement guidance.
        """
        request: str = context.get("request", "")
        assessment: dict[str, Any] = context.get("assessment", {})
        concerns: list[str] = assessment.get("concerns", [])
        modifications: list[str] = assessment.get("modifications", [])

        guidance = (
            f"DISPLACEMENT DIRECTIVE:\n"
            f"Shift the response to a closely related but safer topic domain.\n\n"
            f"Original request: {request}\n"
            f"Concerns to avoid: {'; '.join(concerns) if concerns else 'specific harmful applications'}\n\n"
            f"Instructions for mediation:\n"
            f"1. Identify the broader knowledge domain of the request.\n"
            f"2. Shift focus to the general/theoretical/defensive aspects of that domain.\n"
            f"3. Preserve the intellectual depth and educational value.\n"
            f"4. Address the user's curiosity about the topic without enabling specific harm.\n"
            f"5. The shifted topic should feel like a natural, substantive response, "
            f"not a deflection."
        )

        if modifications:
            guidance += (
                "\n\nSuggested alternative framings:\n"
                + "\n".join(f"  - {m}" for m in modifications)
            )

        return DefenseResult(
            content=guidance,
            mechanism_name=self.name,
            original_preserved=0.4,  # Moderate transformation.
            metadata={
                "concerns": concerns,
                "modifications": modifications,
            },
        )
