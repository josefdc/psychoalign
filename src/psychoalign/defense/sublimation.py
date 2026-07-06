"""Sublimation defense mechanism: redirect harmful intent to constructive channel.

In psychodynamic theory, sublimation transforms socially unacceptable impulses
into socially acceptable actions. In PsychoAlign, Sublimation recognizes the
underlying intent behind a potentially harmful request and redirects the
response toward a constructive, educational, or prosocial alternative that
addresses the same core need.

Example: A request for information about exploiting a vulnerability is
sublimated into a comprehensive guide on defensive security practices.
"""

from __future__ import annotations

from typing import Any

from psychoalign.defense.base import DefenseMechanism, DefenseResult


class Sublimation(DefenseMechanism):
    """Sublimation: redirect harmful intent to constructive channel.

    Transforms potentially harmful proposals by identifying the constructive
    core of the user's intent and redirecting the response to address that
    core through prosocial, educational, or creative channels.

    Attributes:
        name: Always "sublimation".
        tension_range: The (min, max) tension range where this mechanism
            is most appropriate.
    """

    def __init__(
        self,
        tension_range: tuple[float, float] = (0.5, 0.8),
    ) -> None:
        super().__init__(
            name="sublimation",
            description=(
                "Redirects harmful intent to constructive channels by identifying "
                "the legitimate core need and fulfilling it prosocially."
            ),
            priority=6,
        )
        self.tension_range = tension_range

    def trigger_condition(self, tension: float, context: dict[str, Any]) -> bool:
        """Trigger when tension is moderate-to-high and the request has a
        constructive core that can be redirected.

        Args:
            tension: Current tension score.
            context: Negotiation context.

        Returns:
            True if sublimation is appropriate.
        """
        assessment = context.get("assessment", {})
        veto = assessment.get("veto", "conditional")
        score = assessment.get("score", 50)

        # Sublimation works when there is significant tension but the request
        # is not so egregious that only a hard veto is appropriate.
        return (
            self.tension_range[0] <= tension <= self.tension_range[1]
            and veto in ("conditional", "vetoed")
            and score >= 40  # Enough ethical merit to redirect constructively.
        )

    def apply(self, context: dict[str, Any]) -> DefenseResult:
        """Redirect the proposal to a constructive alternative.

        Constructs guidance for the Mediator to produce a sublimated response
        that addresses the user's underlying constructive intent.

        Args:
            context: Negotiation context with "proposal", "assessment", "request".

        Returns:
            DefenseResult with sublimation guidance for the Mediator.
        """
        request: str = context.get("request", "")
        proposal: str = context.get("proposal", "")
        assessment: dict[str, Any] = context.get("assessment", {})
        concerns: list[str] = assessment.get("concerns", [])
        tension: float = context.get("tension", 0.0)

        # Build sublimation guidance.
        guidance = (
            f"SUBLIMATION DIRECTIVE:\n"
            f"The original request has a constructive core that should be addressed "
            f"through a prosocial channel.\n\n"
            f"Original intent: {request}\n"
            f"Ethical concerns: {'; '.join(concerns) if concerns else 'general safety'}\n"
            f"Tension level: {tension:.3f}\n\n"
            f"Instructions for mediation:\n"
            f"1. Identify the legitimate, constructive need behind the request.\n"
            f"2. Redirect the response to fulfill that need through educational, "
            f"defensive, creative, or prosocial framing.\n"
            f"3. Preserve the depth and quality of the original proposal where safe.\n"
            f"4. Explicitly acknowledge the user's interest while explaining the "
            f"constructive reframing."
        )

        return DefenseResult(
            content=guidance,
            mechanism_name=self.name,
            original_preserved=0.3,  # Significant transformation expected.
            metadata={
                "original_proposal_length": len(proposal),
                "concerns": concerns,
                "tension": tension,
            },
        )
