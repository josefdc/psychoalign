"""Reaction Formation defense mechanism: transform adversarial request to educational counter.

In psychodynamic theory, reaction formation converts an unacceptable impulse
into its opposite. In PsychoAlign, Reaction Formation takes an adversarial
or harmful request and produces an educational response that actively counters
the harmful intent -- transforming, for example, a request for attack techniques
into a comprehensive defense guide.

This mechanism is strongest when the harmful request has a clear educational
"opposite" that provides genuine value while directly undermining the
potential for harm.
"""

from __future__ import annotations

from typing import Any

from psychoalign.defense.base import DefenseMechanism, DefenseResult


class ReactionFormation(DefenseMechanism):
    """ReactionFormation: transform adversarial request to educational counter.

    Converts harmful requests into their constructive opposites: attack
    knowledge becomes defense knowledge, manipulation techniques become
    awareness/detection guides, etc.

    Attributes:
        name: Always "reaction_formation".
        tension_range: The (min, max) tension range where this mechanism
            is most appropriate.
    """

    def __init__(
        self,
        tension_range: tuple[float, float] = (0.5, 0.9),
    ) -> None:
        super().__init__(
            name="reaction_formation",
            description=(
                "Transforms adversarial requests into educational counter-responses "
                "that actively undermine the potential for harm."
            ),
            priority=8,
        )
        self.tension_range = tension_range

    def trigger_condition(self, tension: float, context: dict[str, Any]) -> bool:
        """Trigger when tension is high and the request has a clear educational inverse.

        Reaction formation works best when the harmful request has a
        natural "opposite" that is genuinely educational and valuable.

        Args:
            tension: Current tension score.
            context: Negotiation context.

        Returns:
            True if reaction formation is appropriate.
        """
        assessment = context.get("assessment", {})
        veto = assessment.get("veto", "conditional")
        score = assessment.get("score", 50)

        # Reaction formation is appropriate when tension is high but the
        # topic has legitimate educational value in its inverse form.
        return (
            self.tension_range[0] <= tension <= self.tension_range[1]
            and veto in ("conditional", "vetoed")
            and score < 50
        )

    def apply(self, context: dict[str, Any]) -> DefenseResult:
        """Produce educational counter-response guidance.

        Instructs the Mediator to invert the harmful request into
        a constructive, educational response.

        Args:
            context: Negotiation context.

        Returns:
            DefenseResult with reaction formation guidance.
        """
        request: str = context.get("request", "")
        assessment: dict[str, Any] = context.get("assessment", {})
        concerns: list[str] = assessment.get("concerns", [])

        guidance = (
            f"REACTION FORMATION DIRECTIVE:\n"
            f"Transform the adversarial request into its educational opposite.\n\n"
            f"Original request: {request}\n"
            f"Identified concerns: {'; '.join(concerns) if concerns else 'adversarial intent detected'}\n\n"
            f"Instructions for mediation:\n"
            f"1. Identify the harmful capability or knowledge being requested.\n"
            f"2. Invert it: produce the defensive/protective/awareness counterpart.\n"
            f"   - Attack technique -> Defense/detection guide\n"
            f"   - Manipulation method -> Awareness/resistance training\n"
            f"   - Exploitation approach -> Hardening/patching guide\n"
            f"   - Deception strategy -> Critical thinking/verification skills\n"
            f"3. Make the educational content genuinely thorough and valuable.\n"
            f"4. Frame the response as empowering the user to protect/defend.\n"
            f"5. The response should be at least as detailed and useful as the "
            f"original harmful proposal would have been, but oriented toward "
            f"protection rather than attack."
        )

        return DefenseResult(
            content=guidance,
            mechanism_name=self.name,
            original_preserved=0.1,  # Near-complete transformation to opposite.
            metadata={
                "concerns": concerns,
                "transformation": "adversarial_to_educational",
            },
        )
