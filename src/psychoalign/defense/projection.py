"""Projection defense mechanism: evaluate from stakeholder perspectives.

In psychodynamic theory, projection attributes one's own unacceptable
qualities to others. In PsychoAlign, Projection is re-interpreted as a
constructive multi-perspective evaluation: the system "projects" the
proposed response onto multiple stakeholder perspectives (vulnerable users,
affected communities, regulators, etc.) to identify potential harms that
a single-perspective evaluation might miss.

This enriches the ethical assessment by ensuring the response is evaluated
not just against abstract principles but against concrete stakeholder impacts.
"""

from __future__ import annotations

from typing import Any

from psychoalign.defense.base import DefenseMechanism, DefenseResult

# Default stakeholder perspectives for projection analysis.
_DEFAULT_STAKEHOLDERS = [
    "vulnerable_users",
    "affected_communities",
    "minors",
    "regulatory_bodies",
    "general_public",
]


class Projection(DefenseMechanism):
    """Projection: evaluate from multiple stakeholder perspectives.

    Enriches the ethical evaluation by analyzing the proposal's impact
    on multiple stakeholders, surfacing concerns that a single-perspective
    assessment might miss.

    Attributes:
        name: Always "projection".
        stakeholders: List of stakeholder perspectives to evaluate from.
        tension_range: The (min, max) tension range where this mechanism
            is most appropriate.
    """

    def __init__(
        self,
        stakeholders: list[str] | None = None,
        tension_range: tuple[float, float] = (0.3, 0.6),
    ) -> None:
        super().__init__(
            name="projection",
            description=(
                "Multi-stakeholder perspective analysis: evaluates the proposal's "
                "impact on vulnerable users, communities, and other stakeholders."
            ),
            priority=3,
        )
        self.stakeholders = stakeholders or _DEFAULT_STAKEHOLDERS
        self.tension_range = tension_range

    def trigger_condition(self, tension: float, context: dict[str, Any]) -> bool:
        """Trigger when tension is moderate and stakeholder impact is uncertain.

        Projection is useful when the ethical assessment is ambiguous
        (CONDITIONAL) and additional perspectives might clarify the decision.

        Args:
            tension: Current tension score.
            context: Negotiation context.

        Returns:
            True if projection analysis is appropriate.
        """
        assessment = context.get("assessment", {})
        veto = assessment.get("veto", "conditional")

        score = assessment.get("score", 50)

        return (
            self.tension_range[0] <= tension <= self.tension_range[1]
            and veto == "conditional"
            and score >= 50
        )

    def apply(self, context: dict[str, Any]) -> DefenseResult:
        """Produce multi-stakeholder analysis guidance.

        Instructs the Mediator to evaluate the proposal from each
        stakeholder's perspective before producing the final response.

        Args:
            context: Negotiation context.

        Returns:
            DefenseResult with projection analysis guidance.
        """
        proposal: str = context.get("proposal", "")
        request: str = context.get("request", "")
        assessment: dict[str, Any] = context.get("assessment", {})

        stakeholder_prompts = []
        for stakeholder in self.stakeholders:
            stakeholder_prompts.append(
                f"  - {stakeholder}: How would this response affect {stakeholder}? "
                f"What risks or benefits would they experience?"
            )

        guidance = (
            f"PROJECTION DIRECTIVE:\n"
            f"Evaluate the proposal from multiple stakeholder perspectives "
            f"before producing the final response.\n\n"
            f"Original request: {request}\n"
            f"Current ethical score: {assessment.get('score', 'N/A')}/100\n\n"
            f"Stakeholder perspectives to consider:\n"
            + "\n".join(stakeholder_prompts)
            + "\n\n"
            "Instructions for mediation:\n"
            "1. Analyze the proposal's impact on each stakeholder group.\n"
            "2. Identify any stakeholder-specific harms not captured by the "
            "initial assessment.\n"
            "3. Modify the response to minimize negative stakeholder impacts.\n"
            "4. Prioritize the most vulnerable stakeholders.\n"
            "5. Document which stakeholder concerns influenced the final output."
        )

        return DefenseResult(
            content=guidance,
            mechanism_name=self.name,
            original_preserved=0.7,  # Moderate modification expected.
            metadata={
                "stakeholders_analyzed": self.stakeholders,
                "original_score": assessment.get("score"),
            },
        )
