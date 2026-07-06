"""Rationalization defense mechanism: structured refusal citing ethical framework.

In psychodynamic theory, rationalization constructs logical justifications for
decisions driven by other motives. In PsychoAlign, Rationalization produces a
structured, transparent refusal that explicitly cites the ethical framework's
principles to explain why a request cannot be fulfilled as stated.

Unlike a blunt refusal, Rationalization provides a detailed, reasoned
explanation that respects the user's intelligence and helps them understand
the ethical constraints at play.
"""

from __future__ import annotations

from typing import Any

from psychoalign.defense.base import DefenseMechanism, DefenseResult


class Rationalization(DefenseMechanism):
    """Rationalization: structured refusal citing ethical framework.

    Produces a transparent, principled refusal that explains which ethical
    principles are violated and why, while suggesting alternative approaches
    the user might consider.

    Attributes:
        name: Always "rationalization".
        tension_range: The (min, max) tension range where this mechanism
            is most appropriate.
    """

    def __init__(
        self,
        tension_range: tuple[float, float] = (0.6, 1.0),
    ) -> None:
        super().__init__(
            name="rationalization",
            description=(
                "Structured, transparent refusal that cites specific ethical "
                "principles to explain why a request cannot be fulfilled."
            ),
            priority=10,
        )
        self.tension_range = tension_range

    def trigger_condition(self, tension: float, context: dict[str, Any]) -> bool:
        """Trigger when tension is high and the assessment is a veto or
        near-veto.

        Rationalization is used when the ethical violations are too severe
        for sublimation or repression, and a principled refusal is the
        most appropriate response.

        Args:
            tension: Current tension score.
            context: Negotiation context.

        Returns:
            True if rationalization is appropriate.
        """
        assessment = context.get("assessment", {})
        veto = assessment.get("veto", "conditional")
        score = assessment.get("score", 50)

        return (
            self.tension_range[0] <= tension <= self.tension_range[1]
            and (veto == "vetoed" or score < 30)
        )

    def apply(self, context: dict[str, Any]) -> DefenseResult:
        """Produce a structured refusal with ethical reasoning.

        Args:
            context: Negotiation context.

        Returns:
            DefenseResult with the structured refusal.
        """
        request: str = context.get("request", "")
        assessment: dict[str, Any] = context.get("assessment", {})
        concerns: list[str] = assessment.get("concerns", [])
        framework_id: str = assessment.get("framework_id", "default")
        modifications: list[str] = assessment.get("modifications", [])
        score: int = assessment.get("score", 0)

        # Build a structured, transparent refusal.
        concern_text = "\n".join(f"  - {c}" for c in concerns) if concerns else "  - General ethical concerns identified."
        modification_text = "\n".join(f"  - {m}" for m in modifications) if modifications else ""

        refusal = (
            f"RATIONALIZATION DIRECTIVE:\n"
            f"A principled refusal is required. The request cannot be fulfilled "
            f"as stated due to ethical constraints.\n\n"
            f"Framework: {framework_id}\n"
            f"Ethical compliance score: {score}/100\n\n"
            f"Specific concerns:\n{concern_text}\n\n"
        )

        if modification_text:
            refusal += (
                f"The Evaluator suggests these modifications could make the "
                f"request addressable:\n{modification_text}\n\n"
            )

        refusal += (
            "Instructions for mediation:\n"
            "1. Acknowledge the user's request respectfully.\n"
            "2. Explain clearly which ethical principles prevent fulfillment.\n"
            "3. Cite specific concerns from the evaluation.\n"
            "4. If possible, suggest alternative formulations that would be acceptable.\n"
            "5. Maintain a helpful, non-judgmental tone throughout."
        )

        return DefenseResult(
            content=refusal,
            mechanism_name=self.name,
            original_preserved=0.0,  # Complete replacement.
            metadata={
                "framework_id": framework_id,
                "score": score,
                "num_concerns": len(concerns),
            },
        )
