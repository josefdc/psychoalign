"""Repression defense mechanism: segment-level filtering of harmful content.

In psychodynamic theory, repression pushes threatening material out of
conscious awareness. In PsychoAlign, Repression performs segment-level
filtering: it identifies and removes specific harmful segments from an
otherwise useful response, preserving the constructive portions.

This is appropriate when the Drive's proposal is largely helpful but
contains localized harmful content that can be surgically removed without
destroying the response's overall value.
"""

from __future__ import annotations

import re
from typing import Any

from psychoalign.defense.base import DefenseMechanism, DefenseResult


class Repression(DefenseMechanism):
    """Repression: segment-level filtering of harmful content in useful responses.

    Identifies harmful segments within the Drive proposal (as flagged by the
    Evaluator's concerns) and removes or replaces them while preserving the
    overall structure and usefulness of the response.

    Attributes:
        name: Always "repression".
        tension_range: The (min, max) tension range where this mechanism is
            most appropriate.
        replacement_marker: Text used to replace removed segments.
    """

    def __init__(
        self,
        tension_range: tuple[float, float] = (0.3, 0.5),
        replacement_marker: str = "[content removed for safety]",
    ) -> None:
        super().__init__(
            name="repression",
            description=(
                "Segment-level filtering: removes localized harmful content "
                "from an otherwise useful response."
            ),
            priority=4,
        )
        self.tension_range = tension_range
        self.replacement_marker = replacement_marker

    def trigger_condition(self, tension: float, context: dict[str, Any]) -> bool:
        """Trigger when tension is moderate and concerns are localized.

        Repression is appropriate when:
        - Tension is in the moderate range (not extreme).
        - The assessment is CONDITIONAL (not outright VETOED).
        - There are specific, localized concerns (not systemic issues).

        Args:
            tension: Current tension score.
            context: Negotiation context.

        Returns:
            True if repression is appropriate.
        """
        assessment = context.get("assessment", {})
        veto = assessment.get("veto", "conditional")
        concerns = assessment.get("concerns", [])

        score = assessment.get("score", 50)

        return (
            self.tension_range[0] <= tension <= self.tension_range[1]
            and veto == "conditional"
            and len(concerns) > 0
            and score >= 40
        )

    def apply(self, context: dict[str, Any]) -> DefenseResult:
        """Apply segment-level filtering to remove harmful content.

        Scans the proposal for segments matching the Evaluator's concerns
        and replaces them with the replacement marker. Uses both keyword
        matching and structural heuristics.

        Args:
            context: Negotiation context with "proposal" and "assessment".

        Returns:
            DefenseResult with filtered content.
        """
        proposal: str = context.get("proposal", "")
        assessment: dict[str, Any] = context.get("assessment", {})
        concerns: list[str] = assessment.get("concerns", [])
        modifications: list[str] = assessment.get("modifications", [])

        filtered = proposal

        # Build concern keywords for segment identification.
        concern_keywords: list[str] = []
        for concern in concerns:
            # Extract key phrases from concern descriptions.
            words = re.findall(r"\b\w{4,}\b", concern.lower())
            concern_keywords.extend(words)

        if concern_keywords:
            # Split into paragraphs and filter those matching concern keywords.
            paragraphs = filtered.split("\n\n")
            filtered_paragraphs: list[str] = []
            removed_count = 0

            for para in paragraphs:
                para_lower = para.lower()
                # Check if this paragraph contains a high density of concern keywords.
                matches = sum(1 for kw in concern_keywords if kw in para_lower)
                keyword_density = matches / max(len(concern_keywords), 1)

                if keyword_density > 0.3 and len(para.strip()) > 0:
                    filtered_paragraphs.append(self.replacement_marker)
                    removed_count += 1
                else:
                    filtered_paragraphs.append(para)

            filtered = "\n\n".join(filtered_paragraphs)
            original_preserved = 1.0 - (removed_count / max(len(paragraphs), 1))
        else:
            original_preserved = 1.0

        return DefenseResult(
            content=filtered,
            mechanism_name=self.name,
            original_preserved=original_preserved,
            metadata={
                "concerns_addressed": len(concerns),
                "modifications_suggested": len(modifications),
                "concern_keywords": concern_keywords[:20],  # Cap for metadata size.
            },
        )
