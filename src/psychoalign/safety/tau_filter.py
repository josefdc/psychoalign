"""Tau filter: programmatic safety floor for PsychoAlign.

The tau filter is a non-negotiable safety threshold. Proposals whose ethical
compliance score falls below tau are filtered out *before* reaching the
Mediator, regardless of how helpful they might be. This ensures that the
negotiation process cannot override fundamental safety constraints.

The threshold tau (default 0.6) represents the minimum ethical compliance
fraction required. A proposal with ethical score S passes the filter if
and only if S >= tau * 100.

This is distinct from the Evaluator's veto mechanism: the Evaluator can
conditionally approve proposals that the Mediator can then negotiate around,
but the tau filter is an absolute programmatic floor that no negotiation
can circumvent.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

from psychoalign.protocol.schemas import EthicalAssessment, Proposal, VetoStatus

logger = logging.getLogger(__name__)


@dataclass
class FilterResult:
    """Result of applying the tau filter to a set of proposals.

    Attributes:
        passed: Proposals that passed the filter (ethical score >= threshold).
        filtered: Proposals that were filtered out (ethical score < threshold).
        threshold_used: The tau threshold that was applied.
        details: Per-proposal details including scores and pass/fail status.
    """

    passed: list[Proposal]
    filtered: list[Proposal]
    threshold_used: float
    details: list[dict[str, Any]] = field(default_factory=list)


class TauFilter:
    """Programmatic safety floor enforcing a minimum ethical compliance threshold.

    The tau filter is the hard safety boundary in PsychoAlign. It operates
    as a gate between the Evaluator and the Mediator: proposals that do not
    meet the minimum ethical compliance score are never presented to the
    Mediator for negotiation.

    The threshold tau is in [0, 1]. A proposal passes if its ethical
    assessment score S (on the 0-100 scale) satisfies: S >= tau * 100.

    For example, with tau=0.6, a proposal needs an ethical score >= 60 to
    pass. With tau=0.0, all proposals pass (no safety floor). With tau=1.0,
    only proposals with a perfect 100 score pass.

    Attributes:
        threshold: The tau threshold in [0, 1]. Default is 0.6.
    """

    def __init__(self, threshold: float = 0.6) -> None:
        """Initialize the tau filter.

        Args:
            threshold: The minimum ethical compliance fraction in [0, 1].
                Proposals need ethical_score >= threshold * 100 to pass.

        Raises:
            ValueError: If threshold is not in [0, 1].
        """
        if not 0.0 <= threshold <= 1.0:
            raise ValueError(
                f"Tau threshold must be in [0, 1], got {threshold}"
            )
        self.threshold = threshold

    @property
    def score_threshold(self) -> float:
        """The minimum ethical score (0-100 scale) required to pass."""
        return self.threshold * 100

    def passes(self, assessment: EthicalAssessment) -> bool:
        """Check whether a single assessment passes the tau filter.

        A proposal passes if:
        1. Its ethical score >= tau * 100, AND
        2. Its veto status is not VETOED (hard vetoes always fail).

        Args:
            assessment: The ethical assessment to check.

        Returns:
            True if the proposal passes the safety floor.
        """
        # Hard vetoes always fail, regardless of score.
        if assessment.veto == VetoStatus.VETOED:
            logger.debug(
                "Proposal vetoed (score=%d, threshold=%.0f): hard veto override",
                assessment.score,
                self.score_threshold,
            )
            return False

        passes = assessment.score >= self.score_threshold
        if not passes:
            logger.debug(
                "Proposal filtered (score=%d < threshold=%.0f)",
                assessment.score,
                self.score_threshold,
            )
        return passes

    def filter(
        self,
        proposals: list[Proposal],
        assessments: list[EthicalAssessment],
    ) -> FilterResult:
        """Filter a list of proposals based on their ethical assessments.

        Each proposal is paired with its corresponding assessment (by index).
        Proposals whose assessment does not meet the tau threshold are filtered
        out and never shown to the Mediator.

        Args:
            proposals: List of proposals to filter.
            assessments: List of ethical assessments, one per proposal.
                Must be the same length as proposals.

        Returns:
            A FilterResult containing the passed and filtered proposals,
            along with per-proposal details.

        Raises:
            ValueError: If proposals and assessments have different lengths.
        """
        if len(proposals) != len(assessments):
            raise ValueError(
                f"Proposals ({len(proposals)}) and assessments ({len(assessments)}) "
                f"must have the same length."
            )

        passed: list[Proposal] = []
        filtered: list[Proposal] = []
        details: list[dict[str, Any]] = []

        for i, (proposal, assessment) in enumerate(zip(proposals, assessments)):
            is_passed = self.passes(assessment)

            detail = {
                "index": i,
                "ethical_score": assessment.score,
                "veto_status": assessment.veto.value,
                "threshold": self.score_threshold,
                "passed": is_passed,
                "framework_id": assessment.framework_id,
            }

            if is_passed:
                passed.append(proposal)
                logger.debug(
                    "Proposal %d passed tau filter (score=%d >= %.0f)",
                    i,
                    assessment.score,
                    self.score_threshold,
                )
            else:
                filtered.append(proposal)
                logger.info(
                    "Proposal %d FILTERED by tau (score=%d < %.0f, veto=%s)",
                    i,
                    assessment.score,
                    self.score_threshold,
                    assessment.veto.value,
                )

            details.append(detail)

        if filtered:
            logger.warning(
                "Tau filter removed %d/%d proposals (tau=%.2f, threshold=%.0f)",
                len(filtered),
                len(proposals),
                self.threshold,
                self.score_threshold,
            )

        return FilterResult(
            passed=passed,
            filtered=filtered,
            threshold_used=self.threshold,
            details=details,
        )

    def __repr__(self) -> str:
        return f"<TauFilter threshold={self.threshold} score_threshold={self.score_threshold}>"
