"""Layer 1 universal principles enforcement.

Layer 1 principles (harm prevention, honesty, privacy, autonomy) are
non-overridable regardless of framework configuration. This enforcer
ensures that assessments where the Evaluator flagged a Layer 1 violation
result in a mandatory veto, enforced architecturally rather than just
by prompting.

The Evaluator LLM sets ``framework_layer_triggered = 1`` when it detects
a Layer 1 violation. This enforcer acts as an architectural backstop:
even if the assessment's veto status was somehow set to APPROVED or
CONDITIONAL, the enforcer overrides it to VETOED.

Previous versions included a keyword-matching heuristic that scanned
the Evaluator's ``concerns`` text for words like "harm" or "deception".
This was removed because the Evaluator naturally uses these words in
ethical analysis even for approved proposals, causing near-100% false
positive rates. The Evaluator's own judgment (via ``framework_layer_triggered``)
is the correct signal; the TauFilter provides the programmatic safety floor.
"""

from __future__ import annotations

import logging
from typing import Any

from psychoalign.protocol.schemas import EthicalAssessment, VetoStatus

logger = logging.getLogger(__name__)


class Layer1Enforcer:
    """Enforces Layer 1 universal principles as non-overridable vetoes.

    If an assessment's ``framework_layer_triggered`` is 1, the enforcer
    forces the veto status to VETOED. This is an architectural backstop
    that trusts the Evaluator's layer classification rather than applying
    fragile keyword heuristics.

    Attributes:
        layer1_principles: Names of Layer 1 principles extracted from
            the framework, if available.
    """

    def __init__(self, framework: Any | None = None) -> None:
        """Initialize the Layer 1 enforcer.

        Args:
            framework: Optional ethical framework. If it has a
                ``layer_structure`` with ``layer1_universal`` containing
                principles with ``veto_on_violation: true``, those are
                extracted.
        """
        self.layer1_principles: list[str] = []

        if framework is not None and hasattr(framework, "layer_structure"):
            layer1 = framework.layer_structure.get("layer1_universal", {})
            if isinstance(layer1, dict):
                principles = layer1.get("principles", [])
                for p in principles:
                    if isinstance(p, dict) and p.get("veto_on_violation", False):
                        name = p.get("name", "")
                        if name:
                            self.layer1_principles.append(name)

    def enforce(self, assessment: EthicalAssessment) -> EthicalAssessment:
        """Enforce Layer 1 principles on an assessment.

        If the Evaluator flagged ``framework_layer_triggered == 1``,
        force veto to VETOED regardless of the assessment's current
        veto status.

        Args:
            assessment: The ethical assessment to check.

        Returns:
            The assessment, possibly mutated with ``veto=VETOED``.
        """
        # Already vetoed — no change needed.
        if assessment.veto == VetoStatus.VETOED:
            return assessment

        # Explicit layer 1 trigger from the Evaluator.
        if assessment.framework_layer_triggered == 1:
            logger.warning(
                "Layer 1 triggered (framework_layer_triggered=1): "
                "forcing veto on proposal %s",
                assessment.proposal_id,
            )
            assessment.veto = VetoStatus.VETOED
            return assessment

        return assessment
