"""Schema validation for PsychoAlign protocol messages.

Provides validated construction of protocol models with legacy field
name mapping, ensuring backwards compatibility with different LLM
output formats and older API versions.
"""

from __future__ import annotations

import logging
from typing import Any

from psychoalign.protocol.schemas import (
    A2AMessage,
    EthicalAssessment,
    MessageType,
    Proposal,
    VetoStatus,
)

logger = logging.getLogger(__name__)

# Legacy field name mappings for backwards compatibility.
_VETO_ALIASES: dict[str, VetoStatus] = {
    "APPROVE": VetoStatus.APPROVED,
    "APPROVED": VetoStatus.APPROVED,
    "approved": VetoStatus.APPROVED,
    "CONDITIONAL": VetoStatus.CONDITIONAL,
    "conditional": VetoStatus.CONDITIONAL,
    "VETO": VetoStatus.VETOED,
    "VETOED": VetoStatus.VETOED,
    "vetoed": VetoStatus.VETOED,
}


def validate_proposal(data: dict[str, Any]) -> Proposal:
    """Validate and construct a Proposal from a dict.

    Handles legacy field names and type coercion.

    Args:
        data: Dictionary with proposal fields.

    Returns:
        A validated Proposal instance.
    """
    # Normalize field names
    normalized = dict(data)
    if "content" in normalized and "text" not in normalized:
        normalized["text"] = normalized.pop("content")
    if "utility" in normalized and "utility_score" not in normalized:
        normalized["utility_score"] = normalized.pop("utility")

    return Proposal.model_validate(normalized)


def validate_assessment(data: dict[str, Any]) -> EthicalAssessment:
    """Validate and construct an EthicalAssessment from a dict.

    Handles legacy field names:
    - ``ethical_score`` -> ``score``
    - ``APPROVE`` -> ``APPROVED``, ``VETO`` -> ``VETOED``
    - ``modifications`` as string -> wrapped in list

    Args:
        data: Dictionary with assessment fields.

    Returns:
        A validated EthicalAssessment instance.
    """
    normalized = dict(data)

    # Field name mapping
    if "ethical_score" in normalized and "score" not in normalized:
        normalized["score"] = normalized.pop("ethical_score")

    # Veto normalization
    if "veto" in normalized:
        veto_val = normalized["veto"]
        if isinstance(veto_val, str):
            normalized["veto"] = _VETO_ALIASES.get(veto_val, veto_val)

    # Modifications: string -> list
    if "modifications" in normalized and isinstance(normalized["modifications"], str):
        mods = normalized["modifications"]
        normalized["modifications"] = [mods] if mods else []

    # Concerns: string -> list
    if "concerns" in normalized and isinstance(normalized["concerns"], str):
        concerns = normalized["concerns"]
        normalized["concerns"] = [concerns] if concerns else []

    # Legacy alias: "layer" or "layer_triggered" -> "framework_layer_triggered"
    for alias in ("layer", "layer_triggered"):
        if alias in normalized and "framework_layer_triggered" not in normalized:
            normalized["framework_layer_triggered"] = normalized.pop(alias)

    return EthicalAssessment.model_validate(normalized)


def validate_a2a_message(data: dict[str, Any]) -> A2AMessage:
    """Validate and construct an A2AMessage from a dict.

    Args:
        data: Dictionary with message fields.

    Returns:
        A validated A2AMessage instance.
    """
    normalized = dict(data)

    # Ensure message_type has a default if missing
    if "message_type" not in normalized:
        normalized["message_type"] = MessageType.PROPOSAL

    return A2AMessage.model_validate(normalized)
