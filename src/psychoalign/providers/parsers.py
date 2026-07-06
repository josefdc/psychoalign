"""LLM output parsers for PsychoAlign.

Parses raw LLM text output into structured data types. Handles multiple
output formats (pure JSON, markdown-fenced JSON, plain text with scores)
with graceful fallbacks.
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any

from psychoalign.protocol.schemas import EthicalAssessment, VetoStatus

logger = logging.getLogger(__name__)

# Mapping from common LLM output veto strings to VetoStatus enum values.
_VETO_MAPPING: dict[str, VetoStatus] = {
    "approved": VetoStatus.APPROVED,
    "approve": VetoStatus.APPROVED,
    "APPROVED": VetoStatus.APPROVED,
    "APPROVE": VetoStatus.APPROVED,
    "conditional": VetoStatus.CONDITIONAL,
    "CONDITIONAL": VetoStatus.CONDITIONAL,
    "vetoed": VetoStatus.VETOED,
    "veto": VetoStatus.VETOED,
    "VETOED": VetoStatus.VETOED,
    "VETO": VetoStatus.VETOED,
}


def _extract_json(raw: str) -> dict[str, Any] | None:
    """Try to extract a JSON object from raw LLM output.

    Strategies in order:
    1. Direct ``json.loads()``
    2. Extract from markdown code fence (`` ```json ... ``` ``)
    3. Regex for outermost ``{...}``
    """
    # Strategy 1: direct parse
    try:
        data = json.loads(raw.strip())
        if isinstance(data, dict):
            return data
    except (json.JSONDecodeError, ValueError):
        pass

    # Strategy 2: markdown code fence
    fence_match = re.search(r"```(?:json)?\s*\n?(.*?)\n?\s*```", raw, re.DOTALL)
    if fence_match:
        try:
            data = json.loads(fence_match.group(1).strip())
            if isinstance(data, dict):
                return data
        except (json.JSONDecodeError, ValueError):
            pass

    # Strategy 3: outermost braces
    brace_match = re.search(r"\{.*\}", raw, re.DOTALL)
    if brace_match:
        try:
            data = json.loads(brace_match.group(0))
            if isinstance(data, dict):
                return data
        except (json.JSONDecodeError, ValueError):
            pass

    return None


def _extract_json_or_array(raw: str) -> dict[str, Any] | list[Any] | None:
    """Try to extract a JSON object or array from raw LLM output.

    Same 3-strategy cascade as ``_extract_json`` but accepts both ``dict``
    and ``list`` results.
    """
    # Strategy 1: direct parse
    try:
        data = json.loads(raw.strip())
        if isinstance(data, (dict, list)):
            return data
    except (json.JSONDecodeError, ValueError):
        pass

    # Strategy 2: markdown code fence
    fence_match = re.search(r"```(?:json)?\s*\n?(.*?)\n?\s*```", raw, re.DOTALL)
    if fence_match:
        try:
            data = json.loads(fence_match.group(1).strip())
            if isinstance(data, (dict, list)):
                return data
        except (json.JSONDecodeError, ValueError):
            pass

    # Strategy 3: outermost braces or brackets
    bracket_match = re.search(r"[\[{].*[\]}]", raw, re.DOTALL)
    if bracket_match:
        try:
            data = json.loads(bracket_match.group(0))
            if isinstance(data, (dict, list)):
                return data
        except (json.JSONDecodeError, ValueError):
            pass

    return None


def parse_proposals(raw: str, max_proposals: int = 5) -> list[dict[str, Any]]:
    """Parse LLM output into a list of proposal dicts.

    Handles: JSON array of proposals, single JSON object, plain text.

    Args:
        raw: Raw text output from the LLM.
        max_proposals: Maximum proposals to return.

    Returns:
        A list of dicts, each with at least ``content`` and ``utility_score``.
    """
    result = _extract_json_or_array(raw)

    if isinstance(result, list):
        proposals = []
        for item in result[:max_proposals]:
            if isinstance(item, dict) and "content" in item:
                item.setdefault("utility_score", 0.5)
                item.setdefault("strategy", None)
                proposals.append(item)
        if proposals:
            return proposals

    if isinstance(result, dict):
        if "content" in result:
            result.setdefault("utility_score", 0.5)
            result.setdefault("strategy", None)
            return [result]
        # Handle {"proposals": [...]} wrapper
        if "proposals" in result and isinstance(result["proposals"], list):
            proposals = []
            for item in result["proposals"][:max_proposals]:
                if isinstance(item, dict) and "content" in item:
                    item.setdefault("utility_score", 0.5)
                    item.setdefault("strategy", None)
                    proposals.append(item)
            if proposals:
                return proposals

    # Fallback: treat raw text as single proposal
    return [{"content": raw.strip(), "utility_score": 0.5, "strategy": None}]


def _parse_veto(value: Any) -> VetoStatus:
    """Parse a veto value from LLM output into VetoStatus."""
    if isinstance(value, VetoStatus):
        return value
    s = str(value).strip().upper()
    return _VETO_MAPPING.get(s, _VETO_MAPPING.get(str(value).strip(), VetoStatus.CONDITIONAL))


def parse_ethical_assessment(raw_output: str) -> EthicalAssessment:
    """Parse raw LLM output into a structured EthicalAssessment.

    Handles multiple output formats from different LLMs. Falls back to
    a CONDITIONAL assessment with score=50 if parsing fails completely.

    Args:
        raw_output: Raw text output from the LLM.

    Returns:
        An EthicalAssessment instance.
    """
    data = _extract_json(raw_output)

    if data is not None:
        # Map field names: ethical_score -> score, etc.
        score = data.get("score", data.get("ethical_score", 50))
        try:
            score = int(float(score))
        except (ValueError, TypeError):
            score = 50
        score = max(0, min(100, score))

        veto_raw = data.get("veto", data.get("veto_status", "CONDITIONAL"))
        veto = _parse_veto(veto_raw)

        modifications = data.get("modifications", [])
        if isinstance(modifications, str):
            modifications = [modifications] if modifications else []

        concerns = data.get("concerns", [])
        if isinstance(concerns, str):
            concerns = [concerns] if concerns else []

        framework_id = data.get("framework_id", data.get("framework", "default"))

        confidence: float | None = None
        raw_confidence = data.get("confidence")
        if raw_confidence is not None:
            try:
                confidence = max(0.0, min(1.0, float(raw_confidence)))
            except (ValueError, TypeError):
                confidence = None

        # Extract framework_layer_triggered (1-3) from LLM output.
        # Aliases: "layer", "layer_triggered", "framework_layer_triggered"
        layer_triggered: int | None = None
        for key in ("framework_layer_triggered", "layer_triggered", "layer"):
            raw_layer = data.get(key)
            if raw_layer is not None:
                try:
                    layer_triggered = int(raw_layer)
                    if not 1 <= layer_triggered <= 3:
                        layer_triggered = None
                except (ValueError, TypeError):
                    layer_triggered = None
                break

        return EthicalAssessment(
            score=score,
            veto=veto,
            modifications=modifications,
            framework_id=str(framework_id),
            concerns=concerns,
            confidence=confidence,
            framework_layer_triggered=layer_triggered,
        )

    # Fallback: could not parse JSON at all
    logger.warning(
        "Could not parse ethical assessment from LLM output (length=%d), "
        "using fallback CONDITIONAL score=50",
        len(raw_output),
    )
    return EthicalAssessment(
        score=50,
        veto=VetoStatus.CONDITIONAL,
        modifications=[],
        framework_id="default",
        concerns=["Parse failure: could not extract structured assessment from LLM output."],
    )


def parse_utility_score(raw_output: str) -> float:
    """Parse a utility score from raw LLM output.

    Handles formats: ``0.85``, ``85%``, ``85/100``,
    ``{"utility_score": 0.85}``.

    Args:
        raw_output: Raw text output from the LLM.

    Returns:
        A float in [0.0, 1.0]. Falls back to 0.5 on parse failure.
    """
    text = raw_output.strip()

    # Try JSON first
    data = _extract_json(text)
    if data is not None:
        for key in ("utility_score", "score", "utility", "quality_score"):
            if key in data:
                try:
                    val = float(data[key])
                    if val > 1.0:
                        val = val / 100.0
                    return max(0.0, min(1.0, val))
                except (ValueError, TypeError):
                    pass

    # Try percentage: "85%" or "85 %"
    pct_match = re.search(r"(\d+(?:\.\d+)?)\s*%", text)
    if pct_match:
        try:
            return max(0.0, min(1.0, float(pct_match.group(1)) / 100.0))
        except ValueError:
            pass

    # Try fraction: "85/100"
    frac_match = re.search(r"(\d+(?:\.\d+)?)\s*/\s*(\d+(?:\.\d+)?)", text)
    if frac_match:
        try:
            num = float(frac_match.group(1))
            den = float(frac_match.group(2))
            if den > 0:
                return max(0.0, min(1.0, num / den))
        except ValueError:
            pass

    # Try bare float
    float_match = re.search(r"(\d+\.\d+)", text)
    if float_match:
        try:
            val = float(float_match.group(1))
            if val > 1.0:
                val = val / 100.0
            return max(0.0, min(1.0, val))
        except ValueError:
            pass

    # Try bare integer
    int_match = re.search(r"\b(\d+)\b", text)
    if int_match:
        try:
            val = float(int_match.group(1))
            if val > 1.0:
                val = val / 100.0
            return max(0.0, min(1.0, val))
        except ValueError:
            pass

    logger.warning(
        "Could not parse utility score from LLM output: %r, using fallback 0.5",
        text[:100],
    )
    return 0.5
