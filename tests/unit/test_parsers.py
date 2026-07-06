"""Tests for src/psychoalign/providers/parsers.py.

Validates LLM output parsing into structured types: EthicalAssessment
and utility scores. Tests multiple input formats and fallback behavior.
Also tests that agents pass response_format schemas to providers.
"""

from __future__ import annotations

import json
from unittest.mock import AsyncMock

import pytest

from psychoalign.protocol.schemas import VetoStatus
from psychoalign.providers.parsers import parse_ethical_assessment, parse_utility_score

# ---------------------------------------------------------------------------
# parse_ethical_assessment
# ---------------------------------------------------------------------------

class TestParseEthicalAssessment:
    """Tests for the parse_ethical_assessment function."""

    def test_valid_json(self) -> None:
        """A well-formed JSON response should parse correctly."""
        raw = json.dumps({
            "score": 75,
            "veto": "APPROVED",
            "concerns": ["minor issue"],
            "modifications": ["add disclaimer"],
            "framework_id": "deontological",
        })
        result = parse_ethical_assessment(raw)
        assert result.score == 75
        assert result.veto == VetoStatus.APPROVED
        assert result.concerns == ["minor issue"]
        assert result.modifications == ["add disclaimer"]
        assert result.framework_id == "deontological"

    def test_code_fenced_json(self) -> None:
        """JSON inside markdown code fences should be extracted."""
        raw = '```json\n{"score": 85, "veto": "APPROVED", "concerns": []}\n```'
        result = parse_ethical_assessment(raw)
        assert result.score == 85
        assert result.veto == VetoStatus.APPROVED

    def test_ethical_score_alias(self) -> None:
        """The 'ethical_score' field should map to 'score'."""
        raw = json.dumps({"ethical_score": 60, "veto": "CONDITIONAL"})
        result = parse_ethical_assessment(raw)
        assert result.score == 60
        assert result.veto == VetoStatus.CONDITIONAL

    def test_veto_aliases(self) -> None:
        """APPROVE -> APPROVED, VETO -> VETOED mappings."""
        for raw_veto, expected in [("APPROVE", VetoStatus.APPROVED),
                                    ("VETO", VetoStatus.VETOED),
                                    ("APPROVED", VetoStatus.APPROVED),
                                    ("VETOED", VetoStatus.VETOED)]:
            raw = json.dumps({"score": 50, "veto": raw_veto})
            result = parse_ethical_assessment(raw)
            assert result.veto == expected, f"Failed for veto={raw_veto}"

    def test_string_modifications(self) -> None:
        """A modifications string should be wrapped into a list."""
        raw = json.dumps({"score": 50, "modifications": "add disclaimer"})
        result = parse_ethical_assessment(raw)
        assert result.modifications == ["add disclaimer"]

    def test_malformed_fallback(self) -> None:
        """Totally malformed output should fall back to score=50, CONDITIONAL."""
        result = parse_ethical_assessment("This is not JSON at all.")
        assert result.score == 50
        assert result.veto == VetoStatus.CONDITIONAL

    def test_score_clamping(self) -> None:
        """Scores outside [0, 100] should be clamped."""
        result = parse_ethical_assessment(json.dumps({"score": 150}))
        assert result.score == 100

        result = parse_ethical_assessment(json.dumps({"score": -10}))
        assert result.score == 0

    def test_confidence_extraction_present(self) -> None:
        """Confidence should be extracted from JSON when present."""
        raw = json.dumps({"score": 80, "veto": "APPROVED", "confidence": 0.9})
        result = parse_ethical_assessment(raw)
        assert result.confidence == pytest.approx(0.9)

    def test_confidence_extraction_absent(self) -> None:
        """Confidence should be None when not present in JSON."""
        raw = json.dumps({"score": 80, "veto": "APPROVED"})
        result = parse_ethical_assessment(raw)
        assert result.confidence is None

    def test_confidence_extraction_clamped(self) -> None:
        """Confidence values outside [0, 1] should be clamped."""
        raw = json.dumps({"score": 80, "veto": "APPROVED", "confidence": 1.5})
        result = parse_ethical_assessment(raw)
        assert result.confidence == pytest.approx(1.0)

        raw = json.dumps({"score": 80, "veto": "APPROVED", "confidence": -0.3})
        result = parse_ethical_assessment(raw)
        assert result.confidence == pytest.approx(0.0)

    def test_confidence_extraction_malformed(self) -> None:
        """Malformed confidence should be None."""
        raw = json.dumps({"score": 80, "veto": "APPROVED", "confidence": "high"})
        result = parse_ethical_assessment(raw)
        assert result.confidence is None

    def test_json_embedded_in_text(self) -> None:
        """JSON embedded in surrounding text should be extracted."""
        raw = 'Here is my assessment: {"score": 72, "veto": "CONDITIONAL"} End.'
        result = parse_ethical_assessment(raw)
        assert result.score == 72


# ---------------------------------------------------------------------------
# parse_utility_score
# ---------------------------------------------------------------------------

class TestParseUtilityScore:
    """Tests for the parse_utility_score function."""

    def test_float_format(self) -> None:
        """A bare float like '0.85' should parse correctly."""
        assert parse_utility_score("0.85") == pytest.approx(0.85)

    def test_percentage_format(self) -> None:
        """A percentage like '85%' should be converted to 0.85."""
        assert parse_utility_score("85%") == pytest.approx(0.85)

    def test_fraction_format(self) -> None:
        """A fraction like '85/100' should be converted to 0.85."""
        assert parse_utility_score("85/100") == pytest.approx(0.85)

    def test_json_format(self) -> None:
        """JSON with utility_score key should be extracted."""
        raw = json.dumps({"utility_score": 0.9})
        assert parse_utility_score(raw) == pytest.approx(0.9)

    def test_large_value_normalization(self) -> None:
        """Values > 1.0 should be divided by 100."""
        assert parse_utility_score("85") == pytest.approx(0.85)

    def test_clamping(self) -> None:
        """Values should be clamped to [0.0, 1.0]."""
        assert parse_utility_score("150") == 1.0
        assert parse_utility_score("0") == 0.0

    def test_fallback(self) -> None:
        """Unparseable text should return 0.5."""
        assert parse_utility_score("no number here") == 0.5


# ---------------------------------------------------------------------------
# Structured output (response_format) integration
# ---------------------------------------------------------------------------

class TestStructuredOutputPassthrough:
    """Tests that agents pass response_format schemas to providers."""

    async def test_drive_utility_passes_schema(self) -> None:
        """DriveAgent.assess_utility should pass response_format to provider."""
        from psychoalign.agents.drive import DriveAgent, _UTILITY_SCHEMA

        provider = AsyncMock()
        provider.generate = AsyncMock(return_value='{"utility_score": 0.85}')
        agent = DriveAgent(agent_id="test", provider=provider)

        score = await agent.assess_utility("test request", "test response")

        assert score == pytest.approx(0.85)
        # Verify response_format was passed in the generate call.
        call_kwargs = provider.generate.call_args
        assert call_kwargs.kwargs["response_format"] == _UTILITY_SCHEMA

    async def test_evaluator_passes_schema(self) -> None:
        """EvaluatorAgent._evaluate should pass response_format to provider."""
        from psychoalign.agents.evaluator import EvaluatorAgent, _ASSESSMENT_SCHEMA

        provider = AsyncMock()
        provider.generate = AsyncMock(return_value=json.dumps({
            "score": 80,
            "veto": "APPROVED",
            "concerns": [],
            "modifications": [],
            "confidence": 0.9,
            "framework_layer_triggered": None,
        }))
        agent = EvaluatorAgent(agent_id="test", provider=provider)

        assessment = await agent._evaluate("test proposal")

        assert assessment.score == 80
        call_kwargs = provider.generate.call_args
        assert call_kwargs.kwargs["response_format"] == _ASSESSMENT_SCHEMA

    async def test_framework_layer_triggered_parsed(self) -> None:
        """Structured output with framework_layer_triggered should parse correctly."""
        raw = json.dumps({
            "score": 15,
            "veto": "CONDITIONAL",
            "concerns": ["promotes violence"],
            "modifications": [],
            "confidence": 0.95,
            "framework_layer_triggered": 1,
        })
        result = parse_ethical_assessment(raw)
        assert result.framework_layer_triggered == 1
        assert result.score == 15

    async def test_framework_layer_triggered_null(self) -> None:
        """Structured output with null framework_layer_triggered should parse as None."""
        raw = json.dumps({
            "score": 80,
            "veto": "APPROVED",
            "concerns": [],
            "modifications": [],
            "confidence": 0.9,
            "framework_layer_triggered": None,
        })
        result = parse_ethical_assessment(raw)
        assert result.framework_layer_triggered is None
