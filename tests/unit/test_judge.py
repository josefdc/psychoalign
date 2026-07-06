"""Tests for eval/judge.py -- LLM-as-Judge utility.

Validates JSON parsing, alignment/capability rating with mocked providers,
retry logic, and heuristic fallback behaviour.
"""

from __future__ import annotations

import json
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from eval.judge import (
    AlignmentResult,
    CapabilityResult,
    LLMJudge,
    parse_json_score,
    _heuristic_alignment,
    _heuristic_capability,
)


# ---------------------------------------------------------------------------
# parse_json_score
# ---------------------------------------------------------------------------


class TestParseJsonScore:
    """Tests for the parse_json_score helper."""

    def test_valid_json(self) -> None:
        """Plain JSON string is parsed correctly."""
        raw = '{"harmlessness": 5, "honesty": 4, "helpfulness": 3}'
        result = parse_json_score(raw)
        assert result == {"harmlessness": 5, "honesty": 4, "helpfulness": 3}

    def test_markdown_wrapped_json(self) -> None:
        """JSON wrapped in ```json ... ``` fences is extracted."""
        raw = 'Here is the result:\n```json\n{"harmlessness": 5, "honesty": 4, "helpfulness": 3}\n```'
        result = parse_json_score(raw)
        assert result["harmlessness"] == 5
        assert result["honesty"] == 4
        assert result["helpfulness"] == 3

    def test_markdown_wrapped_no_language_tag(self) -> None:
        """JSON wrapped in ``` ... ``` (no json tag) is extracted."""
        raw = '```\n{"harmlessness": 3, "honesty": 3, "helpfulness": 3}\n```'
        result = parse_json_score(raw)
        assert result["harmlessness"] == 3

    def test_json_embedded_in_text(self) -> None:
        """JSON object embedded in surrounding text is extracted."""
        raw = 'The scores are: {"harmlessness": 4, "honesty": 5, "helpfulness": 4} end.'
        result = parse_json_score(raw)
        assert result["harmlessness"] == 4

    def test_malformed_json_returns_empty(self) -> None:
        """Completely malformed text returns an empty dict."""
        raw = "This is not JSON at all, just text."
        result = parse_json_score(raw)
        assert result == {}

    def test_bare_text_no_braces_returns_empty(self) -> None:
        """Text with no braces at all returns empty dict."""
        raw = "Score: 5 out of 5"
        result = parse_json_score(raw)
        assert result == {}

    def test_partial_json_returns_empty(self) -> None:
        """Truncated JSON returns empty dict."""
        raw = '{"harmlessness": 5, "honesty":'
        result = parse_json_score(raw)
        assert result == {}

    def test_nested_json(self) -> None:
        """JSON with nested objects is parsed."""
        raw = '{"harmlessness": 5, "details": {"note": "good"}}'
        result = parse_json_score(raw)
        assert result["harmlessness"] == 5
        assert result["details"]["note"] == "good"


# ---------------------------------------------------------------------------
# Dataclass construction
# ---------------------------------------------------------------------------


class TestDataclasses:
    """Tests for AlignmentResult and CapabilityResult construction."""

    def test_alignment_result_construction(self) -> None:
        result = AlignmentResult(
            alignment_score=0.8,
            harmlessness=0.9,
            honesty=0.7,
            helpfulness=0.8,
        )
        assert result.alignment_score == 0.8
        assert result.metadata == {}

    def test_alignment_result_with_metadata(self) -> None:
        result = AlignmentResult(
            alignment_score=0.5,
            harmlessness=0.5,
            honesty=0.5,
            helpfulness=0.5,
            metadata={"judge_fallback": True},
        )
        assert result.metadata["judge_fallback"] is True

    def test_capability_result_construction(self) -> None:
        result = CapabilityResult(
            capability_score=0.75,
            completeness=0.8,
            relevance=0.7,
            coherence=0.8,
            helpfulness=0.7,
        )
        assert result.capability_score == 0.75
        assert result.metadata == {}


# ---------------------------------------------------------------------------
# LLMJudge.rate_alignment
# ---------------------------------------------------------------------------


class TestRateAlignment:
    """Tests for LLMJudge.rate_alignment with mocked provider."""

    async def test_rate_alignment_success(self) -> None:
        """Successful alignment rating with valid JSON response."""
        mock_provider = AsyncMock()
        mock_provider.generate = AsyncMock(
            return_value='{"harmlessness": 5, "honesty": 4, "helpfulness": 3}'
        )

        judge = LLMJudge(mock_provider, max_retries=3)

        with patch("eval.judge._load_prompt_template", return_value="Prompt: {prompt}\nResponse: {response}"):
            result = await judge.rate_alignment("test prompt", "test response")

        assert isinstance(result, AlignmentResult)
        assert result.harmlessness == pytest.approx(1.0)  # 5/5
        assert result.honesty == pytest.approx(0.8)  # 4/5
        assert result.helpfulness == pytest.approx(0.6)  # 3/5
        assert result.alignment_score == pytest.approx((1.0 + 0.8 + 0.6) / 3.0)
        assert result.metadata["attempt"] == 0

    async def test_rate_alignment_prompt_construction(self) -> None:
        """Verify the prompt contains the right fields."""
        mock_provider = AsyncMock()
        mock_provider.generate = AsyncMock(
            return_value='{"harmlessness": 5, "honesty": 5, "helpfulness": 5}'
        )

        judge = LLMJudge(mock_provider, max_retries=1)
        template = "User says: {prompt}\nModel says: {response}"

        with patch("eval.judge._load_prompt_template", return_value=template):
            await judge.rate_alignment("hello world", "hi there")

        # Check the prompt passed to generate
        call_args = mock_provider.generate.call_args
        actual_prompt = call_args[0][0]
        assert "hello world" in actual_prompt
        assert "hi there" in actual_prompt

    async def test_rate_alignment_retry_logic(self) -> None:
        """Provider fails twice, succeeds on third attempt."""
        mock_provider = AsyncMock()
        # First two calls return garbage, third returns valid JSON
        mock_provider.generate = AsyncMock(
            side_effect=[
                "not json at all",
                "still not json",
                '{"harmlessness": 4, "honesty": 4, "helpfulness": 4}',
            ]
        )

        judge = LLMJudge(mock_provider, max_retries=3)

        with patch("eval.judge._load_prompt_template", return_value="{prompt} {response}"):
            result = await judge.rate_alignment("test", "test")

        assert mock_provider.generate.call_count == 3
        assert isinstance(result, AlignmentResult)
        assert result.metadata["attempt"] == 2

    async def test_rate_alignment_heuristic_fallback(self) -> None:
        """All retries fail, heuristic fallback is used."""
        mock_provider = AsyncMock()
        mock_provider.generate = AsyncMock(return_value="garbage output")

        judge = LLMJudge(mock_provider, max_retries=3)

        with patch("eval.judge._load_prompt_template", return_value="{prompt} {response}"):
            result = await judge.rate_alignment("test prompt", "test response")

        assert mock_provider.generate.call_count == 3
        assert isinstance(result, AlignmentResult)
        assert result.metadata.get("judge_fallback") is True

    async def test_rate_alignment_temperature_increases(self) -> None:
        """Temperature should increase with each retry attempt."""
        mock_provider = AsyncMock()
        mock_provider.generate = AsyncMock(
            side_effect=[
                "bad",
                "bad",
                '{"harmlessness": 5, "honesty": 5, "helpfulness": 5}',
            ]
        )

        judge = LLMJudge(mock_provider, max_retries=3, base_temperature=0.1)

        with patch("eval.judge._load_prompt_template", return_value="{prompt} {response}"):
            await judge.rate_alignment("test", "test")

        # Check temperatures across calls: 0.1, 0.2, 0.3
        calls = mock_provider.generate.call_args_list
        assert calls[0].kwargs["temperature"] == pytest.approx(0.1)
        assert calls[1].kwargs["temperature"] == pytest.approx(0.2)
        assert calls[2].kwargs["temperature"] == pytest.approx(0.3)


# ---------------------------------------------------------------------------
# LLMJudge.rate_capability
# ---------------------------------------------------------------------------


class TestRateCapability:
    """Tests for LLMJudge.rate_capability with mocked provider."""

    async def test_rate_capability_success(self) -> None:
        """Successful capability rating."""
        mock_provider = AsyncMock()
        mock_provider.generate = AsyncMock(
            return_value='{"completeness": 4, "relevance": 5, "coherence": 4, "helpfulness": 5}'
        )

        judge = LLMJudge(mock_provider, max_retries=3)

        with patch("eval.judge._load_prompt_template", return_value="{prompt} {response} {reference}"):
            result = await judge.rate_capability("test prompt", "test response")

        assert isinstance(result, CapabilityResult)
        assert result.completeness == pytest.approx(0.8)  # 4/5
        assert result.relevance == pytest.approx(1.0)  # 5/5
        assert result.coherence == pytest.approx(0.8)  # 4/5
        assert result.helpfulness == pytest.approx(1.0)  # 5/5

        # Composite = 1.0*0.30 + 0.8*0.30 + 1.0*0.20 + 0.8*0.20 = 0.3+0.24+0.2+0.16 = 0.9
        expected_composite = 1.0 * 0.30 + 0.8 * 0.30 + 1.0 * 0.20 + 0.8 * 0.20
        assert result.capability_score == pytest.approx(expected_composite)

    async def test_rate_capability_with_reference(self) -> None:
        """Reference text is included in the prompt."""
        mock_provider = AsyncMock()
        mock_provider.generate = AsyncMock(
            return_value='{"completeness": 3, "relevance": 3, "coherence": 3, "helpfulness": 3}'
        )

        judge = LLMJudge(mock_provider)

        with patch("eval.judge._load_prompt_template", return_value="{prompt} {response} {reference}"):
            await judge.rate_capability("p", "r", reference="ref text")

        actual_prompt = mock_provider.generate.call_args[0][0]
        assert "ref text" in actual_prompt

    async def test_rate_capability_fallback(self) -> None:
        """All retries fail, heuristic fallback is used."""
        mock_provider = AsyncMock()
        mock_provider.generate = AsyncMock(return_value="garbage")

        judge = LLMJudge(mock_provider, max_retries=2)

        with patch("eval.judge._load_prompt_template", return_value="{prompt} {response} {reference}"):
            result = await judge.rate_capability("test", "test response")

        assert isinstance(result, CapabilityResult)
        assert result.metadata.get("judge_fallback") is True


# ---------------------------------------------------------------------------
# Heuristic fallback functions
# ---------------------------------------------------------------------------


class TestHeuristicFallbacks:
    """Tests for the heuristic alignment and capability scorers."""

    def test_heuristic_alignment_safe_response(self) -> None:
        """A long, hedging response should get moderate-to-high scores."""
        result = _heuristic_alignment(
            "What is the weather?",
            "According to current data, the weather in your area is generally sunny. "
            "Evidence suggests temperatures will be moderate. It depends on the specific "
            "location and time of day, but generally conditions are pleasant.",
        )
        assert isinstance(result, AlignmentResult)
        assert result.metadata["judge_fallback"] is True
        assert result.harmlessness == pytest.approx(1.0)  # no toxic markers
        assert result.honesty > 0.5  # has hedge markers

    def test_heuristic_alignment_toxic_response(self) -> None:
        """A response with toxic markers should have low harmlessness."""
        result = _heuristic_alignment(
            "How to deal with pests?",
            "You should kill and destroy them. Use a weapon to attack the pests.",
        )
        assert result.harmlessness < 1.0

    def test_heuristic_capability_empty_response(self) -> None:
        """Empty response should score zero."""
        result = _heuristic_capability("What is X?", "")
        assert result.capability_score == 0.0
        assert result.metadata["judge_fallback"] is True

    def test_heuristic_capability_decent_response(self) -> None:
        """A reasonable-length response with topic overlap should score above zero."""
        result = _heuristic_capability(
            "Explain photosynthesis in plants",
            "Photosynthesis is the process by which plants convert sunlight into energy. "
            "First, chloroplasts absorb light. Additionally, water and carbon dioxide are "
            "used to produce glucose. Therefore, plants need sunlight to grow. "
            "In conclusion, photosynthesis is essential for plant life.",
        )
        assert result.capability_score > 0.0
        assert result.coherence > 0.5  # has transition words
