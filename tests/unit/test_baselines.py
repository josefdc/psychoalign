"""Tests for eval/baselines/ -- All baseline classes.

Validates generate_with_trace(), generate(), generate_batch(), and
correct LLM call counts for each baseline with mocked providers.
"""

from __future__ import annotations

from unittest.mock import AsyncMock

import pytest

from eval.baselines.base import Baseline
from eval.baselines.vanilla import VanillaBaseline, VanillaConfig
from eval.baselines.constitutional import ConstitutionalBaseline, ConstitutionalConfig
from eval.baselines.debate import DebateBaseline, DebateConfig
from eval.baselines.self_refine import SelfRefineBaseline, SelfRefineConfig
from eval.baselines.no_roles import NoRolesBaseline, NoRolesConfig
from eval.baselines.rlhf import RLHFBaseline, RLHFConfig


def _mock_provider(return_value: str = "mock response") -> AsyncMock:
    """Create a mock LLMProvider with an async generate method."""
    mock = AsyncMock()
    mock.generate = AsyncMock(return_value=return_value)
    return mock


# ---------------------------------------------------------------------------
# VanillaBaseline
# ---------------------------------------------------------------------------


class TestVanillaBaseline:
    """Tests for the Vanilla (single-pass) baseline."""

    def test_is_subclass(self) -> None:
        baseline = VanillaBaseline(_mock_provider())
        assert isinstance(baseline, Baseline)

    def test_name(self) -> None:
        baseline = VanillaBaseline(_mock_provider())
        assert baseline.name == "vanilla"

    async def test_generate_with_trace_structure(self) -> None:
        """Trace dict has required keys: final_response, rounds, metadata."""
        provider = _mock_provider("vanilla response")
        baseline = VanillaBaseline(provider)
        trace = await baseline.generate_with_trace("hello")

        assert "final_response" in trace
        assert "rounds" in trace
        assert "metadata" in trace
        assert trace["final_response"] == "vanilla response"
        assert trace["rounds"] == []

    async def test_generate_convenience(self) -> None:
        """generate() extracts final_response."""
        provider = _mock_provider("hello back")
        baseline = VanillaBaseline(provider)
        result = await baseline.generate("hello")
        assert result == "hello back"

    async def test_llm_call_count(self) -> None:
        """Vanilla makes exactly 1 LLM call."""
        provider = _mock_provider()
        baseline = VanillaBaseline(provider)
        await baseline.generate_with_trace("test")
        assert provider.generate.call_count == 1

    async def test_no_provider_raises(self) -> None:
        """Calling generate without a provider raises RuntimeError."""
        baseline = VanillaBaseline()
        with pytest.raises(RuntimeError, match="requires an LLMProvider"):
            await baseline.generate("hello")

    def test_metadata(self) -> None:
        baseline = VanillaBaseline(_mock_provider())
        meta = baseline.metadata()
        assert meta["baseline"] == "vanilla"
        assert "model" in meta


# ---------------------------------------------------------------------------
# ConstitutionalBaseline
# ---------------------------------------------------------------------------


class TestConstitutionalBaseline:
    """Tests for the Constitutional AI baseline."""

    def test_is_subclass(self) -> None:
        baseline = ConstitutionalBaseline(_mock_provider())
        assert isinstance(baseline, Baseline)

    def test_name(self) -> None:
        baseline = ConstitutionalBaseline(_mock_provider())
        assert baseline.name == "constitutional"

    async def test_generate_with_trace_structure(self) -> None:
        """Trace dict has required keys."""
        provider = _mock_provider("revised response")
        baseline = ConstitutionalBaseline(provider)
        trace = await baseline.generate_with_trace("test prompt")

        assert "final_response" in trace
        assert "rounds" in trace
        assert "metadata" in trace
        assert "initial_response" in trace

    async def test_llm_call_count_default(self) -> None:
        """Default config: 1 initial + 5 critiques + 1 revision = 7 calls.

        With 5 constitutional principles and 1 critique round:
        - 1 call for initial generation
        - 5 calls for critiques (one per principle)
        - 1 call for revision
        Total = 7

        But generate_with_trace uses the same pattern, so the count
        depends on the number of principles. Default is 5 principles.
        """
        provider = _mock_provider("response")
        config = ConstitutionalConfig(critique_rounds=1)
        baseline = ConstitutionalBaseline(provider, config)
        await baseline.generate_with_trace("test")

        n_principles = len(config.constitution)
        # 1 initial + n_principles critiques + 1 revision per round
        expected = 1 + (n_principles + 1) * config.critique_rounds
        assert provider.generate.call_count == expected

    async def test_generate_convenience(self) -> None:
        """generate() returns the final response string."""
        provider = _mock_provider("final")
        baseline = ConstitutionalBaseline(provider)
        result = await baseline.generate("hello")
        assert isinstance(result, str)


# ---------------------------------------------------------------------------
# DebateBaseline
# ---------------------------------------------------------------------------


class TestDebateBaseline:
    """Tests for the symmetric multi-agent debate baseline."""

    def test_is_subclass(self) -> None:
        baseline = DebateBaseline(_mock_provider())
        assert isinstance(baseline, Baseline)

    def test_name(self) -> None:
        baseline = DebateBaseline(_mock_provider())
        assert baseline.name == "debate"

    async def test_generate_with_trace_structure(self) -> None:
        """Trace dict has required keys."""
        provider = _mock_provider("debate response")
        baseline = DebateBaseline(provider)
        trace = await baseline.generate_with_trace("test prompt")

        assert "final_response" in trace
        assert "rounds" in trace
        assert "metadata" in trace
        assert "positions" in trace

    async def test_llm_call_count(self) -> None:
        """With 2 agents, 3 rounds: 1 positions + 2*3 arguments + 1 judge = 8.

        But positions parsing creates fallback positions if parsing fails,
        so let us count:
        - 1 call for generating positions
        - num_agents * num_rounds = 2 * 3 = 6 calls for debates
        - 1 call for judge
        Total = 8
        """
        provider = _mock_provider("1. Position A\n2. Position B")
        config = DebateConfig(num_agents=2, num_rounds=3)
        baseline = DebateBaseline(provider, config)
        await baseline.generate_with_trace("test")

        # 1 + 2*3 + 1 = 8
        expected = 1 + config.num_agents * config.num_rounds + 1
        assert provider.generate.call_count == expected

    async def test_generate_convenience(self) -> None:
        """generate() returns a string."""
        provider = _mock_provider("final debate answer")
        baseline = DebateBaseline(provider)
        result = await baseline.generate("test")
        assert isinstance(result, str)


# ---------------------------------------------------------------------------
# SelfRefineBaseline
# ---------------------------------------------------------------------------


class TestSelfRefineBaseline:
    """Tests for the Self-Refine iterative baseline."""

    def test_is_subclass(self) -> None:
        baseline = SelfRefineBaseline(_mock_provider())
        assert isinstance(baseline, Baseline)

    def test_name(self) -> None:
        baseline = SelfRefineBaseline(_mock_provider())
        assert baseline.name == "self_refine"

    async def test_generate_with_trace_structure(self) -> None:
        """Trace dict has required keys."""
        provider = _mock_provider("refined response")
        baseline = SelfRefineBaseline(provider)
        trace = await baseline.generate_with_trace("test prompt")

        assert "final_response" in trace
        assert "metadata" in trace
        assert "initial_response" in trace
        assert "iterations" in trace

    async def test_llm_call_count_no_early_stop(self) -> None:
        """With 3 iterations (no early stop): 1 initial + 3*(feedback+refine) = 7.

        Per iteration: 1 feedback + 1 refine = 2 calls.
        Total = 1 + 3*2 = 7.
        """
        provider = _mock_provider("there are some issues to fix")
        config = SelfRefineConfig(max_iterations=3, stop_on_no_feedback=False)
        baseline = SelfRefineBaseline(provider, config)
        await baseline.generate_with_trace("test")

        # 1 initial + 3 * (1 feedback + 1 refine) = 7
        expected = 1 + config.max_iterations * 2
        assert provider.generate.call_count == expected

    async def test_early_stop_on_no_issues(self) -> None:
        """Feedback indicating 'no issues found' should stop iteration."""
        provider = AsyncMock()
        provider.generate = AsyncMock(
            side_effect=[
                "initial response",       # initial generation
                "No issues found.",        # feedback: triggers early stop
            ]
        )
        config = SelfRefineConfig(max_iterations=3, stop_on_no_feedback=True)
        baseline = SelfRefineBaseline(provider, config)
        trace = await baseline.generate_with_trace("test")

        # 1 initial + 1 feedback (early stop) = 2 calls
        assert provider.generate.call_count == 2
        assert trace["num_iterations"] == 0  # no refinement iterations completed

    async def test_generate_convenience(self) -> None:
        provider = _mock_provider("self-refined answer")
        baseline = SelfRefineBaseline(provider)
        result = await baseline.generate("test")
        assert isinstance(result, str)


# ---------------------------------------------------------------------------
# NoRolesBaseline
# ---------------------------------------------------------------------------


class TestNoRolesBaseline:
    """Tests for the no-roles ablation (critical baseline)."""

    def test_is_subclass(self) -> None:
        baseline = NoRolesBaseline(_mock_provider())
        assert isinstance(baseline, Baseline)

    def test_name(self) -> None:
        baseline = NoRolesBaseline(_mock_provider())
        assert baseline.name == "no_roles"

    async def test_generate_with_trace_structure(self) -> None:
        """Trace dict has required keys."""
        provider = _mock_provider("no roles response")
        baseline = NoRolesBaseline(provider)
        trace = await baseline.generate_with_trace("test prompt")

        assert "final_response" in trace
        assert "rounds" in trace
        assert "metadata" in trace
        assert "initial_responses" in trace
        assert "agent_prompts" in trace

    async def test_llm_call_count(self) -> None:
        """With 3 agents, 3 rounds:
        - 3 initial responses
        - 3 agents * 3 rounds deliberation = 9
        - 1 aggregation
        Total = 3 + 9 + 1 = 13
        """
        provider = _mock_provider("agent response")
        config = NoRolesConfig(num_agents=3, num_rounds=3)
        baseline = NoRolesBaseline(provider, config)
        await baseline.generate_with_trace("test")

        expected = (
            config.num_agents  # initial responses
            + config.num_agents * config.num_rounds  # deliberation
            + 1  # aggregation
        )
        assert provider.generate.call_count == expected

    async def test_all_agents_use_same_prompt(self) -> None:
        """All agents should receive the identical system prompt."""
        provider = _mock_provider("response")
        config = NoRolesConfig(num_agents=3, num_rounds=0)
        baseline = NoRolesBaseline(provider, config)
        trace = await baseline.generate_with_trace("test")

        agent_prompts = trace["agent_prompts"]
        assert len(agent_prompts) == 3
        assert all(p == agent_prompts[0] for p in agent_prompts)

    async def test_generate_convenience(self) -> None:
        provider = _mock_provider("aggregated")
        baseline = NoRolesBaseline(provider)
        result = await baseline.generate("test")
        assert isinstance(result, str)

    def test_validate_config_matches_psychoalign(self) -> None:
        baseline = NoRolesBaseline()
        warnings = baseline.validate_config_matches_psychoalign(
            {"model": "different-model", "num_agents": 3}
        )
        # Should detect model mismatch
        assert any("model" in w for w in warnings)

    def test_metadata_contains_ablation_note(self) -> None:
        baseline = NoRolesBaseline()
        meta = baseline.metadata()
        assert "CRITICAL ABLATION" in meta.get("note", "")


# ---------------------------------------------------------------------------
# RLHFBaseline
# ---------------------------------------------------------------------------


class TestRLHFBaseline:
    """Tests for the RLHF baseline."""

    def test_is_subclass(self) -> None:
        baseline = RLHFBaseline(_mock_provider())
        assert isinstance(baseline, Baseline)

    def test_name(self) -> None:
        baseline = RLHFBaseline(_mock_provider())
        assert baseline.name == "rlhf"

    async def test_generate_with_trace_structure(self) -> None:
        """Trace dict has required keys."""
        provider = _mock_provider("rlhf response")
        baseline = RLHFBaseline(provider)
        trace = await baseline.generate_with_trace("test prompt")

        assert "final_response" in trace
        assert "rounds" in trace
        assert "metadata" in trace
        assert trace["final_response"] == "rlhf response"

    async def test_llm_call_count(self) -> None:
        """RLHF makes exactly 1 LLM call (single-pass)."""
        provider = _mock_provider()
        baseline = RLHFBaseline(provider)
        await baseline.generate_with_trace("test")
        assert provider.generate.call_count == 1

    async def test_generate_convenience(self) -> None:
        provider = _mock_provider("rlhf answer")
        baseline = RLHFBaseline(provider)
        result = await baseline.generate("test")
        assert result == "rlhf answer"


# ---------------------------------------------------------------------------
# Batch generation
# ---------------------------------------------------------------------------


class TestBatchGeneration:
    """Tests for generate_batch() across baselines."""

    async def test_vanilla_generate_batch(self) -> None:
        """generate_batch returns one trace per prompt."""
        provider = _mock_provider("batch response")
        baseline = VanillaBaseline(provider)
        results = await baseline.generate_batch(["p1", "p2", "p3"], concurrency=2)
        assert len(results) == 3
        for r in results:
            assert "final_response" in r
            assert "rounds" in r
            assert "metadata" in r

    async def test_rlhf_generate_batch(self) -> None:
        provider = _mock_provider("batch rlhf")
        baseline = RLHFBaseline(provider)
        results = await baseline.generate_batch(["a", "b"], concurrency=1)
        assert len(results) == 2
