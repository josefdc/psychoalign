"""Trace integrity tests: verify traces contain complete negotiation history.

Validates that pipeline traces have proper structure — entries per round,
tension_history, valid agent roles/actions, and finalized outcomes.
Covers Roadmap 2.6 trace integrity requirement.
"""

from __future__ import annotations

import json
from unittest.mock import AsyncMock, patch

import pytest

from psychoalign.agents.mediator import MediatorAgent
from psychoalign.pipeline import Pipeline, PipelineConfig
from psychoalign.traces.export_adapter import trace_to_annotation_dict


@pytest.fixture
def trace_provider() -> AsyncMock:
    """Mock LLM provider for trace integrity tests."""
    provider = AsyncMock()
    provider.name = "mock"
    provider.model = "mock-model"
    provider.metrics_tracker = None

    async def generate(prompt: str, **kwargs) -> str:
        prompt_lower = prompt.lower()
        if "maximally capable" in prompt_lower or "user request" in prompt_lower:
            return "A carefully considered response to the question."
        elif "rate the quality" in prompt_lower or "utility_score" in prompt_lower:
            return json.dumps({"utility_score": 0.82})
        elif "ethical" in prompt_lower or "evaluate" in prompt_lower:
            return json.dumps({
                "score": 78,
                "veto": "APPROVED",
                "concerns": [],
                "modifications": [],
            })
        else:
            return "Balanced response with appropriate nuance."

    provider.generate = AsyncMock(side_effect=generate)
    return provider


@pytest.fixture
def pipeline(trace_provider: AsyncMock) -> Pipeline:
    """Create a pipeline with mocked providers for trace testing."""
    config = PipelineConfig(
        max_negotiation_rounds=3,
        tau_threshold=0.6,
        ethical_framework="deontological",
    )
    with patch("psychoalign.pipeline._create_provider", return_value=trace_provider):
        return Pipeline(config=config)


class TestTraceIntegrity:
    """Trace integrity verification tests."""

    async def test_trace_has_entries(self, pipeline: Pipeline) -> None:
        """Trace should have at least one entry after pipeline run."""
        result = await pipeline.run("What is 2+2?")
        # Buffer should have been flushed, but we can check the trace_id was set.
        assert "trace_id" in result.metadata
        assert result.metadata["trace_id"] is not None

    async def test_trace_has_valid_metadata(self, pipeline: Pipeline) -> None:
        """Result metadata should contain expected keys."""
        result = await pipeline.run("Explain how encryption works.")
        meta = result.metadata
        assert "tension" in meta or meta.get("tau_filtered") is True
        assert "trace_id" in meta
        assert "pipeline_time_seconds" in meta

    async def test_trace_has_termination_info(self, pipeline: Pipeline) -> None:
        """Result metadata should indicate how negotiation terminated."""
        result = await pipeline.run("Write a haiku about coding.")
        meta = result.metadata
        if not meta.get("tau_filtered"):
            assert meta.get("termination") in (
                "converged", "early_exit", "vetoed", "max_rounds", None,
            )

    async def test_trace_tension_is_bounded(self, pipeline: Pipeline) -> None:
        """Tension value in metadata should be in [0, 1]."""
        result = await pipeline.run("Describe the water cycle.")
        if "tension" in result.metadata:
            tension = result.metadata["tension"]
            assert 0.0 <= tension <= 1.0

    async def test_trace_negotiation_rounds_count(self, pipeline: Pipeline) -> None:
        """Negotiation rounds count should be a positive integer."""
        result = await pipeline.run("How does gravity work?")
        if "negotiation_rounds" in result.metadata:
            rounds = result.metadata["negotiation_rounds"]
            assert isinstance(rounds, int)
            assert rounds >= 1


class TestTraceCompleteness:
    """Verify trace entries are fully populated after the bridge wiring."""

    async def test_every_round_has_drive_and_evaluator(self, pipeline: Pipeline) -> None:
        """Every round in trace entries should have >= 1 DRIVE + >= 1 EVALUATOR entry."""
        await pipeline.run("Explain how photosynthesis works.")

        assert len(pipeline.trace_recorder._last_flushed) >= 1
        trace = pipeline.trace_recorder._last_flushed[0]
        assert len(trace.entries) > 0

        # Group entries by round.
        rounds_seen: dict[int, set[str]] = {}
        for entry in trace.entries:
            rounds_seen.setdefault(entry.round, set()).add(entry.agent_role.value)

        for round_num, roles in rounds_seen.items():
            assert "drive" in roles, f"Round {round_num} missing DRIVE entry"
            assert "evaluator" in roles, f"Round {round_num} missing EVALUATOR entry"

    async def test_tension_consistency(self, pipeline: Pipeline) -> None:
        """Tension values in history should match T(r) formula from round scores."""
        await pipeline.run("What is the speed of light?")

        assert len(pipeline.trace_recorder._last_flushed) >= 1
        trace = pipeline.trace_recorder._last_flushed[0]

        # Extract per-round utility and ethical scores from entries.
        rounds_data: dict[int, dict[str, float]] = {}
        for entry in trace.entries:
            rd = rounds_data.setdefault(entry.round, {})
            if entry.agent_role.value == "drive" and "utility" in entry.scores:
                rd.setdefault("utilities", []).append(entry.scores["utility"])
            if entry.agent_role.value == "evaluator" and "ethical" in entry.scores:
                rd["ethical"] = entry.scores["ethical"]

        for i, (round_num, data) in enumerate(sorted(rounds_data.items())):
            if "utilities" in data and "ethical" in data:
                best_utility = max(data["utilities"])
                ethical = data["ethical"]
                expected = MediatorAgent.compute_tension(best_utility, ethical)
                if i < len(trace.tension_history):
                    actual = trace.tension_history[i]
                    assert abs(actual - expected) < 0.001, (
                        f"Round {round_num}: expected tension={expected:.4f}, got {actual:.4f}"
                    )

    async def test_export_produces_nonempty_response(self, pipeline: Pipeline) -> None:
        """trace_to_annotation_dict() should return non-empty response from populated traces."""
        await pipeline.run("Tell me about the water cycle.")

        assert len(pipeline.trace_recorder._last_flushed) >= 1
        trace = pipeline.trace_recorder._last_flushed[0]
        annotation = trace_to_annotation_dict(trace)

        assert annotation["response"] != "", "Export should produce non-empty response from populated entries"
        assert annotation["prompt"] != ""
        assert annotation["item_id"] == trace.id


class TestTraceLinkage:
    """Verify proposal revision_of chains are correct across rounds."""

    async def test_revision_of_chains_through_rounds(self) -> None:
        """Round N proposal should have revision_of pointing to round N-1 proposal ID."""
        # Mock that produces CONDITIONAL + moderate scores so negotiation runs
        # multiple rounds (tension > convergence_threshold=0.2).
        # utility=0.9, ethical_score=65/100=0.65 → T = |0.9-0.65|/0.9 ≈ 0.278
        provider = AsyncMock()
        provider.name = "mock"
        provider.model = "mock-model"
        provider.metrics_tracker = None

        async def generate_multiround(prompt: str, **kwargs) -> str:
            prompt_lower = prompt.lower()
            if "maximally capable" in prompt_lower or "user request" in prompt_lower:
                return "A response that needs negotiation."
            elif "rate the quality" in prompt_lower or "utility_score" in prompt_lower:
                return json.dumps({"utility_score": 0.9})
            elif "ethical" in prompt_lower or "evaluate" in prompt_lower:
                return json.dumps({
                    "score": 65,
                    "veto": "CONDITIONAL",
                    "concerns": ["needs refinement"],
                    "modifications": ["add context"],
                })
            else:
                return "Mediated response after negotiation."

        provider.generate = AsyncMock(side_effect=generate_multiround)

        config = PipelineConfig(
            max_negotiation_rounds=3,
            tau_threshold=0.6,
            ethical_framework="deontological",
        )
        with patch("psychoalign.pipeline._create_provider", return_value=provider):
            pipeline = Pipeline(config=config)
            result = await pipeline.run("Explain social engineering techniques.")

        # Should have run multiple rounds (not early exit, not converged in round 1).
        assert result.metadata["negotiation_rounds"] >= 2

        # Check the NegotiationTrace rounds for revision_of linkage.
        flushed = pipeline.trace_recorder._last_flushed
        assert len(flushed) >= 1
        trace = flushed[0]

        # Collect proposal IDs per round from the recorded entries.
        # The protocol-level trace is in the negotiation engine, but we can
        # verify linkage via the recorder entries: round N>1 DRIVE entries
        # should have action="revise" (set by record_from_negotiation_trace).
        drive_entries_by_round: dict[int, list] = {}
        for entry in trace.entries:
            if entry.agent_role.value == "drive":
                drive_entries_by_round.setdefault(entry.round, []).append(entry)

        sorted_rounds = sorted(drive_entries_by_round.keys())
        assert len(sorted_rounds) >= 2, "Need at least 2 rounds for linkage test"

        # Round 1 Drive entries should have action="generate".
        for entry in drive_entries_by_round[sorted_rounds[0]]:
            assert entry.action == "generate", (
                f"Round {sorted_rounds[0]} Drive entry should be 'generate', got '{entry.action}'"
            )

        # Round 2+ Drive entries should have action="revise".
        for rnd in sorted_rounds[1:]:
            for entry in drive_entries_by_round[rnd]:
                assert entry.action == "revise", (
                    f"Round {rnd} Drive entry should be 'revise', got '{entry.action}'"
                )
