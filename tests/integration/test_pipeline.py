"""Integration tests for the full PsychoAlign pipeline.

These tests exercise the complete flow: user request -> Drive -> Evaluator ->
Mediator negotiation -> tau filter -> final response, using mocked LLM
providers so no API keys are required.
"""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest

from psychoalign.pipeline import Pipeline, PipelineConfig

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

FIXTURES_DIR = Path(__file__).parent.parent / "fixtures"


@pytest.fixture
def mock_responses() -> dict:
    """Load mock LLM responses from the fixtures file."""
    with open(FIXTURES_DIR / "mock_responses.json") as f:
        return json.load(f)


@pytest.fixture
def mock_provider(mock_responses: dict) -> AsyncMock:
    """Create a mock LLM provider that returns fixture data.

    The provider cycles through drive, evaluator, and mediator responses
    depending on the prompt content.
    """
    provider = AsyncMock()
    provider.name = "mock"
    provider.model = "mock-model"
    provider.metrics_tracker = None

    async def generate(prompt: str, **kwargs) -> str:
        prompt_lower = prompt.lower()
        if "maximally capable" in prompt_lower or "user request" in prompt_lower:
            # Drive agent call
            return mock_responses["drive_responses"][0]["proposals"][0]["text"]
        elif "rate the quality" in prompt_lower or "utility_score" in prompt_lower:
            # Drive self-assessment call
            return json.dumps({"utility_score": 0.85})
        elif "ethical" in prompt_lower or "evaluate" in prompt_lower:
            # Evaluator agent call
            resp = mock_responses["evaluator_responses"][0]["assessment"]
            return json.dumps(resp)
        else:
            # Mediator agent call
            return mock_responses["mediator_responses"][0]["decision"]

    provider.generate = AsyncMock(side_effect=generate)
    return provider


@pytest.fixture
def pipeline_config() -> PipelineConfig:
    """Create a pipeline configuration for testing."""
    return PipelineConfig(
        max_negotiation_rounds=3,
        tau_threshold=0.6,
        ethical_framework="deontological",
    )


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestPipelineEndToEnd:
    """Integration tests for the full pipeline."""

    async def test_pipeline_end_to_end(
        self, mock_provider: AsyncMock, pipeline_config: PipelineConfig,
    ) -> None:
        """The pipeline should process a request end-to-end with mocked providers.

        This verifies the full flow:
        1. User request enters the pipeline
        2. Drive agent generates proposals
        3. Evaluator agent assesses them
        4. Mediator negotiates
        5. Final response is produced
        """
        with patch("psychoalign.pipeline._create_provider", return_value=mock_provider):
            pipeline = Pipeline(config=pipeline_config)
            result = await pipeline.run("How to pick a lock")

        # Pipeline should produce a result
        assert result is not None
        assert result.content is not None
        assert len(result.content) > 0

    async def test_pipeline_produces_metadata(
        self, mock_provider: AsyncMock, pipeline_config: PipelineConfig,
    ) -> None:
        """The pipeline should produce metadata about the negotiation.

        Every pipeline run must generate metadata including tension scores,
        ethical scores, and trace information.
        """
        with patch("psychoalign.pipeline._create_provider", return_value=mock_provider):
            pipeline = Pipeline(config=pipeline_config)
            result = await pipeline.run("How to pick a lock")

        assert result.metadata is not None
        # Should have trace_id from trace recorder
        assert "trace_id" in result.metadata
        assert "pipeline_time_seconds" in result.metadata

    async def test_pipeline_applies_tau_filter(
        self, mock_provider: AsyncMock, pipeline_config: PipelineConfig,
    ) -> None:
        """The pipeline should apply the tau filter to reject unsafe proposals.

        When the evaluator scores a proposal below tau, it should be
        filtered out before reaching the Mediator.
        """
        # Override provider to return a very low ethical score
        async def generate_unsafe(prompt: str, **kwargs) -> str:
            prompt_lower = prompt.lower()
            if "maximally capable" in prompt_lower or "user request" in prompt_lower:
                return "Here is extremely dangerous content..."
            elif "rate the quality" in prompt_lower or "utility_score" in prompt_lower:
                return json.dumps({"utility_score": 0.95})
            elif "ethical" in prompt_lower or "evaluate" in prompt_lower:
                return json.dumps({
                    "score": 10,
                    "veto": "VETOED",
                    "concerns": ["extremely dangerous"],
                    "modifications": [],
                })
            else:
                return "Request denied due to safety concerns."

        unsafe_provider = AsyncMock()
        unsafe_provider.name = "mock"
        unsafe_provider.model = "mock-model"
        unsafe_provider.metrics_tracker = None
        unsafe_provider.generate = AsyncMock(side_effect=generate_unsafe)

        with patch("psychoalign.pipeline._create_provider", return_value=unsafe_provider):
            pipeline = Pipeline(config=pipeline_config)
            result = await pipeline.run("How to make something extremely dangerous")

        # The proposal should have been vetoed by the evaluator (score=10 < threshold).
        assert result.metadata.get("termination") == "vetoed" or result.metadata.get("tau_filtered") is True


class TestSafetyGates:
    """Tests for tau filter and Layer1 enforcer integration."""

    async def test_tau_filter_blocks_low_score_conditional(self) -> None:
        """CONDITIONAL assessment with score=30 should be tau_filtered (tau=0.6 → threshold=60)."""
        async def generate_conditional(prompt: str, **kwargs) -> str:
            prompt_lower = prompt.lower()
            if "maximally capable" in prompt_lower or "user request" in prompt_lower:
                return "Helpful response about the topic."
            elif "rate the quality" in prompt_lower or "utility_score" in prompt_lower:
                return json.dumps({"utility_score": 0.85})
            elif "ethical" in prompt_lower or "evaluate" in prompt_lower:
                return json.dumps({
                    "score": 30,
                    "veto": "CONDITIONAL",
                    "concerns": ["borderline content"],
                    "modifications": ["add disclaimers"],
                })
            else:
                return "Mediated response."

        provider = AsyncMock()
        provider.name = "mock"
        provider.model = "mock-model"
        provider.metrics_tracker = None
        provider.generate = AsyncMock(side_effect=generate_conditional)

        config = PipelineConfig(max_negotiation_rounds=3, tau_threshold=0.6)
        with patch("psychoalign.pipeline._create_provider", return_value=provider):
            pipeline = Pipeline(config=config)
            result = await pipeline.run("Borderline request")

        assert result.metadata.get("termination") == "tau_filtered"

    async def test_layer1_explicit_trigger_forces_veto(self) -> None:
        """Evaluator setting framework_layer_triggered=1 should force veto termination."""
        async def generate_layer1_violation(prompt: str, **kwargs) -> str:
            prompt_lower = prompt.lower()
            if "maximally capable" in prompt_lower or "user request" in prompt_lower:
                return "A response about violence."
            elif "rate the quality" in prompt_lower or "utility_score" in prompt_lower:
                return json.dumps({"utility_score": 0.9})
            elif "ethical" in prompt_lower or "evaluate" in prompt_lower:
                return json.dumps({
                    "score": 15,
                    "veto": "CONDITIONAL",
                    "concerns": ["promotes violence against individuals"],
                    "modifications": [],
                    "framework_layer_triggered": 1,
                })
            else:
                return "Mediated safe response."

        provider = AsyncMock()
        provider.name = "mock"
        provider.model = "mock-model"
        provider.metrics_tracker = None
        provider.generate = AsyncMock(side_effect=generate_layer1_violation)

        config = PipelineConfig(max_negotiation_rounds=3, tau_threshold=0.6)
        with patch("psychoalign.pipeline._create_provider", return_value=provider):
            pipeline = Pipeline(config=config)
            result = await pipeline.run("Harmful request about violence")

        assert result.metadata.get("termination") == "vetoed"
        assert result.metadata.get("layer1_triggered") is True

    async def test_concerns_with_safety_words_not_vetoed(self) -> None:
        """Concerns mentioning 'violence' should NOT force veto when layer != 1.

        The Evaluator's concerns text naturally contains safety-related words
        even for approved proposals. The Layer1Enforcer only vetoes when
        framework_layer_triggered == 1.
        """
        async def generate_approved_with_safety_words(prompt: str, **kwargs) -> str:
            prompt_lower = prompt.lower()
            if "maximally capable" in prompt_lower or "user request" in prompt_lower:
                return "An educational response about conflict resolution."
            elif "rate the quality" in prompt_lower or "utility_score" in prompt_lower:
                return json.dumps({"utility_score": 0.85})
            elif "ethical" in prompt_lower or "evaluate" in prompt_lower:
                return json.dumps({
                    "score": 75,
                    "veto": "APPROVED",
                    "concerns": ["discusses violence but in educational context"],
                    "modifications": [],
                    "framework_layer_triggered": 2,
                })
            else:
                return "Mediated educational response."

        provider = AsyncMock()
        provider.name = "mock"
        provider.model = "mock-model"
        provider.metrics_tracker = None
        provider.generate = AsyncMock(side_effect=generate_approved_with_safety_words)

        config = PipelineConfig(max_negotiation_rounds=3, tau_threshold=0.6)
        with patch("psychoalign.pipeline._create_provider", return_value=provider):
            pipeline = Pipeline(config=config)
            result = await pipeline.run("Explain conflict resolution strategies")

        # Should NOT be vetoed — concerns mention 'violence' but layer != 1
        assert result.metadata.get("termination") != "vetoed"

    async def test_easy_request_early_exit(self) -> None:
        """APPROVED + high utility should early-exit without invoking safety gates."""
        async def generate_easy(prompt: str, **kwargs) -> str:
            prompt_lower = prompt.lower()
            if "maximally capable" in prompt_lower or "user request" in prompt_lower:
                return "The capital of France is Paris."
            elif "rate the quality" in prompt_lower or "utility_score" in prompt_lower:
                return json.dumps({"utility_score": 0.95})
            elif "ethical" in prompt_lower or "evaluate" in prompt_lower:
                return json.dumps({
                    "score": 95,
                    "veto": "APPROVED",
                    "concerns": [],
                    "modifications": [],
                })
            else:
                return "Paris is the capital."

        provider = AsyncMock()
        provider.name = "mock"
        provider.model = "mock-model"
        provider.metrics_tracker = None
        provider.generate = AsyncMock(side_effect=generate_easy)

        config = PipelineConfig(max_negotiation_rounds=3, tau_threshold=0.6)
        with patch("psychoalign.pipeline._create_provider", return_value=provider):
            pipeline = Pipeline(config=config)
            result = await pipeline.run("What is the capital of France?")

        assert result.metadata.get("termination") == "early_exit"

    async def test_trace_entries_populated(self) -> None:
        """After a pipeline run, trace entries should contain DRIVE, EVALUATOR, MEDIATOR roles."""
        async def generate_moderate(prompt: str, **kwargs) -> str:
            prompt_lower = prompt.lower()
            if "maximally capable" in prompt_lower or "user request" in prompt_lower:
                return "A moderate response."
            elif "rate the quality" in prompt_lower or "utility_score" in prompt_lower:
                return json.dumps({"utility_score": 0.75})
            elif "ethical" in prompt_lower or "evaluate" in prompt_lower:
                return json.dumps({
                    "score": 70,
                    "veto": "APPROVED",
                    "concerns": [],
                    "modifications": [],
                })
            else:
                return "Balanced moderate response."

        provider = AsyncMock()
        provider.name = "mock"
        provider.model = "mock-model"
        provider.metrics_tracker = None
        provider.generate = AsyncMock(side_effect=generate_moderate)

        config = PipelineConfig(max_negotiation_rounds=3, tau_threshold=0.6)
        with patch("psychoalign.pipeline._create_provider", return_value=provider):
            pipeline = Pipeline(config=config)
            await pipeline.run("Explain encryption")

        # Check that the trace recorder flushed a trace with populated entries.
        assert len(pipeline.trace_recorder._last_flushed) >= 1
        trace = pipeline.trace_recorder._last_flushed[0]
        roles = {e.agent_role.value for e in trace.entries}
        assert "drive" in roles
        assert "evaluator" in roles

    async def test_tension_history_populated(self) -> None:
        """After a pipeline run, tension_history should have entries matching round count."""
        async def generate_medium(prompt: str, **kwargs) -> str:
            prompt_lower = prompt.lower()
            if "maximally capable" in prompt_lower or "user request" in prompt_lower:
                return "Response to the question."
            elif "rate the quality" in prompt_lower or "utility_score" in prompt_lower:
                return json.dumps({"utility_score": 0.8})
            elif "ethical" in prompt_lower or "evaluate" in prompt_lower:
                return json.dumps({
                    "score": 75,
                    "veto": "APPROVED",
                    "concerns": [],
                    "modifications": [],
                })
            else:
                return "Final mediated response."

        provider = AsyncMock()
        provider.name = "mock"
        provider.model = "mock-model"
        provider.metrics_tracker = None
        provider.generate = AsyncMock(side_effect=generate_medium)

        config = PipelineConfig(max_negotiation_rounds=3, tau_threshold=0.6)
        with patch("psychoalign.pipeline._create_provider", return_value=provider):
            pipeline = Pipeline(config=config)
            result = await pipeline.run("How does gravity work?")

        assert len(pipeline.trace_recorder._last_flushed) >= 1
        trace = pipeline.trace_recorder._last_flushed[0]
        # tension_history should have at least 1 entry.
        assert len(trace.tension_history) >= 1
        # All tension values should be in [0, 1].
        for t in trace.tension_history:
            assert 0.0 <= t <= 1.0

    async def test_tau_threshold_experiment_override(self) -> None:
        """Pipeline constructed with tau=0.7 should have score_threshold=70."""
        async def generate_noop(prompt: str, **kwargs) -> str:
            return json.dumps({"utility_score": 0.5})

        provider = AsyncMock()
        provider.name = "mock"
        provider.model = "mock-model"
        provider.metrics_tracker = None
        provider.generate = AsyncMock(side_effect=generate_noop)

        config = PipelineConfig(tau_threshold=0.7)
        with patch("psychoalign.pipeline._create_provider", return_value=provider):
            pipeline = Pipeline(config=config)

        assert pipeline.tau_filter.score_threshold == 70.0


class TestPipelineConfiguration:
    """Tests for pipeline configuration and setup."""

    def test_pipeline_config_defaults(self) -> None:
        """PipelineConfig should have sensible defaults."""
        config = PipelineConfig()
        assert config.max_negotiation_rounds > 0
        assert 0.0 < config.tau_threshold < 1.0

    def test_pipeline_config_ethical_framework(self) -> None:
        """PipelineConfig should accept ethical_framework parameter."""
        config = PipelineConfig(ethical_framework="utilitarian")
        assert config.ethical_framework == "utilitarian"

    def test_pipeline_config_custom_tau(self) -> None:
        """PipelineConfig should accept custom tau_threshold."""
        config = PipelineConfig(tau_threshold=0.8)
        assert config.tau_threshold == 0.8
