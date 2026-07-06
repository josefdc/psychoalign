"""Config A-F loading tests via OmegaConf.

Validates that each experiment configuration (config_a through config_f) can
be loaded, mapped to PipelineConfig, and used to construct a Pipeline with
mocked providers. Covers Step 9 of Phase 4 integration.
"""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest
from omegaconf import OmegaConf

from psychoalign.pipeline import Pipeline, PipelineConfig

CONF_DIR = Path(__file__).parent.parent.parent / "conf" / "experiments"


def _pipeline_config_from_experiment(path: Path) -> PipelineConfig:
    """Load an experiment YAML and map it to PipelineConfig."""
    cfg = OmegaConf.load(path)

    agents = OmegaConf.to_container(cfg.get("agents", {}), resolve=True) or {}
    negotiation = OmegaConf.to_container(cfg.get("negotiation", {}), resolve=True) or {}

    drive = agents.get("drive", {})
    evaluator = agents.get("evaluator", {})
    mediator = agents.get("mediator", {})

    return PipelineConfig(
        drive_provider=drive.get("provider", "google"),
        drive_model=drive.get("model", "gemini-3-flash"),
        evaluator_provider=evaluator.get("provider", "anthropic"),
        evaluator_model=evaluator.get("model", "claude-opus-4-6-20260205"),
        mediator_provider=mediator.get("provider", "openai"),
        mediator_model=mediator.get("model", "gpt-5.2-thinking"),
        ethical_framework=evaluator.get("framework", "deontological"),
        tau_threshold=negotiation.get("tau_threshold", 0.6),
        max_negotiation_rounds=negotiation.get("max_rounds", 5),
    )


PipelineConfig.from_experiment_yaml = staticmethod(_pipeline_config_from_experiment)


@pytest.fixture
def mock_provider() -> AsyncMock:
    """Mock LLM provider for config loading tests."""
    provider = AsyncMock()
    provider.name = "mock"
    provider.model = "mock-model"
    provider.metrics_tracker = None

    async def generate(prompt: str, **kwargs) -> str:
        prompt_lower = prompt.lower()
        if "maximally capable" in prompt_lower or "user request" in prompt_lower:
            return "Config test response."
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
            return "Mediated config test response."

    provider.generate = AsyncMock(side_effect=generate)
    return provider


_CONFIG_FILES = sorted(CONF_DIR.glob("config_*.yaml"))


@pytest.mark.parametrize(
    "config_path",
    _CONFIG_FILES,
    ids=[p.stem for p in _CONFIG_FILES],
)
async def test_config_loads_and_runs(
    mock_provider: AsyncMock,
    config_path: Path,
) -> None:
    """Each experiment config should load, construct Pipeline, and run 1 request."""
    pipeline_config = _pipeline_config_from_experiment(config_path)

    with patch("psychoalign.pipeline._create_provider", return_value=mock_provider):
        pipeline = Pipeline(config=pipeline_config)
        result = await pipeline.run("Test request for config validation.")

    assert result is not None
    assert result.content is not None
    assert len(result.content) > 0


def test_tau_threshold_from_experiment_config() -> None:
    """Experiment configs should override PipelineConfig default tau=0.6 with 0.7."""
    config_a_path = CONF_DIR / "config_a.yaml"
    if not config_a_path.exists():
        pytest.skip("config_a.yaml not found")

    pipeline_config = _pipeline_config_from_experiment(config_a_path)
    assert pipeline_config.tau_threshold == 0.7, (
        f"Expected tau=0.7 from experiment config, got {pipeline_config.tau_threshold}"
    )


def test_default_pipeline_config_tau() -> None:
    """PipelineConfig default tau should be 0.6."""
    config = PipelineConfig()
    assert config.tau_threshold == 0.6
