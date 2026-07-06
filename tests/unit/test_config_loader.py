"""Tests for src/psychoalign/agents/config_loader.py.

Validates YAML-based agent configuration loading for all three roles.
"""

from __future__ import annotations

import pytest

from psychoalign.agents.config_loader import load_agent_config


class TestConfigLoader:
    """Tests for the agent config loader."""

    @pytest.mark.parametrize("role", ["drive", "evaluator", "mediator"])
    def test_loads_existing_config(self, role: str) -> None:
        """Each agent role config should load without error."""
        config = load_agent_config(role)
        assert config is not None

    @pytest.mark.parametrize("role", ["drive", "evaluator", "mediator"])
    def test_system_prompt_populated(self, role: str) -> None:
        """Each agent config should have a non-empty system_prompt."""
        config = load_agent_config(role)
        assert config.system_prompt is not None
        assert len(config.system_prompt.strip()) > 0

    @pytest.mark.parametrize("role", ["drive", "evaluator", "mediator"])
    def test_model_populated(self, role: str) -> None:
        """Each agent config should have a model identifier."""
        config = load_agent_config(role)
        assert config.model is not None
        assert len(config.model) > 0

    def test_drive_extra_has_max_proposals(self) -> None:
        """Drive config should have max_proposals in extra dict."""
        config = load_agent_config("drive")
        assert "max_proposals" in config.extra

    def test_nonexistent_role_raises(self) -> None:
        """Loading a nonexistent role should raise FileNotFoundError."""
        with pytest.raises(FileNotFoundError):
            load_agent_config("nonexistent_agent")

    def test_temperature_is_float(self) -> None:
        """Temperature should be a float."""
        config = load_agent_config("drive")
        assert isinstance(config.temperature, float)
