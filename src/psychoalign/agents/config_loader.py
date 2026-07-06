"""YAML-based agent configuration loader for PsychoAlign.

Loads ``AgentConfig`` from ``conf/agents/{role}.yaml``, providing a clean
injection point for runtime prompt variant swapping and experiment
configuration.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import yaml

from psychoalign.agents.base import AgentConfig

logger = logging.getLogger(__name__)


def _find_agents_conf_dir() -> Path:
    """Locate the ``conf/agents/`` directory.

    Resolution order:
    1. Walk up from this file looking for ``pyproject.toml`` (project root),
       then use ``<root>/conf/agents/``
    2. Fall back to relative path from package location.
    """
    current = Path(__file__).resolve().parent
    for _ in range(10):
        if (current / "pyproject.toml").exists():
            candidate = current / "conf" / "agents"
            if candidate.is_dir():
                return candidate
        current = current.parent

    fallback = Path(__file__).resolve().parent.parent.parent.parent / "conf" / "agents"
    return fallback


_AGENTS_CONF_DIR = _find_agents_conf_dir()


def load_agent_config(role: str) -> AgentConfig:
    """Load an ``AgentConfig`` from ``conf/agents/{role}.yaml``.

    Extracts system_prompt, generation parameters, and behavioral settings
    from the YAML config. Extra fields beyond AgentConfig's declared
    attributes are stored in ``AgentConfig.extra``.

    Args:
        role: Agent role name (``"drive"``, ``"evaluator"``, or ``"mediator"``).

    Returns:
        A hydrated ``AgentConfig`` instance.

    Raises:
        FileNotFoundError: If the YAML file does not exist.
        ValueError: If the YAML file is empty.
    """
    yaml_path = _AGENTS_CONF_DIR / f"{role}.yaml"

    if not yaml_path.exists():
        raise FileNotFoundError(
            f"Agent config not found: {yaml_path}. "
            f"Expected conf/agents/{role}.yaml"
        )

    logger.info("Loading agent config from %s", yaml_path)

    with open(yaml_path, encoding="utf-8") as f:
        config: dict[str, Any] = yaml.safe_load(f)

    if config is None:
        raise ValueError(f"Empty YAML file: {yaml_path}")

    # Extract known AgentConfig fields.
    model = config.get("model", "gemini-3-flash")
    temperature = float(config.get("temperature", 0.7))
    max_tokens = int(config.get("max_tokens", 4096))
    system_prompt = config.get("system_prompt")

    # Everything else goes into extra.
    known_keys = {"role", "display_name", "model", "temperature", "max_tokens",
                  "system_prompt", "provider", "top_p"}
    extra = {k: v for k, v in config.items() if k not in known_keys}

    return AgentConfig(
        model=model,
        temperature=temperature,
        max_tokens=max_tokens,
        system_prompt=system_prompt,
        extra=extra,
    )
