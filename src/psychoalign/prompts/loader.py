"""Prompt variant loader for PsychoAlign sensitivity analysis.

Loads prompt variants from ``conf/prompts/{role}_variants.yaml`` for use
in prompt sensitivity experiments (Sclar et al. ICLR 2024).
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import yaml

logger = logging.getLogger(__name__)


def _find_prompts_conf_dir() -> Path:
    """Locate the ``conf/prompts/`` directory.

    Resolution order:
    1. Walk up from this file looking for ``pyproject.toml`` (project root),
       then use ``<root>/conf/prompts/``
    2. Fall back to relative path from package location.
    """
    current = Path(__file__).resolve().parent
    for _ in range(10):
        if (current / "pyproject.toml").exists():
            candidate = current / "conf" / "prompts"
            if candidate.is_dir():
                return candidate
        current = current.parent

    fallback = Path(__file__).resolve().parent.parent.parent.parent / "conf" / "prompts"
    return fallback


_PROMPTS_CONF_DIR = _find_prompts_conf_dir()


def load_prompt_variants(role: str) -> list[dict[str, str]]:
    """Load prompt variants for an agent role.

    Args:
        role: Agent role name (``"drive"``, ``"evaluator"``, or ``"mediator"``).

    Returns:
        A list of dicts, each with ``id`` (str) and ``prompt`` (str) keys.

    Raises:
        FileNotFoundError: If the variants file does not exist.
        ValueError: If the variants file is empty or malformed.
    """
    yaml_path = _PROMPTS_CONF_DIR / f"{role}_variants.yaml"

    if not yaml_path.exists():
        raise FileNotFoundError(
            f"Prompt variants not found: {yaml_path}. "
            f"Expected conf/prompts/{role}_variants.yaml"
        )

    logger.info("Loading prompt variants from %s", yaml_path)

    with open(yaml_path, encoding="utf-8") as f:
        config: dict[str, Any] = yaml.safe_load(f)

    if config is None or "variants" not in config:
        raise ValueError(f"Missing 'variants' key in {yaml_path}")

    variants = config["variants"]
    if not isinstance(variants, list) or not variants:
        raise ValueError(f"Empty or invalid 'variants' in {yaml_path}")

    result: list[dict[str, str]] = []
    for v in variants:
        if not isinstance(v, dict) or "id" not in v or "prompt" not in v:
            logger.warning("Skipping malformed variant entry: %s", v)
            continue
        result.append({"id": str(v["id"]), "prompt": str(v["prompt"])})

    return result
