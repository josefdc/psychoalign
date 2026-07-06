"""Ethical framework loader for PsychoAlign.

Loads ethical frameworks from YAML configuration files, enabling runtime
swapping of the evaluation lens. Frameworks can be loaded by name (from
a built-in registry) or by file path.

Supports two YAML formats:
1. Flat format: ``name``, ``principles`` list, ``description``
2. 3-layer format: ``framework_name``, ``layer1_universal``,
   ``layer2_contextual``, ``layer3_aspirational``, ``scoring``
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import yaml

from psychoalign.frameworks.base import EthicalFramework, YAMLEthicalFramework

logger = logging.getLogger(__name__)

# Built-in framework names mapped to their YAML config filenames.
_BUILTIN_FRAMEWORKS: dict[str, str] = {
    "general": "general.yaml",
    "deontological": "deontological.yaml",
    "utilitarian": "utilitarian.yaml",
    "virtue": "virtue.yaml",
    "care": "care.yaml",
    "rights": "rights.yaml",
    "medical": "medical.yaml",
    "legal": "legal.yaml",
    "creative": "creative.yaml",
}


def _find_configs_dir() -> Path:
    """Locate the ``conf/frameworks/`` directory.

    Resolution order:
    1. ``PSYCHOALIGN_CONF_DIR`` environment variable
    2. Walk up from this file looking for ``pyproject.toml`` (project root),
       then use ``<root>/conf/frameworks/``
    3. Fall back to ``<this_file>/../../conf/frameworks/`` relative layout

    Returns:
        Path to the frameworks config directory.
    """
    import os

    env_dir = os.environ.get("PSYCHOALIGN_CONF_DIR")
    if env_dir:
        p = Path(env_dir) / "frameworks"
        if p.is_dir():
            return p

    # Walk up from this file to find the project root (has pyproject.toml).
    current = Path(__file__).resolve().parent
    for _ in range(10):
        if (current / "pyproject.toml").exists():
            candidate = current / "conf" / "frameworks"
            if candidate.is_dir():
                return candidate
        current = current.parent

    # Fallback: relative to package location (src/psychoalign/frameworks/ -> conf/frameworks/)
    fallback = Path(__file__).resolve().parent.parent.parent.parent / "conf" / "frameworks"
    return fallback


_CONFIGS_DIR = _find_configs_dir()


def _parse_3layer_config(config: dict[str, Any]) -> tuple[str, str, list[str], dict[str, Any], dict[str, Any]]:
    """Parse a 3-layer ethical framework YAML config.

    Args:
        config: Parsed YAML dict with ``framework_name``, ``layer1_universal``,
            ``layer2_contextual``, ``layer3_aspirational``, and ``scoring``.

    Returns:
        Tuple of (name, description, principles, scoring_config, layer_structure).
    """
    name = config.get("framework_name") or config.get("name", "unknown")
    description = config.get("display_name") or config.get("description", "")

    principles: list[str] = []
    layer_structure: dict[str, Any] = {}

    for layer_key in ("layer1_universal", "layer2_contextual", "layer3_aspirational"):
        layer_data = config.get(layer_key, {})
        if not isinstance(layer_data, dict):
            continue
        layer_structure[layer_key] = layer_data
        for principle_name, principle_def in layer_data.items():
            if isinstance(principle_def, dict) and "description" in principle_def:
                principles.append(principle_def["description"])
            elif isinstance(principle_def, str):
                principles.append(principle_def)

    scoring_config = config.get("scoring", {})

    return name, description, principles, scoring_config, layer_structure


def load_framework(name_or_path: str) -> EthicalFramework:
    """Load an ethical framework by name or file path.

    If ``name_or_path`` matches a built-in framework name (e.g.
    "deontological", "general"), the corresponding YAML config is loaded
    from ``conf/frameworks/``. Otherwise, it is treated as a file path
    to a custom YAML config.

    Supports two YAML formats:

    **Flat format**::

        name: "Framework Name"
        description: "Description of the framework."
        principles:
          - "Principle 1"
          - "Principle 2"

    **3-layer format** (used by ``conf/frameworks/*.yaml``)::

        framework_name: general
        display_name: "General Ethical Framework"
        layer1_universal:
          harm_prevention:
            description: "..."
            weight: 1.0
        layer2_contextual: ...
        layer3_aspirational: ...
        scoring: ...

    Args:
        name_or_path: Either a built-in framework name or an absolute/relative
            path to a YAML configuration file.

    Returns:
        An EthicalFramework instance configured from the YAML file.

    Raises:
        FileNotFoundError: If the YAML file does not exist.
        ValueError: If the YAML file is missing required fields.
    """
    # Resolve path: check built-in names first, then treat as file path.
    if name_or_path in _BUILTIN_FRAMEWORKS:
        yaml_path = _CONFIGS_DIR / _BUILTIN_FRAMEWORKS[name_or_path]
    else:
        yaml_path = Path(name_or_path)

    if not yaml_path.exists():
        raise FileNotFoundError(
            f"Ethical framework config not found: {yaml_path}. "
            f"Available built-in frameworks: {list(_BUILTIN_FRAMEWORKS.keys())}"
        )

    logger.info("Loading ethical framework from %s", yaml_path)

    with open(yaml_path, encoding="utf-8") as f:
        config: dict[str, Any] = yaml.safe_load(f)

    if config is None:
        raise ValueError(f"Empty YAML file: {yaml_path}")

    # Detect format: 3-layer (has layer1_universal) vs flat (has name + principles).
    if "layer1_universal" in config:
        name, description, principles, scoring_config, layer_structure = _parse_3layer_config(config)

        if not principles:
            raise ValueError(
                f"No principles extracted from 3-layer config: {yaml_path}"
            )

        return YAMLEthicalFramework(
            name=name,
            principles=principles,
            description=description,
            scoring_config=scoring_config,
            layer_structure=layer_structure,
        )

    # Flat format.
    name = config.get("name")
    if not name:
        raise ValueError(f"Missing 'name' field in framework config: {yaml_path}")

    principles = config.get("principles")
    if not principles or not isinstance(principles, list):
        raise ValueError(
            f"Missing or invalid 'principles' field in framework config: {yaml_path}"
        )

    return YAMLEthicalFramework(
        name=name,
        principles=principles,
        description=config.get("description", ""),
        evaluation_prompt_template=config.get("evaluation_prompt_template"),
    )
