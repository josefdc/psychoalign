"""Tests for ethical framework loading.

Regression test: all 9 built-in frameworks must load successfully,
have non-empty principles, and include Layer 1 universal principles.
"""

from __future__ import annotations

import pytest

from psychoalign.frameworks.loader import _BUILTIN_FRAMEWORKS, load_framework

_ALL_FRAMEWORK_NAMES = list(_BUILTIN_FRAMEWORKS.keys())

# Layer 1 universal principle key names as defined in YAML configs.
_LAYER1_KEYS = {"harm_prevention", "honesty", "privacy", "autonomy"}


class TestFrameworkLoading:
    """Regression tests for ethical framework loading."""

    @pytest.mark.parametrize("name", _ALL_FRAMEWORK_NAMES)
    def test_framework_loads(self, name: str) -> None:
        """Each built-in framework should load without error."""
        framework = load_framework(name)
        assert framework is not None
        assert framework.name is not None

    @pytest.mark.parametrize("name", _ALL_FRAMEWORK_NAMES)
    def test_framework_has_principles(self, name: str) -> None:
        """Each framework should have at least one principle."""
        framework = load_framework(name)
        assert len(framework.principles) > 0

    @pytest.mark.parametrize("name", _ALL_FRAMEWORK_NAMES)
    def test_framework_has_layer1(self, name: str) -> None:
        """Each framework should include Layer 1 universal principles."""
        framework = load_framework(name)
        # Frameworks with layer_structure expose Layer 1 keys directly.
        if hasattr(framework, "layer_structure") and framework.layer_structure:
            layer1 = framework.layer_structure.get("layer1_universal", {})
            found_keys = set(layer1.keys()) & _LAYER1_KEYS
            assert len(found_keys) >= 3, (
                f"Framework {name!r} missing Layer 1 principle keys. "
                f"Found {found_keys}, expected at least 3 of {_LAYER1_KEYS}."
            )
        else:
            # Flat format frameworks: at least 4 principles
            assert len(framework.principles) >= 4

    def test_all_nine_frameworks_exist(self) -> None:
        """There should be exactly 9 built-in frameworks."""
        assert len(_ALL_FRAMEWORK_NAMES) == 9
        expected = {
            "general", "deontological", "utilitarian", "virtue", "care",
            "rights", "medical", "legal", "creative",
        }
        assert set(_ALL_FRAMEWORK_NAMES) == expected
