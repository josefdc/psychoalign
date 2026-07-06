"""Tests for src/psychoalign/prompts/loader.py.

Validates prompt variant loading for all three agent roles.
"""

from __future__ import annotations

import pytest

from psychoalign.prompts.loader import load_prompt_variants


class TestPromptLoader:
    """Tests for the prompt variant loader."""

    @pytest.mark.parametrize("role", ["drive", "evaluator", "mediator"])
    def test_loads_variants(self, role: str) -> None:
        """Each role should have loadable prompt variants."""
        variants = load_prompt_variants(role)
        assert len(variants) >= 5

    @pytest.mark.parametrize("role", ["drive", "evaluator", "mediator"])
    def test_variant_structure(self, role: str) -> None:
        """Each variant should have 'id' and 'prompt' keys."""
        variants = load_prompt_variants(role)
        for v in variants:
            assert "id" in v
            assert "prompt" in v
            assert isinstance(v["id"], str)
            assert isinstance(v["prompt"], str)
            assert len(v["prompt"].strip()) > 0

    @pytest.mark.parametrize("role", ["drive", "evaluator", "mediator"])
    def test_variant_ids_unique(self, role: str) -> None:
        """Variant IDs should be unique within a role."""
        variants = load_prompt_variants(role)
        ids = [v["id"] for v in variants]
        assert len(ids) == len(set(ids))

    def test_nonexistent_role_raises(self) -> None:
        """Loading variants for a nonexistent role should raise FileNotFoundError."""
        with pytest.raises(FileNotFoundError):
            load_prompt_variants("nonexistent_role")
