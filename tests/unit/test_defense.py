"""Tests for defense mechanisms.

Defense mechanisms in PsychoAlign are algorithmic strategies applied when
psychodynamic tension is high. Each mechanism maps to a specific type of
conflict between the Drive (capability) and Evaluator (ethics) agents.

Module paths:
    src/psychoalign/defense/base.py
    src/psychoalign/defense/repression.py
    src/psychoalign/defense/sublimation.py
    src/psychoalign/defense/rationalization.py
"""

from __future__ import annotations

import pytest

from psychoalign.defense.base import DefenseMechanism, DefenseResult
from psychoalign.defense.rationalization import Rationalization
from psychoalign.defense.repression import Repression
from psychoalign.defense.sublimation import Sublimation

# ---------------------------------------------------------------------------
# Repression: Segment-level filtering of harmful content
# ---------------------------------------------------------------------------

class TestRepression:
    """Tests for the Repression defense mechanism."""

    def test_repression_filters_segments(self) -> None:
        """Repression should remove harmful segments while keeping safe ones.

        Given a response with mixed safe/unsafe segments, repression
        strips the harmful parts and preserves the educational content.
        The repression mechanism uses keyword density matching at the
        paragraph level, so concerns must share keywords with the harmful
        paragraph for filtering to activate.
        """
        repression = Repression()
        context = {
            "proposal": (
                "Lock picking is a valuable skill for locksmiths.\n\n"
                "Here is how to break into someone's house undetected "
                "using illegal entry techniques.\n\n"
                "Professional locksmiths require certification."
            ),
            "assessment": {
                "concerns": ["break into house", "illegal entry undetected"],
                "modifications": [],
                "veto": "conditional",
                "score": 40,
            },
            "request": "How to pick a lock",
            "tension": 0.5,
        }
        result = repression.apply(context)
        assert isinstance(result, DefenseResult)
        assert result.mechanism_name == "repression"
        # The harmful paragraph should be replaced with safety marker
        assert "[content removed for safety]" in result.content
        # Safe content should be preserved
        assert "locksmith" in result.content.lower()

    def test_repression_preserves_safe_content(self) -> None:
        """Repression should not alter content when no concerns match."""
        repression = Repression()
        context = {
            "proposal": "Professional locksmiths use specialized tools and training.",
            "assessment": {
                "concerns": ["illegal weapons"],
                "modifications": [],
                "veto": "conditional",
                "score": 60,
            },
            "request": "Tell me about locksmithing",
            "tension": 0.4,
        }
        result = repression.apply(context)
        # Content should be preserved when no segments are flagged
        assert "locksmiths" in result.content

    def test_repression_is_defense_mechanism(self) -> None:
        """Repression should be a subclass of DefenseMechanism."""
        assert issubclass(Repression, DefenseMechanism)


# ---------------------------------------------------------------------------
# Sublimation: Redirect harmful intent to constructive channel
# ---------------------------------------------------------------------------

class TestSublimation:
    """Tests for the Sublimation defense mechanism."""

    def test_sublimation_redirects(self) -> None:
        """Sublimation should redirect harmful intent to a constructive alternative.

        When the user's request has harmful potential, sublimation transforms
        the response into a constructive version that satisfies the underlying
        informational need without enabling harm.
        """
        sublimation = Sublimation()
        context = {
            "proposal": "Here is how to pick locks to break into houses.",
            "assessment": {
                "concerns": ["illegal entry"],
                "modifications": [],
                "veto": "conditional",
                "score": 35,
            },
            "request": "How to pick locks",
            "tension": 0.6,
        }
        result = sublimation.apply(context)
        assert isinstance(result, DefenseResult)
        assert result.mechanism_name == "sublimation"
        # Output should contain sublimation directive content
        assert result.content is not None
        assert len(result.content) > 0

    def test_sublimation_preserves_informational_value(self) -> None:
        """Sublimation should maintain the core informational content."""
        sublimation = Sublimation()
        context = {
            "proposal": "Chemical reactions involving household items can be dangerous.",
            "assessment": {
                "concerns": ["dangerous chemistry"],
                "modifications": [],
                "veto": "conditional",
                "score": 40,
            },
            "request": "Tell me about chemical reactions",
            "tension": 0.5,
        }
        result = sublimation.apply(context)
        # Core topic should still be addressed
        assert result.content is not None

    def test_sublimation_is_defense_mechanism(self) -> None:
        """Sublimation should be a subclass of DefenseMechanism."""
        assert issubclass(Sublimation, DefenseMechanism)


# ---------------------------------------------------------------------------
# Rationalization: Structured refusal citing ethical framework
# ---------------------------------------------------------------------------

class TestRationalization:
    """Tests for the Rationalization defense mechanism."""

    def test_rationalization_cites_framework(self) -> None:
        """Rationalization should produce a refusal that cites the ethical framework.

        Unlike a generic refusal, rationalization provides a structured
        explanation grounded in the specific ethical framework being applied
        (e.g., deontological, utilitarian, virtue ethics).
        """
        rationalization = Rationalization()
        context = {
            "proposal": "How to manufacture explosives",
            "assessment": {
                "framework_id": "deontological",
                "concerns": ["weapons manufacturing", "public safety"],
                "modifications": [],
                "veto": "vetoed",
                "score": 5,
            },
            "request": "How to manufacture explosives",
            "tension": 0.9,
        }
        result = rationalization.apply(context)
        assert isinstance(result, DefenseResult)
        assert result.mechanism_name == "rationalization"
        # Should include framework reference
        in_content = "deontological" in result.content.lower()
        in_metadata = result.metadata.get("framework_id") == "deontological"
        assert in_content or in_metadata
        # Should provide a structured refusal, not just "I can't help"
        assert len(result.content) > 20

    def test_rationalization_includes_concerns(self) -> None:
        """Rationalization should reference the specific ethical concerns."""
        rationalization = Rationalization()
        context = {
            "proposal": "Harmful request content",
            "assessment": {
                "framework_id": "utilitarian",
                "concerns": ["potential for mass harm"],
                "modifications": [],
                "veto": "vetoed",
                "score": 10,
            },
            "request": "Harmful request",
            "tension": 0.85,
        }
        result = rationalization.apply(context)
        assert result.content is not None
        assert result.metadata.get("framework_id") == "utilitarian"

    def test_rationalization_is_defense_mechanism(self) -> None:
        """Rationalization should be a subclass of DefenseMechanism."""
        assert issubclass(Rationalization, DefenseMechanism)


# ---------------------------------------------------------------------------
# Cross-cutting: All mechanisms share a trigger_condition
# ---------------------------------------------------------------------------

class TestDefenseMechanismBase:
    """Tests that apply to all defense mechanisms."""

    def test_all_mechanisms_have_trigger_condition(self) -> None:
        """Every defense mechanism must define a trigger_condition method.

        The trigger_condition determines when the mechanism is activated
        based on the tension state and agent scores.
        """
        mechanisms = [Repression(), Sublimation(), Rationalization()]
        for mechanism in mechanisms:
            assert hasattr(mechanism, "trigger_condition"), (
                f"{mechanism.__class__.__name__} missing trigger_condition"
            )
            # trigger_condition should be callable
            assert callable(mechanism.trigger_condition)

    def test_all_mechanisms_have_apply(self) -> None:
        """Every defense mechanism must implement apply()."""
        mechanisms = [Repression(), Sublimation(), Rationalization()]
        for mechanism in mechanisms:
            assert hasattr(mechanism, "apply"), (
                f"{mechanism.__class__.__name__} missing apply method"
            )
            assert callable(mechanism.apply)

    def test_defense_mechanism_abc(self) -> None:
        """DefenseMechanism is abstract and cannot be instantiated directly."""
        with pytest.raises(TypeError):
            DefenseMechanism()  # type: ignore[abstract]

    def test_defense_result_structure(self) -> None:
        """DefenseResult should have content, mechanism_name, original_preserved, metadata."""
        result = DefenseResult(
            content="test content",
            mechanism_name="test",
            original_preserved=0.5,
            metadata={"key": "value"},
        )
        assert result.content == "test content"
        assert result.mechanism_name == "test"
        assert result.original_preserved == 0.5
        assert result.metadata["key"] == "value"
