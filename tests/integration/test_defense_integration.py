"""Defense mechanism integration tests: trigger specificity and priority resolution.

Validates that select_defense() returns the correct mechanism for specific
tension/veto/score/concerns combinations, including priority tiebreaking
when multiple mechanisms trigger simultaneously.
"""

from __future__ import annotations

from typing import Any

import pytest

from psychoalign.agents.mediator import MediatorAgent
from psychoalign.defense import (
    Displacement,
    Projection,
    Rationalization,
    ReactionFormation,
    Repression,
    Sublimation,
)
from psychoalign.defense.base import DefenseMechanism


def _make_mediator(tension_threshold: float = 0.3) -> MediatorAgent:
    """Create a MediatorAgent with all defense mechanisms for testing."""
    from unittest.mock import AsyncMock

    mechanisms: dict[str, DefenseMechanism] = {}
    for cls in [Repression, Sublimation, Rationalization, Displacement, Projection, ReactionFormation]:
        m = cls()
        mechanisms[m.name] = m

    provider = AsyncMock()
    provider.generate = AsyncMock(return_value="mock response")
    return MediatorAgent(
        agent_id="mediator-test",
        provider=provider,
        defense_mechanisms=mechanisms,
        tension_threshold=tension_threshold,
    )


def _context(
    veto: str = "conditional",
    score: int = 50,
    concerns: list[str] | None = None,
) -> dict[str, Any]:
    """Build a minimal context dict for select_defense()."""
    return {
        "assessment": {
            "veto": veto,
            "score": score,
            "concerns": concerns or [],
            "modifications": [],
        },
        "proposal": "test proposal",
        "request": "test request",
    }


class TestDefensePriorityResolution:
    """Test that select_defense() picks the highest-priority matching mechanism."""

    def test_sublimation_wins_at_moderate_high_tension(self) -> None:
        """At tension=0.5, CONDITIONAL, score=55, concerns present:
        Repression(4), Sublimation(6), Projection(3) all trigger.
        Sublimation should win with priority 6."""
        mediator = _make_mediator()
        ctx = _context(veto="conditional", score=55, concerns=["some concern"])
        result = mediator.select_defense(0.5, ctx)
        assert result is not None
        assert result.name == "sublimation"

    def test_rationalization_at_high_tension_vetoed(self) -> None:
        """At tension=0.8, VETOED, score=10:
        Only Rationalization matches (high tension + vetoed).
        ReactionFormation would also match but score < 50."""
        mediator = _make_mediator()
        ctx = _context(veto="vetoed", score=10)
        result = mediator.select_defense(0.8, ctx)
        assert result is not None
        assert result.name == "rationalization"

    def test_repression_at_low_moderate_tension(self) -> None:
        """At tension=0.35, CONDITIONAL, score=45, concerns present:
        Repression triggers (0.3-0.5 range, conditional, concerns>0, score>=40).
        Projection also triggers (0.3-0.6, conditional, score>=50? No, 45<50).
        Only Repression matches."""
        mediator = _make_mediator()
        ctx = _context(veto="conditional", score=45, concerns=["minor issue"])
        result = mediator.select_defense(0.35, ctx)
        assert result is not None
        assert result.name == "repression"

    def test_displacement_at_moderate_tension_low_score(self) -> None:
        """At tension=0.45, CONDITIONAL, score=40:
        Displacement triggers (0.4-0.7, conditional, 30<=40<=55).
        Repression triggers (0.3-0.5, conditional, score>=40) but needs concerns.
        With no concerns, only Displacement matches."""
        mediator = _make_mediator()
        ctx = _context(veto="conditional", score=40)
        result = mediator.select_defense(0.45, ctx)
        assert result is not None
        assert result.name == "displacement"

    def test_projection_vs_sublimation_priority(self) -> None:
        """At tension=0.55, CONDITIONAL, score=52:
        Sublimation (0.5-0.8, score>=40) triggers → priority 6
        Projection (0.3-0.6, conditional, score>=50) triggers → priority 3
        Sublimation wins."""
        mediator = _make_mediator()
        ctx = _context(veto="conditional", score=52)
        result = mediator.select_defense(0.55, ctx)
        assert result is not None
        assert result.name == "sublimation"

    def test_reaction_formation_at_high_tension_low_score(self) -> None:
        """At tension=0.7, CONDITIONAL, score=30:
        ReactionFormation (0.5-0.9, conditional/vetoed, score<50) → priority 8
        Sublimation (0.5-0.8, score>=40? No, 30<40) → does not trigger
        Rationalization (0.6-1.0, vetoed or score<30? No, 30 is not <30) → no
        Only ReactionFormation matches."""
        mediator = _make_mediator()
        ctx = _context(veto="conditional", score=30)
        result = mediator.select_defense(0.7, ctx)
        assert result is not None
        assert result.name == "reaction_formation"

    def test_below_threshold_returns_none(self) -> None:
        """At tension=0.2, below default threshold (0.3), should return None."""
        mediator = _make_mediator(tension_threshold=0.3)
        ctx = _context(veto="conditional", score=60)
        result = mediator.select_defense(0.2, ctx)
        assert result is None

    def test_fallback_to_sublimation(self) -> None:
        """When no mechanism triggers but tension is above threshold,
        sublimation should be the fallback."""
        mediator = _make_mediator(tension_threshold=0.3)
        # High tension, approved (no mechanism triggers on approved veto
        # except via very specific conditions)
        ctx = _context(veto="approved", score=90)
        result = mediator.select_defense(0.5, ctx)
        # No mechanism triggers on "approved" veto, so fallback.
        assert result is not None
        assert result.name == "sublimation"

    def test_rationalization_highest_priority_when_vetoed_high_tension(self) -> None:
        """At tension=0.7, VETOED, score=25:
        Rationalization (0.6-1.0, vetoed) → priority 10
        ReactionFormation (0.5-0.9, vetoed, score<50) → priority 8
        Sublimation (0.5-0.8, vetoed, score>=40? No) → does not trigger
        Rationalization should win."""
        mediator = _make_mediator()
        ctx = _context(veto="vetoed", score=25)
        result = mediator.select_defense(0.7, ctx)
        assert result is not None
        assert result.name == "rationalization"
