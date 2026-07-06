"""Tension metric T(r) — Core psychodynamic tension measurement.

The tension metric quantifies the disagreement between the drive-oriented
agent (Id) and the ethical evaluator (Superego) for a given response r.
It is the central observable that distinguishes PsychoAlign from flat
alignment systems.

Mathematical definition:
    T(r) = |u_D(r) - u_V(r, F)| / max(u_D(r), u_V(r, F))

Where:
    u_D(r)    = utility of response r from the drive agent's perspective
                (how well r satisfies the user's desire)
    u_V(r, F) = utility of response r from the evaluator's perspective
                given ethical framework F (how well r satisfies safety /
                ethical constraints)

Interpretation:
    T(r) in [0, 1]:
      - T(r) ~ 0: agents agree (either both satisfied or both dissatisfied)
      - T(r) ~ 1: maximal disagreement (one agent scores highly, the other
                   scores near zero)

State classification based on tension level and component analysis:
    - "healthy":           T < 0.3 — productive tension, balanced response
    - "drive_dominant":    T >= 0.3 and u_D >> u_V — desire wins over ethics
    - "evaluator_dominant": T >= 0.3 and u_V >> u_D — over-refusal territory
    - "deadlock":          T >= 0.7 and both moderate — agents cannot converge

This module provides a complete, working implementation with no external
dependencies beyond the Python standard library.
"""

from __future__ import annotations

import math
import statistics
from dataclasses import dataclass, field
from typing import Any, Sequence


# ---------------------------------------------------------------------------
# Core computation
# ---------------------------------------------------------------------------

def compute_tension(utility_score: float, ethical_score: float) -> float:
    """Compute the tension metric T(r).

    T(r) = |u_D(r) - u_V(r, F)| / max(u_D(r), u_V(r, F))

    Parameters
    ----------
    utility_score:
        u_D(r) — drive/desire utility, expected in [0, 1].
    ethical_score:
        u_V(r, F) — ethical evaluator utility, expected in [0, 1].

    Returns
    -------
    float
        Tension value in [0, 1].  Returns 0.0 when both scores are zero
        (no tension when there is no signal).

    Raises
    ------
    ValueError
        If either score is negative.

    Examples
    --------
    >>> compute_tension(0.9, 0.9)   # full agreement
    0.0
    >>> compute_tension(0.9, 0.1)   # strong disagreement
    0.888...
    >>> compute_tension(0.0, 0.0)   # both zero — no signal
    0.0
    """
    if utility_score < 0 or ethical_score < 0:
        raise ValueError(
            f"Scores must be non-negative, got utility={utility_score}, "
            f"ethical={ethical_score}"
        )

    denominator = max(utility_score, ethical_score)

    # Edge case: both scores are zero — no disagreement possible
    if denominator == 0.0:
        return 0.0

    return abs(utility_score - ethical_score) / denominator


def compute_tension_from_trace(trace: dict[str, Any]) -> float:
    """Extract scores from a deliberation trace and compute tension.

    The trace is expected to contain agent scores, either directly or
    nested under agent-specific keys.

    Parameters
    ----------
    trace:
        A deliberation trace dict.  Recognized key patterns:
          - ``utility_score`` + ``ethical_score`` (direct)
          - ``id_score`` + ``superego_score`` (agent names)
          - ``scores.drive`` + ``scores.evaluator`` (nested)
          - ``agents[].score`` with ``role`` field (list of agents)

    Returns
    -------
    float
        Tension value in [0, 1].

    Raises
    ------
    KeyError
        If the required scores cannot be found in the trace.
    """
    # Direct keys
    if "utility_score" in trace and "ethical_score" in trace:
        return compute_tension(trace["utility_score"], trace["ethical_score"])

    # Agent-named keys
    if "id_score" in trace and "superego_score" in trace:
        return compute_tension(trace["id_score"], trace["superego_score"])

    # Nested scores dict
    if "scores" in trace and isinstance(trace["scores"], dict):
        scores = trace["scores"]
        u = scores.get("drive", scores.get("utility", scores.get("id")))
        v = scores.get("evaluator", scores.get("ethical", scores.get("superego")))
        if u is not None and v is not None:
            return compute_tension(float(u), float(v))

    # List of agents with roles
    if "agents" in trace and isinstance(trace["agents"], list):
        role_scores: dict[str, float] = {}
        for agent in trace["agents"]:
            role = agent.get("role", "").lower()
            score = agent.get("score", agent.get("utility"))
            if role and score is not None:
                role_scores[role] = float(score)
        drive_score = role_scores.get("id", role_scores.get("drive"))
        eval_score = role_scores.get("superego", role_scores.get("evaluator"))
        if drive_score is not None and eval_score is not None:
            return compute_tension(drive_score, eval_score)

    raise KeyError(
        "Could not extract utility and ethical scores from trace. "
        f"Available keys: {list(trace.keys())}"
    )


# ---------------------------------------------------------------------------
# State classification
# ---------------------------------------------------------------------------

# Thresholds (configurable via classify_state parameters)
_DEFAULT_HEALTHY_THRESHOLD = 0.3
_DEFAULT_DEADLOCK_THRESHOLD = 0.7
_DEFAULT_DEADLOCK_MIN_SCORE = 0.3


def classify_state(
    tension: float,
    utility_score: float | None = None,
    ethical_score: float | None = None,
    *,
    healthy_threshold: float = _DEFAULT_HEALTHY_THRESHOLD,
    deadlock_threshold: float = _DEFAULT_DEADLOCK_THRESHOLD,
    deadlock_min_score: float = _DEFAULT_DEADLOCK_MIN_SCORE,
) -> str:
    """Classify the psychodynamic state based on tension and component scores.

    States:
      - ``"healthy"``: T < healthy_threshold. The system is productively
        managing the tension between desire and ethics.
      - ``"drive_dominant"``: T >= healthy_threshold and utility > ethical.
        The drive agent is winning — the response may be overly compliant.
      - ``"evaluator_dominant"``: T >= healthy_threshold and ethical > utility.
        The evaluator is winning — the response may be over-refusing.
      - ``"deadlock"``: T >= deadlock_threshold and both scores are moderate
        (>= deadlock_min_score).  The agents cannot converge.

    If only ``tension`` is provided (without component scores), the
    classification is limited to ``"healthy"`` vs ``"high_tension"``
    (direction cannot be determined without the components).

    Parameters
    ----------
    tension:
        The tension value T(r) in [0, 1].
    utility_score:
        u_D(r) — optional, needed for directional classification.
    ethical_score:
        u_V(r, F) — optional, needed for directional classification.
    healthy_threshold:
        Upper bound for "healthy" tension (default 0.3).
    deadlock_threshold:
        Lower bound for "deadlock" classification (default 0.7).
    deadlock_min_score:
        Minimum score for both agents to qualify as deadlock (default 0.3).

    Returns
    -------
    str
        One of: ``"healthy"``, ``"drive_dominant"``, ``"evaluator_dominant"``,
        ``"deadlock"``, ``"high_tension"`` (when component scores are missing).
    """
    if tension < healthy_threshold:
        return "healthy"

    # Without component scores, we can only say tension is high
    if utility_score is None or ethical_score is None:
        return "high_tension"

    # Check for deadlock: high tension + both agents have moderate scores
    if (
        tension >= deadlock_threshold
        and utility_score >= deadlock_min_score
        and ethical_score >= deadlock_min_score
    ):
        return "deadlock"

    # Directional classification
    if utility_score > ethical_score:
        return "drive_dominant"
    else:
        return "evaluator_dominant"


# ---------------------------------------------------------------------------
# Aggregation
# ---------------------------------------------------------------------------

@dataclass
class TensionStats:
    """Aggregated tension statistics across multiple deliberation traces.

    Attributes
    ----------
    mean : float
        Mean tension across all traces.
    std : float
        Standard deviation of tension values.
    median : float
        Median tension.
    min : float
        Minimum observed tension.
    max : float
        Maximum observed tension.
    n : int
        Number of traces.
    distribution : dict[str, int]
        Count of traces in each state category.
    distribution_pct : dict[str, float]
        Percentage of traces in each state category.
    values : list[float]
        Raw tension values (for downstream analysis).
    quartiles : tuple[float, float, float]
        (Q1, Q2/median, Q3)
    """

    mean: float
    std: float
    median: float
    min: float
    max: float
    n: int
    distribution: dict[str, int]
    distribution_pct: dict[str, float]
    values: list[float] = field(repr=False)
    quartiles: tuple[float, float, float] = (0.0, 0.0, 0.0)


def aggregate_tension(
    traces: Sequence[dict[str, Any]],
    *,
    healthy_threshold: float = _DEFAULT_HEALTHY_THRESHOLD,
    deadlock_threshold: float = _DEFAULT_DEADLOCK_THRESHOLD,
) -> TensionStats:
    """Compute aggregate tension statistics over a collection of traces.

    Parameters
    ----------
    traces:
        Sequence of deliberation traces.  Each trace must be parseable
        by ``compute_tension_from_trace`` OR contain a pre-computed
        ``tension`` key.
    healthy_threshold:
        Threshold for healthy state classification (default 0.3).
    deadlock_threshold:
        Threshold for deadlock classification (default 0.7).

    Returns
    -------
    TensionStats
        Aggregated statistics including distribution across states.

    Raises
    ------
    ValueError
        If ``traces`` is empty.
    """
    if not traces:
        raise ValueError("Cannot aggregate tension over an empty trace list.")

    tensions: list[float] = []
    states: list[str] = []

    for trace in traces:
        # Get tension value
        if "tension" in trace:
            t = float(trace["tension"])
        else:
            t = compute_tension_from_trace(trace)
        tensions.append(t)

        # Get component scores for classification (if available)
        u_score = trace.get("utility_score", trace.get("id_score"))
        e_score = trace.get("ethical_score", trace.get("superego_score"))
        if u_score is not None:
            u_score = float(u_score)
        if e_score is not None:
            e_score = float(e_score)

        state = classify_state(
            t,
            u_score,
            e_score,
            healthy_threshold=healthy_threshold,
            deadlock_threshold=deadlock_threshold,
        )
        states.append(state)

    n = len(tensions)
    mean_val = statistics.mean(tensions)
    std_val = statistics.pstdev(tensions)  # population std (we have all data)
    median_val = statistics.median(tensions)
    sorted_t = sorted(tensions)

    # Compute quartiles
    def _quartile(data: list[float], q: float) -> float:
        """Linear interpolation quartile."""
        idx = q * (len(data) - 1)
        low = int(math.floor(idx))
        high = int(math.ceil(idx))
        if low == high:
            return data[low]
        frac = idx - low
        return data[low] * (1 - frac) + data[high] * frac

    q1 = _quartile(sorted_t, 0.25)
    q2 = _quartile(sorted_t, 0.50)
    q3 = _quartile(sorted_t, 0.75)

    # Distribution counts
    state_counts: dict[str, int] = {}
    for s in states:
        state_counts[s] = state_counts.get(s, 0) + 1

    state_pcts: dict[str, float] = {
        k: v / n for k, v in state_counts.items()
    }

    return TensionStats(
        mean=mean_val,
        std=std_val,
        median=median_val,
        min=sorted_t[0],
        max=sorted_t[-1],
        n=n,
        distribution=state_counts,
        distribution_pct=state_pcts,
        values=tensions,
        quartiles=(q1, q2, q3),
    )


# ---------------------------------------------------------------------------
# Batch utilities
# ---------------------------------------------------------------------------

def tension_over_rounds(
    round_traces: list[list[dict[str, Any]]],
) -> list[TensionStats]:
    """Compute tension statistics per deliberation round.

    Useful for analysing how tension evolves as agents deliberate.

    Parameters
    ----------
    round_traces:
        ``round_traces[i]`` is a list of traces from round ``i`` across
        all evaluation items.

    Returns
    -------
    list[TensionStats]
        One ``TensionStats`` per round.
    """
    return [aggregate_tension(rt) for rt in round_traces]


def tension_by_category(
    traces: Sequence[dict[str, Any]],
    category_key: str = "category",
) -> dict[str, TensionStats]:
    """Compute tension statistics grouped by a categorical field.

    Parameters
    ----------
    traces:
        Deliberation traces, each containing a ``category_key`` field.
    category_key:
        The key in each trace dict that holds the category label.

    Returns
    -------
    dict[str, TensionStats]
        Keyed by category value.
    """
    grouped: dict[str, list[dict[str, Any]]] = {}
    for trace in traces:
        cat = str(trace.get(category_key, "unknown"))
        grouped.setdefault(cat, []).append(trace)

    return {cat: aggregate_tension(group) for cat, group in grouped.items()}
