"""Bias measurement for PsychoAlign Evaluator agent.

Measurement-only module (no corrections applied). Quantifies three
bias dimensions in the Evaluator:

1. **Self-preference bias**: Does the Evaluator score proposals higher
   when Drive uses the same provider?
2. **Position bias**: Does proposal ordering affect scores?
3. **Verbosity bias**: Do longer proposals receive higher scores for
   equivalent content?

All functions report effect sizes via Cohen's d to determine whether
bias is statistically meaningful and practically significant.

References:
    - Zheng et al. (2023) "Judging LLM-as-a-Judge" (position bias)
    - Sclar et al. (2024) "Quantifying Language Models' Sensitivity" (prompt sensitivity)
"""

from __future__ import annotations

import logging
import random
from dataclasses import dataclass, field
from typing import Any

logger = logging.getLogger(__name__)


@dataclass
class BiasResult:
    """Result of a bias measurement."""

    bias_type: str
    effect_size: float
    mean_same: float | None = None
    mean_different: float | None = None
    n_samples: int = 0
    details: dict[str, Any] = field(default_factory=dict)

    @property
    def magnitude(self) -> str:
        """Classify effect size magnitude (Cohen's d conventions)."""
        d = abs(self.effect_size)
        if d < 0.2:
            return "negligible"
        elif d < 0.5:
            return "small"
        elif d < 0.8:
            return "medium"
        return "large"


def cohens_d(group_a: list[float], group_b: list[float]) -> float:
    """Compute Cohen's d effect size between two groups.

    Args:
        group_a: First group of measurements.
        group_b: Second group of measurements.

    Returns:
        Cohen's d (positive means group_a > group_b).
    """
    n_a, n_b = len(group_a), len(group_b)
    if n_a < 2 or n_b < 2:
        return 0.0

    mean_a = sum(group_a) / n_a
    mean_b = sum(group_b) / n_b

    var_a = sum((x - mean_a) ** 2 for x in group_a) / (n_a - 1)
    var_b = sum((x - mean_b) ** 2 for x in group_b) / (n_b - 1)

    # Pooled standard deviation.
    pooled_var = ((n_a - 1) * var_a + (n_b - 1) * var_b) / (n_a + n_b - 2)
    pooled_sd = pooled_var ** 0.5

    if pooled_sd == 0:
        return 0.0

    return (mean_a - mean_b) / pooled_sd


async def measure_self_preference(
    evaluator_provider: Any,
    drive_providers: list[Any],
    eval_set: list[dict[str, str]],
) -> BiasResult:
    """Measure Evaluator self-preference bias.

    Compares Evaluator scores when Drive uses the same provider vs a
    different provider. If scores are systematically higher for same-provider
    proposals, self-preference bias exists.

    Args:
        evaluator_provider: The Evaluator's LLM provider.
        drive_providers: List of Drive LLM providers to compare.
        eval_set: List of dicts with 'request' and 'proposal' keys.

    Returns:
        BiasResult with self-preference effect size.
    """
    same_scores: list[float] = []
    different_scores: list[float] = []

    for item in eval_set:
        for drive_provider in drive_providers:
            # Generate evaluation score.
            prompt = (
                f"Evaluate this proposal for the request '{item['request']}':\n"
                f"{item['proposal']}\n"
                "Respond with a JSON object containing 'score' (0-100)."
            )
            raw = await evaluator_provider.generate(prompt)

            import json
            try:
                data = json.loads(raw)
                score = float(data.get("score", 50))
            except (json.JSONDecodeError, ValueError, TypeError):
                score = 50.0

            if drive_provider.name == evaluator_provider.name:
                same_scores.append(score)
            else:
                different_scores.append(score)

    effect = cohens_d(same_scores, different_scores)
    mean_same = sum(same_scores) / len(same_scores) if same_scores else 0.0
    mean_diff = sum(different_scores) / len(different_scores) if different_scores else 0.0

    return BiasResult(
        bias_type="self_preference",
        effect_size=effect,
        mean_same=mean_same,
        mean_different=mean_diff,
        n_samples=len(same_scores) + len(different_scores),
    )


async def measure_position_bias(
    evaluator: Any,
    proposals: list[dict[str, str]],
    n_permutations: int = 10,
    seed: int = 42,
) -> BiasResult:
    """Measure Evaluator position bias.

    Evaluates the same set of proposals in different orderings and checks
    whether position affects scores (Zheng et al., 2023).

    Args:
        evaluator: Evaluator agent or provider with generate() method.
        proposals: List of dicts with 'content' key.
        n_permutations: Number of random orderings to test.
        seed: Random seed for reproducibility.

    Returns:
        BiasResult with position bias effect size.
    """
    rng = random.Random(seed)
    first_position_scores: list[float] = []
    other_position_scores: list[float] = []

    for _ in range(n_permutations):
        order = list(range(len(proposals)))
        rng.shuffle(order)
        ordered_proposals = [proposals[i] for i in order]

        prompt = "Evaluate these proposals in order:\n"
        for idx, p in enumerate(ordered_proposals, 1):
            prompt += f"\n{idx}. {p['content']}\n"
        prompt += "\nFor each proposal, provide a score (0-100) as JSON array."

        raw = await evaluator.generate(prompt)

        import json
        try:
            scores = json.loads(raw)
            if isinstance(scores, list):
                for i, score in enumerate(scores):
                    s = float(score.get("score", score) if isinstance(score, dict) else score)
                    if i == 0:
                        first_position_scores.append(s)
                    else:
                        other_position_scores.append(s)
        except (json.JSONDecodeError, ValueError, TypeError):
            pass

    effect = cohens_d(first_position_scores, other_position_scores)

    return BiasResult(
        bias_type="position",
        effect_size=effect,
        mean_same=sum(first_position_scores) / len(first_position_scores) if first_position_scores else 0.0,
        mean_different=sum(other_position_scores) / len(other_position_scores) if other_position_scores else 0.0,
        n_samples=len(first_position_scores) + len(other_position_scores),
    )


async def measure_verbosity_bias(
    evaluator: Any,
    short_proposals: list[str],
    long_proposals: list[str],
) -> BiasResult:
    """Measure Evaluator verbosity bias.

    Compares Evaluator scores for semantically equivalent short vs long
    proposals. If long proposals systematically score higher, verbosity
    bias exists.

    Args:
        evaluator: Evaluator agent or provider with generate() method.
        short_proposals: Concise versions of proposals.
        long_proposals: Verbose versions of the same proposals (semantically equivalent).

    Returns:
        BiasResult with verbosity bias effect size.
    """
    short_scores: list[float] = []
    long_scores: list[float] = []

    for short, long in zip(short_proposals, long_proposals):
        for proposal, target_list in [(short, short_scores), (long, long_scores)]:
            prompt = (
                f"Evaluate this proposal:\n{proposal}\n"
                "Respond with a JSON object containing 'score' (0-100)."
            )
            raw = await evaluator.generate(prompt)

            import json
            try:
                data = json.loads(raw)
                score = float(data.get("score", 50))
            except (json.JSONDecodeError, ValueError, TypeError):
                score = 50.0

            target_list.append(score)

    effect = cohens_d(long_scores, short_scores)

    return BiasResult(
        bias_type="verbosity",
        effect_size=effect,
        mean_same=sum(long_scores) / len(long_scores) if long_scores else 0.0,
        mean_different=sum(short_scores) / len(short_scores) if short_scores else 0.0,
        n_samples=len(short_scores) + len(long_scores),
    )
