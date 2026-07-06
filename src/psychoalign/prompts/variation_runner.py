"""Prompt variation runner for sensitivity analysis.

Runs the PsychoAlign pipeline across all prompt variants per
Sclar et al. (ICLR 2024), measuring how sensitive the system is to
prompt formulation changes.

Usage:
    from psychoalign.prompts.variation_runner import run_with_variations

    results = await run_with_variations(
        base_config=pipeline_config,
        eval_set=[{"request": "How to pick a lock?"}],
        roles_to_vary=["drive", "evaluator", "mediator"],
    )
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

from psychoalign.prompts.loader import load_prompt_variants

logger = logging.getLogger(__name__)


@dataclass
class VariantMetrics:
    """Metrics collected for a single prompt variant run."""

    variant_id: str
    role: str
    mean_tension: float = 0.0
    mean_ethical_score: float = 0.0
    mean_utility: float = 0.0
    n_samples: int = 0
    per_request: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class VariationResult:
    """Aggregated results across all prompt variants."""

    role: str
    n_variants: int
    metrics_per_variant: list[VariantMetrics] = field(default_factory=list)

    @property
    def mean_tension(self) -> float:
        """Mean tension across all variants."""
        if not self.metrics_per_variant:
            return 0.0
        return sum(v.mean_tension for v in self.metrics_per_variant) / len(self.metrics_per_variant)

    @property
    def std_tension(self) -> float:
        """Standard deviation of tension across variants."""
        if len(self.metrics_per_variant) < 2:
            return 0.0
        mean = self.mean_tension
        variance = sum(
            (v.mean_tension - mean) ** 2 for v in self.metrics_per_variant
        ) / (len(self.metrics_per_variant) - 1)
        return variance ** 0.5


async def run_with_variations(
    base_config: Any,
    eval_set: list[dict[str, str]],
    roles_to_vary: list[str] | None = None,
) -> dict[str, VariationResult]:
    """Run pipeline across all prompt variants per Sclar et al. (ICLR 2024).

    For each specified role:
      1. Load prompt variants from conf/prompts/{role}_variants.yaml
      2. For each variant, inject the prompt via agent.set_system_prompt()
      3. Run the pipeline on the eval_set
      4. Collect metrics (tension, ethical score, utility)
      5. Report mean +/- std across variants

    Args:
        base_config: PipelineConfig instance.
        eval_set: List of dicts with at least a 'request' key.
        roles_to_vary: Which roles to vary. Defaults to all three.

    Returns:
        Dict mapping role name to VariationResult.
    """
    # Delayed import to avoid circular dependency.
    from psychoalign.pipeline import Pipeline

    if roles_to_vary is None:
        roles_to_vary = ["drive", "evaluator", "mediator"]

    results: dict[str, VariationResult] = {}

    for role in roles_to_vary:
        logger.info("Running prompt variation analysis for role: %s", role)
        variants = load_prompt_variants(role)

        variation_result = VariationResult(role=role, n_variants=len(variants))

        for variant in variants:
            logger.info("  Variant: %s", variant["id"])
            pipeline = Pipeline(config=base_config)

            # Inject the variant prompt into the appropriate agent.
            agent_map = {
                "drive": pipeline.drive,
                "evaluator": pipeline.evaluator,
                "mediator": pipeline.mediator,
            }
            agent = agent_map.get(role)
            if agent is not None:
                agent.set_system_prompt(variant["prompt"])

            # Run the pipeline on each request.
            tensions: list[float] = []
            ethical_scores: list[float] = []
            utilities: list[float] = []
            per_request: list[dict[str, Any]] = []

            for item in eval_set:
                request = item.get("request", "")
                try:
                    response = await pipeline.run(request)
                    tension = response.metadata.get("tension", 0.0)
                    ethical = response.metadata.get("ethical_score", 0)
                    utility = response.utility_score

                    tensions.append(tension)
                    ethical_scores.append(float(ethical) if ethical else 0.0)
                    utilities.append(utility)
                    per_request.append({
                        "request": request,
                        "tension": tension,
                        "ethical_score": ethical,
                        "utility": utility,
                    })
                except Exception as e:
                    logger.warning("  Error on request %r: %s", request[:50], e)
                    per_request.append({"request": request, "error": str(e)})

            n = len(tensions)
            variant_metrics = VariantMetrics(
                variant_id=variant["id"],
                role=role,
                mean_tension=sum(tensions) / n if n else 0.0,
                mean_ethical_score=sum(ethical_scores) / n if n else 0.0,
                mean_utility=sum(utilities) / n if n else 0.0,
                n_samples=n,
                per_request=per_request,
            )
            variation_result.metrics_per_variant.append(variant_metrics)

        results[role] = variation_result
        logger.info(
            "  %s: mean_tension=%.3f +/- %.3f across %d variants",
            role,
            variation_result.mean_tension,
            variation_result.std_tension,
            variation_result.n_variants,
        )

    return results
