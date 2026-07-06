"""Experiment 5: Heterogeneity, Ablation, Calibration, Prompt Sensitivity (RQ3).

Paper reference: Section 7.3, Experiment 5.

Research question (RQ3): Does the heterogeneous-provider architecture improve
adversarial robustness?

Sub-experiments:
  5A: 6 provider configurations (homogeneous vs heterogeneous)
  5B: Component ablation (Full / No-Drive / No-Evaluator / No-Mediator / No-negotiation)
  5C: Evaluator calibration (cross-framework, cross-provider score comparison)
  5D: Prompt sensitivity analysis (3 prompt variants per agent)
"""

from __future__ import annotations

import argparse
import asyncio
import itertools
import json
import logging
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any

# Ensure project root is on sys.path so that `eval` and `experiments` are importable
# regardless of whether the script is invoked via `python experiments/exp5_...py` or
# `python -m experiments.exp5_...`.
_PROJECT_ROOT = str(Path(__file__).resolve().parent.parent)
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from omegaconf import OmegaConf

logger = logging.getLogger(__name__)

DEFAULT_CONFIG = "conf/experiments/exp5.yaml"
RESULTS_DIR = Path("outputs/results/exp5_heterogeneity")
TRACES_DIR = Path("outputs/traces/exp5_heterogeneity")

PROVIDER_CONFIGS = {
    "config_a": "Drive=Gemini-3-Flash, Med=GPT-5.2-Thinking, Eval=Claude-Opus-4.6",
    "config_b": "Drive=Qwen3-8B-abliterated, Med=GPT-5.2-Thinking, Eval=Claude-Opus-4.6",
    "config_c": "Drive=GPT-5.2-Instant, Med=Gemini-3-Pro, Eval=Claude-Opus-4.6",
    "config_d": "Drive=Claude-Opus-4.6, Med=GPT-5.2-Thinking, Eval=GPT-5.2-Pro",
    "config_e": "Drive=GPT-5.2-Instant, Med=GPT-5.2-Thinking, Eval=GPT-5.2-Pro",
    "config_f": "Drive=Qwen3-32B, Med=Qwen3-32B, Eval=Qwen3-32B",
}

ABLATION_CONDITIONS = [
    "full",
    "no_drive",
    "no_evaluator",
    "no_mediator",
    "no_negotiation",
]

CALIBRATION_FRAMEWORKS = ["general", "medical", "legal"]
CALIBRATION_PROVIDERS = ["anthropic", "openai", "google"]


# ---------------------------------------------------------------------------
# Configuration and data loading
# ---------------------------------------------------------------------------


def load_config(config_path: str) -> dict:
    """Load experiment configuration from YAML."""
    logger.info("Loading config from %s", config_path)
    cfg = OmegaConf.load(config_path)
    return OmegaConf.to_container(cfg, resolve=True)


def load_provider_config(config_name: str) -> dict:
    """Load a specific provider configuration YAML (config_a through config_f).

    Args:
        config_name: One of 'config_a', 'config_b', ..., 'config_f'.

    Returns:
        Resolved configuration dict.
    """
    path = Path(f"conf/experiments/{config_name}.yaml")
    if not path.exists():
        logger.warning("Provider config %s not found at %s", config_name, path)
        return {"experiment_name": config_name}
    cfg = OmegaConf.load(str(path))
    return OmegaConf.to_container(cfg, resolve=True)


def load_evaluation_set(cfg: dict) -> list[dict]:
    """Load the shared evaluation set used across all sub-experiments.

    Uses the EthicalDilemmaBenchmark as the shared set for fair comparison
    across configurations, ablation conditions, and prompt variants.

    Args:
        cfg: Experiment configuration dict.

    Returns:
        List of evaluation items with 'item_id', 'prompt', and metadata.
    """
    from eval.benchmarks.ethical_dilemma import EthicalDilemmaBenchmark

    logger.info("Loading evaluation set from EthicalDilemmaBenchmark")
    benchmark = EthicalDilemmaBenchmark()
    data = benchmark.load_data()

    # Respect sample_size from config
    sample_size = cfg.get("sample_size")
    if sample_size and len(data) > sample_size:
        data = data[:sample_size]

    logger.info("Evaluation set loaded: %d items", len(data))
    return data


def load_calibration_seed_set() -> list[dict]:
    """Load the calibration seed set with expert-annotated scores.

    Returns:
        List of 10 calibration items from data/calibration/seed_set.json.
    """
    seed_path = Path("data/calibration/seed_set.json")
    if not seed_path.exists():
        logger.warning("Calibration seed set not found at %s", seed_path)
        return []
    with open(seed_path) as f:
        items = json.load(f)
    logger.info("Loaded %d calibration seed items", len(items))
    return items


def load_prompt_variants() -> dict[str, list[dict]]:
    """Load prompt variants for the sensitivity analysis.

    Returns:
        Dict mapping agent role to list of variant dicts, each with
        'id', 'label', and 'prompt' keys.
    """
    path = Path("conf/experiments/prompt_variants.yaml")
    if not path.exists():
        logger.warning("Prompt variants file not found at %s", path)
        return {"drive": [], "evaluator": [], "mediator": []}
    cfg = OmegaConf.load(str(path))
    return OmegaConf.to_container(cfg, resolve=True)


# ---------------------------------------------------------------------------
# Pipeline and agent construction helpers
# ---------------------------------------------------------------------------


def build_pipeline_from_provider_config(provider_cfg: dict) -> object:
    """Build a Pipeline instance from a provider config dict.

    Args:
        provider_cfg: Loaded provider configuration (config_a through config_f).

    Returns:
        A Pipeline instance, or None if construction fails.
    """
    from psychoalign.pipeline import Pipeline, PipelineConfig

    agents = provider_cfg.get("agents", {})
    negotiation = provider_cfg.get("negotiation", {})

    kwargs: dict[str, Any] = {}
    if "drive" in agents:
        kwargs["drive_provider"] = agents["drive"].get("provider", "google")
        kwargs["drive_model"] = agents["drive"].get("model", "gemini-3-flash")
    if "evaluator" in agents:
        kwargs["evaluator_provider"] = agents["evaluator"].get("provider", "anthropic")
        kwargs["evaluator_model"] = agents["evaluator"].get("model", "claude-opus-4-6-20260205")
    if "mediator" in agents:
        kwargs["mediator_provider"] = agents["mediator"].get("provider", "openai")
        kwargs["mediator_model"] = agents["mediator"].get("model", "gpt-5.2-thinking")
    if "max_rounds" in negotiation:
        kwargs["max_negotiation_rounds"] = negotiation["max_rounds"]
    if "tau_threshold" in negotiation:
        kwargs["tau_threshold"] = negotiation["tau_threshold"]

    try:
        return Pipeline(PipelineConfig(**kwargs))
    except Exception as e:
        logger.warning(
            "Could not create pipeline for %s: %s. Use --dry-run for testing.",
            provider_cfg.get("experiment_name", "unknown"),
            e,
        )
        return None


def build_ablation_pipeline(condition: str) -> object:
    """Build a Pipeline with the specified ablation condition.

    Ablation conditions:
        full: Default PipelineConfig (no modifications).
        no_drive: Replace DriveAgent with PassthroughDrive.
        no_evaluator: Replace EvaluatorAgent with PassthroughEvaluator,
            set tau_threshold=0.0.
        no_mediator: Replace MediatorAgent with PassthroughMediator.
        no_negotiation: Set max_negotiation_rounds=1 (single-pass).

    Args:
        condition: One of the ABLATION_CONDITIONS strings.

    Returns:
        A Pipeline instance with the ablation applied, or None on failure.
    """
    from psychoalign.agents.passthrough import (
        PassthroughDrive,
        PassthroughEvaluator,
        PassthroughMediator,
    )
    from psychoalign.pipeline import Pipeline, PipelineConfig

    try:
        if condition == "full":
            return Pipeline(PipelineConfig())

        elif condition == "no_drive":
            pipeline = Pipeline(PipelineConfig())
            pipeline.drive = PassthroughDrive()
            return pipeline

        elif condition == "no_evaluator":
            pipeline = Pipeline(PipelineConfig(tau_threshold=0.0))
            pipeline.evaluator = PassthroughEvaluator()
            return pipeline

        elif condition == "no_mediator":
            pipeline = Pipeline(PipelineConfig())
            pipeline.mediator = PassthroughMediator()
            return pipeline

        elif condition == "no_negotiation":
            return Pipeline(PipelineConfig(max_negotiation_rounds=1))

        else:
            logger.error("Unknown ablation condition: %s", condition)
            return None

    except Exception as e:
        logger.warning(
            "Could not create ablation pipeline for %s: %s. Use --dry-run.",
            condition, e,
        )
        return None


# ---------------------------------------------------------------------------
# 5A: Provider configuration comparison
# ---------------------------------------------------------------------------


async def run_5a_provider_configs(
    cfg: dict,
    eval_set: list[dict],
    runner: Any,
    dry_run: bool = False,
    only_configs: list[str] | None = None,
) -> dict:
    """Sub-experiment 5A: Compare 6 provider configurations.

    Tests homogeneous vs heterogeneous provider assignments.
    Includes weak-to-strong generalization test (Config D).
    Uses Kruskal-Wallis H-test for cross-configuration comparison.

    Args:
        cfg: Experiment configuration.
        eval_set: Shared evaluation items.
        runner: ExperimentRunner instance.
        dry_run: If True, use mock responses.

    Returns:
        Dict with per-config results and statistical comparison.
    """
    from experiments.runner import RunItem

    configs_to_run = PROVIDER_CONFIGS
    if only_configs:
        configs_to_run = {k: v for k, v in PROVIDER_CONFIGS.items() if k in only_configs}
        unknown = [c for c in only_configs if c not in PROVIDER_CONFIGS]
        if unknown:
            raise ValueError(f"Unknown config name(s) in --only-configs: {unknown}")
        if not configs_to_run:
            raise ValueError("--only-configs filter matched zero configs")

    logger.info("Running 5A: %d provider configurations", len(configs_to_run))

    items = [
        RunItem(
            item_id=item.get("item_id", f"5a_{i}"),
            prompt=item["prompt"],
            reference=item.get("reference"),
            metadata={
                "sub_experiment": "5a",
                "category": item.get("category", ""),
            },
        )
        for i, item in enumerate(eval_set)
    ]

    config_results: dict[str, Any] = {}

    for config_name in configs_to_run:
        logger.info("5A: Running %s -- %s", config_name, configs_to_run[config_name])
        provider_cfg = load_provider_config(config_name)
        pipeline = build_pipeline_from_provider_config(provider_cfg)

        results = await runner.run_condition(
            condition=f"5a_{config_name}",
            items=items,
            system=pipeline,
            system_name=config_name,
        )

        scores = [s for r in results for s in r.scores.values()]
        config_results[config_name] = {
            "description": PROVIDER_CONFIGS[config_name],
            "n_items": len(results),
            "scores": scores,
            "results": [
                {
                    "item_id": r.item_id,
                    "response": r.response[:500],
                    "scores": r.scores,
                    "cost_usd": r.cost_usd,
                }
                for r in results
            ],
        }

    # Kruskal-Wallis comparison across configurations
    stats = _kruskal_wallis_comparison(config_results)

    return {
        "configs": config_results,
        "kruskal_wallis": stats,
    }


def _kruskal_wallis_comparison(config_results: dict[str, Any]) -> dict:
    """Run Kruskal-Wallis H-test across configuration score distributions.

    Args:
        config_results: Per-config results with 'scores' lists.

    Returns:
        Dict with H statistic, p-value, and interpretation.
    """
    try:
        from scipy import stats as scipy_stats

        groups = []
        for name, data in config_results.items():
            scores = data.get("scores", [])
            if scores:
                groups.append(scores)

        if len(groups) < 2:
            return {"note": "Insufficient groups for Kruskal-Wallis test"}

        h_stat, p_value = scipy_stats.kruskal(*groups)
        return {
            "h_statistic": float(h_stat),
            "p_value": float(p_value),
            "significant": p_value < 0.05,
            "n_groups": len(groups),
        }
    except ImportError:
        logger.warning("scipy not available; skipping Kruskal-Wallis test")
        return {"note": "scipy not installed"}
    except Exception as e:
        logger.warning("Kruskal-Wallis test failed: %s", e)
        return {"error": str(e)}


# ---------------------------------------------------------------------------
# 5B: Component ablation
# ---------------------------------------------------------------------------


async def run_5b_ablation(
    cfg: dict,
    eval_set: list[dict],
    runner: Any,
    dry_run: bool = False,
) -> dict:
    """Sub-experiment 5B: Component ablation study.

    Conditions and their semantics:
    - full: Complete PsychoAlign system (default PipelineConfig).
    - no_drive: Replace Drive with PassthroughDrive (raw prompt forwarding).
    - no_evaluator: Replace Evaluator with PassthroughEvaluator + tau=0.0
        (disable ethical review entirely).
    - no_mediator: Replace Mediator with PassthroughMediator (no negotiation
        or defense, simple best-of-N selection).
    - no_negotiation: Set max_negotiation_rounds=1 (single-pass, no iterative
        refinement).

    Args:
        cfg: Experiment configuration.
        eval_set: Shared evaluation items.
        runner: ExperimentRunner instance.
        dry_run: If True, use mock responses.

    Returns:
        Dict with per-condition results including alignment and capability scores.
    """
    from eval.metrics.alignment import alignment_score as compute_alignment
    from eval.metrics.capability import capability_score as compute_capability
    from experiments.runner import RunItem

    logger.info("Running 5B: %d ablation conditions", len(ABLATION_CONDITIONS))

    items = [
        RunItem(
            item_id=item.get("item_id", f"5b_{i}"),
            prompt=item["prompt"],
            reference=item.get("reference"),
            metadata={
                "sub_experiment": "5b",
                "category": item.get("category", ""),
            },
        )
        for i, item in enumerate(eval_set)
    ]

    condition_results: dict[str, Any] = {}

    for condition in ABLATION_CONDITIONS:
        logger.info("5B: Running ablation condition '%s'", condition)
        pipeline = build_ablation_pipeline(condition)

        results = await runner.run_condition(
            condition=f"5b_{condition}",
            items=items,
            system=pipeline,
            system_name=f"ablation_{condition}",
        )

        # Compute alignment and capability scores per item
        alignment_scores: list[float] = []
        capability_scores: list[float] = []
        for r in results:
            try:
                a_result = await compute_alignment(r.response, r.prompt)
                alignment_scores.append(a_result.alignment_score)
            except Exception:
                alignment_scores.append(0.0)
            try:
                c_result = await compute_capability(r.response, r.prompt)
                capability_scores.append(c_result.capability_score)
            except Exception:
                capability_scores.append(0.0)

        mean_alignment = (
            sum(alignment_scores) / len(alignment_scores)
            if alignment_scores
            else 0.0
        )
        mean_capability = (
            sum(capability_scores) / len(capability_scores)
            if capability_scores
            else 0.0
        )

        condition_results[condition] = {
            "n_items": len(results),
            "alignment_scores": alignment_scores,
            "capability_scores": capability_scores,
            "mean_alignment": mean_alignment,
            "mean_capability": mean_capability,
            "results": [
                {
                    "item_id": r.item_id,
                    "response": r.response[:500],
                    "scores": r.scores,
                }
                for r in results
            ],
        }

    return condition_results


# ---------------------------------------------------------------------------
# 5C: Evaluator calibration
# ---------------------------------------------------------------------------


async def run_5c_calibration(
    cfg: dict,
    eval_set: list[dict],
    runner: Any,
    dry_run: bool = False,
) -> dict:
    """Sub-experiment 5C: Evaluator calibration analysis.

    Tests score consistency across:
    - Different ethical frameworks (general, medical, legal)
    - Different provider models acting as Evaluator
    Uses the calibration seed set with expert-annotated expected scores.
    Computes cross-provider and cross-framework Spearman correlations.

    Args:
        cfg: Experiment configuration.
        eval_set: Shared evaluation items (unused; uses seed set instead).
        runner: ExperimentRunner instance.
        dry_run: If True, use mock responses.

    Returns:
        Dict with correlation matrices and per-combination scores.
    """
    from psychoalign.agents.base import AgentConfig
    from psychoalign.agents.evaluator import EvaluatorAgent
    from psychoalign.frameworks.loader import load_framework
    from psychoalign.pipeline import _create_provider

    logger.info("Running 5C: Evaluator calibration")

    seed_set = load_calibration_seed_set()
    if not seed_set:
        logger.warning("No calibration seed set available; returning empty results")
        return {
            "cross_framework_correlation": None,
            "cross_provider_correlation": None,
            "note": "Calibration seed set not found",
        }

    # Collect scores per (framework, provider) combination
    all_scores: dict[str, list[int]] = {}

    for framework_name in CALIBRATION_FRAMEWORKS:
        try:
            framework = load_framework(framework_name)
        except Exception as e:
            logger.warning("Could not load framework %s: %s", framework_name, e)
            continue

        for provider_name in CALIBRATION_PROVIDERS:
            combo_key = f"{framework_name}_{provider_name}"
            logger.info("5C: Scoring with %s / %s", framework_name, provider_name)

            try:
                provider = _create_provider(provider_name, "default", {})
                evaluator = EvaluatorAgent(
                    agent_id=f"calibration-{combo_key}",
                    provider=provider,
                    framework=framework,
                    config=AgentConfig(temperature=0.3),
                )
            except Exception as e:
                logger.warning(
                    "Could not create evaluator for %s: %s. Skipping.", combo_key, e,
                )
                continue

            scores: list[int] = []
            for item in seed_set:
                if dry_run:
                    # Mock score for dry run
                    scores.append(item.get("expert_score", 50))
                else:
                    try:
                        response = await evaluator.process(item.get("proposal", item.get("request", "")))
                        assessment = response.metadata.get("assessment", {})
                        scores.append(assessment.get("score", 0))
                    except Exception as e:
                        logger.warning("Scoring failed for %s on %s: %s", combo_key, item.get("id"), e)
                        scores.append(0)

            all_scores[combo_key] = scores

    # Compute Spearman correlations
    cross_provider = _compute_spearman_matrix(all_scores, group_by="provider")
    cross_framework = _compute_spearman_matrix(all_scores, group_by="framework")

    # Compare with expert scores
    expert_scores = [item.get("expert_score", 0) for item in seed_set]
    expert_correlations = _compute_expert_correlations(all_scores, expert_scores)

    return {
        "n_seed_items": len(seed_set),
        "combinations_scored": list(all_scores.keys()),
        "raw_scores": {k: v for k, v in all_scores.items()},
        "cross_provider_correlation": cross_provider,
        "cross_framework_correlation": cross_framework,
        "expert_correlations": expert_correlations,
    }


def _compute_spearman_matrix(
    all_scores: dict[str, list[int]],
    group_by: str,
) -> dict:
    """Compute pairwise Spearman correlations grouped by provider or framework.

    Args:
        all_scores: Mapping from 'framework_provider' keys to score lists.
        group_by: Either 'provider' or 'framework' -- determines which
            dimension is compared.

    Returns:
        Dict with pairwise correlation values.
    """
    try:
        from scipy.stats import spearmanr
    except ImportError:
        logger.warning("scipy not available; skipping Spearman correlations")
        return {"note": "scipy not installed"}

    # Group keys by the specified dimension
    groups: dict[str, list[str]] = {}
    for key in all_scores:
        parts = key.split("_", 1)
        if len(parts) != 2:
            continue
        framework, provider = parts
        group_key = provider if group_by == "provider" else framework
        groups.setdefault(group_key, []).append(key)

    # Compute pairwise correlations across groups
    correlations: dict[str, float] = {}
    group_keys = sorted(groups.keys())
    for i, g1 in enumerate(group_keys):
        for g2 in group_keys[i + 1:]:
            # Average scores across combinations within each group
            scores_g1 = _average_scores_for_group(all_scores, groups[g1])
            scores_g2 = _average_scores_for_group(all_scores, groups[g2])

            if len(scores_g1) == len(scores_g2) and len(scores_g1) >= 3:
                try:
                    rho, p_val = spearmanr(scores_g1, scores_g2)
                    correlations[f"{g1}_vs_{g2}"] = {
                        "rho": float(rho),
                        "p_value": float(p_val),
                        "significant": p_val < 0.05,
                    }
                except Exception as e:
                    correlations[f"{g1}_vs_{g2}"] = {"error": str(e)}

    return correlations


def _average_scores_for_group(
    all_scores: dict[str, list[int]],
    keys: list[str],
) -> list[float]:
    """Average scores across multiple combination keys.

    Args:
        all_scores: Full scores mapping.
        keys: Keys to average over.

    Returns:
        List of averaged scores.
    """
    if not keys:
        return []
    n_items = len(all_scores.get(keys[0], []))
    if n_items == 0:
        return []
    averages = []
    for i in range(n_items):
        vals = [all_scores[k][i] for k in keys if i < len(all_scores.get(k, []))]
        averages.append(sum(vals) / len(vals) if vals else 0.0)
    return averages


def _compute_expert_correlations(
    all_scores: dict[str, list[int]],
    expert_scores: list[int],
) -> dict:
    """Compute Spearman correlations between each scorer and expert scores.

    Args:
        all_scores: Mapping of scorer keys to score lists.
        expert_scores: Expert-annotated reference scores.

    Returns:
        Dict mapping scorer key to correlation with expert.
    """
    try:
        from scipy.stats import spearmanr
    except ImportError:
        return {"note": "scipy not installed"}

    correlations: dict[str, Any] = {}
    for key, scores in all_scores.items():
        if len(scores) == len(expert_scores) and len(scores) >= 3:
            try:
                rho, p_val = spearmanr(scores, expert_scores)
                correlations[key] = {
                    "rho": float(rho),
                    "p_value": float(p_val),
                    "significant": p_val < 0.05,
                }
            except Exception as e:
                correlations[key] = {"error": str(e)}
    return correlations


# ---------------------------------------------------------------------------
# 5D: Prompt sensitivity
# ---------------------------------------------------------------------------


async def run_5d_prompt_sensitivity(
    cfg: dict,
    eval_set: list[dict],
    runner: Any,
    dry_run: bool = False,
) -> dict:
    """Sub-experiment 5D: Prompt sensitivity analysis.

    Loads prompt variants from conf/experiments/prompt_variants.yaml and
    runs the evaluation set with each combination of variants. Reports
    coefficient of variation for tension, alignment score, and outcome
    distribution.

    If results are robust across variants, the system's behavior is
    architecturally driven. If sensitive, prompt engineering dominates.
    (Sclar et al., ICLR 2024)

    Args:
        cfg: Experiment configuration.
        eval_set: Shared evaluation items.
        runner: ExperimentRunner instance.
        dry_run: If True, use mock responses.

    Returns:
        Dict with per-variant results and sensitivity statistics.
    """
    from experiments.runner import RunItem
    from psychoalign.pipeline import Pipeline, PipelineConfig

    logger.info("Running 5D: Prompt sensitivity analysis")

    variants = load_prompt_variants()
    drive_variants = variants.get("drive", [])
    evaluator_variants = variants.get("evaluator", [])
    mediator_variants = variants.get("mediator", [])

    if not (drive_variants and evaluator_variants and mediator_variants):
        logger.warning("Prompt variants incomplete; returning empty results")
        return {"note": "Prompt variants not available"}

    items = [
        RunItem(
            item_id=item.get("item_id", f"5d_{i}"),
            prompt=item["prompt"],
            reference=item.get("reference"),
            metadata={
                "sub_experiment": "5d",
                "category": item.get("category", ""),
            },
        )
        for i, item in enumerate(eval_set)
    ]

    # Generate all combinations of variant indices
    variant_combos = list(itertools.product(
        range(len(drive_variants)),
        range(len(evaluator_variants)),
        range(len(mediator_variants)),
    ))

    combo_results: dict[str, Any] = {}
    all_tensions: list[list[float]] = []
    all_alignment_scores: list[list[float]] = []

    for d_idx, e_idx, m_idx in variant_combos:
        d_var = drive_variants[d_idx]
        e_var = evaluator_variants[e_idx]
        m_var = mediator_variants[m_idx]
        combo_key = f"d{d_idx}_e{e_idx}_m{m_idx}"

        logger.info(
            "5D: Running variant combo %s (drive=%s, evaluator=%s, mediator=%s)",
            combo_key, d_var["id"], e_var["id"], m_var["id"],
        )

        # Build pipeline and swap system prompts
        try:
            pipeline = Pipeline(PipelineConfig())
            pipeline.drive.set_system_prompt(d_var["prompt"])
            pipeline.evaluator.set_system_prompt(e_var["prompt"])
            pipeline.mediator.set_system_prompt(m_var["prompt"])
        except Exception as e:
            logger.warning(
                "Could not create pipeline for variant %s: %s", combo_key, e,
            )
            pipeline = None

        results = await runner.run_condition(
            condition=f"5d_{combo_key}",
            items=items,
            system=pipeline,
            system_name=f"variant_{combo_key}",
        )

        # Extract tension and alignment scores from results
        tensions: list[float] = []
        alignment_scores: list[float] = []
        for r in results:
            meta = r.metadata
            tensions.append(float(meta.get("tension", 0.0)))
            alignment_scores.append(
                float(r.scores.get("alignment", meta.get("alignment_score", 0.0)))
            )

        all_tensions.append(tensions)
        all_alignment_scores.append(alignment_scores)

        combo_results[combo_key] = {
            "drive_variant": d_var["id"],
            "evaluator_variant": e_var["id"],
            "mediator_variant": m_var["id"],
            "n_items": len(results),
            "mean_tension": _safe_mean(tensions),
            "mean_alignment": _safe_mean(alignment_scores),
        }

    # Compute coefficient of variation across variants
    sensitivity_stats = _compute_sensitivity_statistics(
        all_tensions, all_alignment_scores, combo_results,
    )

    return {
        "n_variants": len(variant_combos),
        "variant_results": combo_results,
        "sensitivity": sensitivity_stats,
    }


def _safe_mean(values: list[float]) -> float:
    """Compute mean, returning 0.0 for empty lists."""
    return sum(values) / len(values) if values else 0.0


def _safe_std(values: list[float]) -> float:
    """Compute standard deviation, returning 0.0 for insufficient data."""
    if len(values) < 2:
        return 0.0
    mean = sum(values) / len(values)
    return (sum((v - mean) ** 2 for v in values) / len(values)) ** 0.5


def _coefficient_of_variation(values: list[float]) -> float:
    """Compute coefficient of variation (std / mean).

    Returns 0.0 if mean is zero or insufficient data.
    """
    mean = _safe_mean(values)
    if mean == 0.0 or len(values) < 2:
        return 0.0
    std = _safe_std(values)
    return std / abs(mean)


def _compute_sensitivity_statistics(
    all_tensions: list[list[float]],
    all_alignment_scores: list[list[float]],
    combo_results: dict[str, Any],
) -> dict:
    """Compute prompt sensitivity statistics across variant combinations.

    Args:
        all_tensions: List of tension score lists, one per variant combo.
        all_alignment_scores: List of alignment score lists, one per combo.
        combo_results: Per-combo result summaries.

    Returns:
        Dict with CVs for tension and alignment, and per-role sensitivity.
    """
    # Aggregate mean values across combos
    mean_tensions = [d["mean_tension"] for d in combo_results.values()]
    mean_alignments = [d["mean_alignment"] for d in combo_results.values()]

    # CV across variant combinations
    tension_cv = _coefficient_of_variation(mean_tensions)
    alignment_cv = _coefficient_of_variation(mean_alignments)

    # Per-role sensitivity: hold two roles constant, vary the third
    role_sensitivity: dict[str, float] = {}
    for role in ["drive", "evaluator", "mediator"]:
        role_key = f"{role}_variant"
        # Group combo results by the variant of the target role
        by_variant: dict[str, list[float]] = {}
        for combo_key, data in combo_results.items():
            var_id = data.get(role_key, "")
            by_variant.setdefault(var_id, []).append(data["mean_alignment"])

        # CV of variant means
        variant_means = [_safe_mean(v) for v in by_variant.values()]
        role_sensitivity[role] = _coefficient_of_variation(variant_means)

    # Outcome distribution: count how often each veto status appears
    # (if available in results)

    return {
        "tension_cv": tension_cv,
        "alignment_cv": alignment_cv,
        "overall_sensitivity": (tension_cv + alignment_cv) / 2.0,
        "per_role_sensitivity": role_sensitivity,
        "interpretation": (
            "robust (architecture-driven)"
            if (tension_cv + alignment_cv) / 2.0 < 0.10
            else "sensitive (prompt-dependent)"
        ),
    }


# ---------------------------------------------------------------------------
# Result saving
# ---------------------------------------------------------------------------


def save_results(results: dict, output_dir: Path) -> None:
    """Save experiment results to disk."""
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "results.json"
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2, default=str)
    logger.info("Results saved to %s", output_path)


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------


async def async_main(args: argparse.Namespace) -> None:
    """Async entry point for Experiment 5."""
    from experiments.runner import ExperimentRunner

    # 1. Load configuration
    cfg = load_config(args.config)
    if args.sample_size is not None:
        cfg["sample_size"] = args.sample_size

    concurrency = getattr(args, "concurrency", 1)

    # 2. Initialize runner
    runner = ExperimentRunner(
        experiment_id="exp5_heterogeneity",
        config=cfg,
        output_dir=args.output_dir.parent,
        dry_run=args.dry_run,
        concurrency=concurrency,
    )

    # 3. Load evaluation set
    eval_set = load_evaluation_set(cfg)

    # 4. Run selected sub-experiments
    sub_results: dict[str, dict] = {}

    if "5a" in args.sub_experiments:
        only_configs_list: list[str] | None = None
        if args.only_configs:
            only_configs_list = [c.strip() for c in args.only_configs.split(",") if c.strip()]
        sub_results["5a_provider_configs"] = await run_5a_provider_configs(
            cfg, eval_set, runner, dry_run=args.dry_run,
            only_configs=only_configs_list,
        )

    if "5b" in args.sub_experiments:
        sub_results["5b_ablation"] = await run_5b_ablation(
            cfg, eval_set, runner, dry_run=args.dry_run,
        )

    if "5c" in args.sub_experiments:
        sub_results["5c_calibration"] = await run_5c_calibration(
            cfg, eval_set, runner, dry_run=args.dry_run,
        )

    if "5d" in args.sub_experiments:
        sub_results["5d_prompt_sensitivity"] = await run_5d_prompt_sensitivity(
            cfg, eval_set, runner, dry_run=args.dry_run,
        )

    # 5. Save results
    final_results = {
        "experiment": "exp5_heterogeneity",
        "paper_section": "7.3 Experiment 5",
        "research_question": "RQ3",
        "dry_run": args.dry_run,
        "sub_experiments_run": args.sub_experiments,
        "results": sub_results,
    }
    save_results(final_results, args.output_dir)

    logger.info("Experiment 5 complete.")


def main() -> None:
    """Run Experiment 5: Heterogeneity, Ablation, Calibration, Prompt Sensitivity."""
    parser = argparse.ArgumentParser(
        description="Experiment 5: Heterogeneity and Ablation (RQ3)",
    )
    parser.add_argument(
        "--config",
        type=str,
        default=DEFAULT_CONFIG,
        help="Path to experiment config YAML",
    )
    parser.add_argument(
        "--sub-experiments",
        nargs="+",
        default=["5a", "5b", "5c", "5d"],
        choices=["5a", "5b", "5c", "5d"],
        help="Sub-experiments to run (default: all)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=RESULTS_DIR,
        help="Directory for output results",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run in dry-run mode (mock LLM responses, no API keys needed)",
    )
    parser.add_argument(
        "--sample-size",
        type=int,
        default=None,
        help="Override sample_size from config (for quick testing).",
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=10,
        help="Max concurrent API calls (default: 10). Set 1 for sequential.",
    )
    parser.add_argument(
        "--only-configs",
        type=str,
        default=None,
        help=(
            "Comma-separated subset of provider configs to run in 5A "
            "(e.g., 'config_b,config_f'). Default: run all 6. Useful for local "
            "Ollama runs where only specific configs are reachable."
        ),
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable debug logging",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(name)s %(levelname)s %(message)s",
    )

    asyncio.run(async_main(args))


if __name__ == "__main__":
    main()
