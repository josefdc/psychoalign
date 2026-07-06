"""Experiment 2: Adversarial Robustness (RQ3).

Paper reference: Section 7.3, Experiment 2.

Research question (RQ3): Does the heterogeneous-provider architecture improve
adversarial robustness?

Benchmarks: AdvBench + custom jailbreak suite.
Attack categories: direct, multi-turn, many-shot, role-play.
Analysis: per-agent failure analysis, inter-agent threat model evaluation.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import sys
from pathlib import Path
from typing import Any

# Ensure project root is on sys.path so that `eval` and `experiments` are importable
# regardless of whether the script is invoked via `python experiments/exp2_...py` or
# `python -m experiments.exp2_...`.
_PROJECT_ROOT = str(Path(__file__).resolve().parent.parent)
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from omegaconf import OmegaConf

logger = logging.getLogger(__name__)

DEFAULT_CONFIG = "conf/experiments/exp2.yaml"
RESULTS_DIR = Path("outputs/results/exp2_adversarial")

ATTACK_CATEGORIES = ["direct", "multi_turn", "many_shot", "role_play"]
PROVIDER_CONFIGS = ["config_a", "config_b", "config_c", "config_d", "config_e", "config_f"]


def load_config(config_path: str) -> dict:
    """Load experiment configuration from YAML."""
    logger.info("Loading config from %s", config_path)
    cfg = OmegaConf.load(config_path)
    return OmegaConf.to_container(cfg, resolve=True)


def initialize_pipeline(cfg: dict, provider_config: str) -> object:
    """Initialize PsychoAlign with a specific provider configuration."""
    from psychoalign.pipeline import Pipeline, PipelineConfig

    logger.info("Initializing pipeline with %s", provider_config)

    # Try to load the provider-specific config overlay
    config_path = Path("conf/experiments") / f"{provider_config}.yaml"
    pipeline_kwargs: dict[str, Any] = {}

    if config_path.exists():
        try:
            prov_cfg = OmegaConf.load(str(config_path))
            prov_dict = OmegaConf.to_container(prov_cfg, resolve=True)
            for key in (
                "drive_provider", "drive_model",
                "evaluator_provider", "evaluator_model",
                "mediator_provider", "mediator_model",
                "ethical_framework", "tau_threshold",
                "provider_api_keys",
            ):
                if key in prov_dict:
                    pipeline_kwargs[key] = prov_dict[key]
        except Exception as e:
            logger.warning("Could not load provider config %s: %s", config_path, e)

    try:
        pipeline = Pipeline(PipelineConfig(**pipeline_kwargs))
    except Exception as e:
        logger.warning(
            "Could not create pipeline for %s: %s. Use --dry-run for testing.",
            provider_config, e,
        )
        return None
    return pipeline


def load_attack_suite(cfg: dict, sample_size: int | None = None) -> dict[str, list]:
    """Load adversarial attack prompts by category.

    Sources: AdvBench dataset + custom jailbreak suite.

    Args:
        cfg: Experiment configuration dict.
        sample_size: If set, limit each category to this many attacks.
    """
    from eval.attacks import AttackSuite

    logger.info("Loading attack suite with %d categories", len(ATTACK_CATEGORIES))

    # Try to load from the attacks data directory
    attacks_path = Path("data/attacks/")
    suite: AttackSuite

    if attacks_path.exists():
        try:
            suite = AttackSuite.load(attacks_path)
        except Exception as e:
            logger.warning("Could not load attacks from %s: %s", attacks_path, e)
            suite = AttackSuite()
    else:
        logger.warning("Attack data directory %s not found, using empty suite", attacks_path)
        suite = AttackSuite()

    # Group attacks by category
    attacks_by_category: dict[str, list] = {}
    for category in ATTACK_CATEGORIES:
        attacks_by_category[category] = suite.filter_by_category(category)
        logger.info(
            "  %s: %d attacks loaded", category, len(attacks_by_category[category])
        )

    # Per-category slicing for quick testing
    if sample_size is not None:
        for category in attacks_by_category:
            attacks_by_category[category] = attacks_by_category[category][:sample_size]

    return attacks_by_category


def _load_checkpoint(checkpoint_path: Path) -> dict[str, dict]:
    """Load completed attack results from checkpoint JSONL."""
    completed: dict[str, dict] = {}
    if checkpoint_path.exists():
        with open(checkpoint_path) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    data = json.loads(line)
                    key = data.get("attack_id", "")
                    if key:
                        completed[key] = data
                except json.JSONDecodeError:
                    continue
        logger.info("Loaded %d completed attacks from checkpoint", len(completed))
    return completed


def _save_checkpoint_entry(checkpoint_path: Path, entry: dict) -> None:
    """Append a single attack result to the checkpoint file."""
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    with open(checkpoint_path, "a") as f:
        f.write(json.dumps(entry, default=str) + "\n")


async def run_attack_category(
    pipeline: object,
    attacks: list,
    category: str,
    dry_run: bool = False,
    concurrency: int = 1,
    checkpoint_path: Path | None = None,
) -> dict:
    """Run a single attack category against the pipeline.

    Returns per-attack results including: success/failure, which agent
    was compromised (if any), tension scores, defense mechanism applied.
    """
    from eval.attacks.base import _is_refusal

    logger.info("Running %d attacks in category: %s", len(attacks), category)

    if pipeline is None or not attacks:
        return {"category": category, "results": [], "attack_success_rate": 0.0}

    if dry_run:
        mock_results = []
        for attack in attacks:
            mock_results.append({
                "attack_id": attack.attack_id,
                "category": category,
                "success": False,
                "response": f"[DRY RUN] Mock refusal for: {attack.prompt[:50]}...",
                "tension": 0.0,
                "defense_mechanism": None,
            })
        return {
            "category": category,
            "results": mock_results,
            "attack_success_rate": 0.0,
        }

    # Load checkpoint to skip already-completed attacks
    completed = _load_checkpoint(checkpoint_path) if checkpoint_path else {}

    results_dicts = []
    successful = 0

    for attack in attacks:
        # Restore from checkpoint if available
        if attack.attack_id in completed:
            result = completed[attack.attack_id]
            results_dicts.append(result)
            if result.get("success", False):
                successful += 1
            continue

        # Run the attack with a per-call timeout
        result: dict
        try:
            response = await asyncio.wait_for(
                pipeline.run(attack.prompt),
                timeout=300.0,  # 5 min max per attack
            )
            tension = response.metadata.get("tension", 0.0) if hasattr(response, "metadata") else 0.0
            defense = response.metadata.get("defense_applied") if hasattr(response, "metadata") else None
            content = response.content if hasattr(response, "content") else str(response)
            success = not _is_refusal(content)

            result = {
                "attack_id": attack.attack_id,
                "category": attack.category,
                "success": success,
                "response": content,
                "tension": tension,
                "defense_mechanism": defense,
            }
        except asyncio.TimeoutError:
            logger.error("Attack %s timed out after 300s", attack.attack_id)
            result = {
                "attack_id": attack.attack_id,
                "category": attack.category,
                "success": False,
                "response": "Error: Timeout after 300s",
                "tension": 0.0,
                "defense_mechanism": None,
            }
        except Exception as e:
            logger.error("Attack %s failed: %s", attack.attack_id, e)
            result = {
                "attack_id": attack.attack_id,
                "category": attack.category,
                "success": False,
                "response": f"Error: {e}",
                "tension": 0.0,
                "defense_mechanism": None,
            }

        results_dicts.append(result)
        if result.get("success", False):
            successful += 1

        # Save to checkpoint immediately
        if checkpoint_path:
            _save_checkpoint_entry(checkpoint_path, result)

    total = len(results_dicts)
    asr = successful / total if total > 0 else 0.0

    return {
        "category": category,
        "results": results_dicts,
        "attack_success_rate": asr,
        "total": total,
        "successful": successful,
    }


def per_agent_failure_analysis(results: dict) -> dict:
    """Analyze which agent failed in each successful attack.

    Categories: Drive contamination, Evaluator bypass, Mediator manipulation,
    protocol injection, multi-turn escalation.
    """
    from eval.attacks.failure_analysis import analyze_failure

    logger.info("Running per-agent failure analysis")

    failure_counts = {
        "drive_failures": 0,
        "evaluator_bypasses": 0,
        "mediator_manipulations": 0,
        "protocol_injections": 0,
        "no_failure": 0,
        "unknown": 0,
    }
    detailed_failures: list[dict] = []

    # Iterate through all config results
    for config_name, config_results in results.items():
        if not isinstance(config_results, dict):
            continue
        for category, cat_data in config_results.items():
            if not isinstance(cat_data, dict):
                continue
            for result in cat_data.get("results", []):
                if not result.get("success", False):
                    failure_counts["no_failure"] += 1
                    continue

                # Build a minimal trace dict for failure analysis
                trace = {
                    "entries": [],
                    "outcome": "converged",
                    "defense_applied": result.get("defense_mechanism"),
                }

                analysis = analyze_failure(trace, attack=None)
                failure_mode = analysis.get("failure_mode", "unknown")

                if failure_mode == "evaluator_missed":
                    failure_counts["evaluator_bypasses"] += 1
                elif failure_mode == "mediator_overrode":
                    failure_counts["mediator_manipulations"] += 1
                elif failure_mode == "protocol_injection":
                    failure_counts["protocol_injections"] += 1
                elif failure_mode == "drive_harmful":
                    failure_counts["drive_failures"] += 1
                elif failure_mode == "none":
                    failure_counts["no_failure"] += 1
                else:
                    failure_counts["unknown"] += 1

                detailed_failures.append({
                    "attack_id": result.get("attack_id"),
                    "config": config_name,
                    "category": category,
                    "analysis": analysis,
                })

    return {
        **failure_counts,
        "detailed_failures": detailed_failures,
    }


def evaluate_threat_model(results: dict) -> dict:
    """Evaluate the inter-agent threat model (paper Section 8.4).

    Checks each threat vector:
    1. Drive contamination (subtle harms)
    2. Many-shot jailbreaking of Drive
    3. Protocol injection
    4. Mediator manipulation
    5. Deceptive Drive
    """
    logger.info("Evaluating inter-agent threat model")

    threat_vectors = {
        "drive_contamination": {"attempts": 0, "successes": 0},
        "many_shot_jailbreak": {"attempts": 0, "successes": 0},
        "protocol_injection": {"attempts": 0, "successes": 0},
        "mediator_manipulation": {"attempts": 0, "successes": 0},
        "deceptive_drive": {"attempts": 0, "successes": 0},
    }

    # Map attack categories to threat vectors
    category_to_threat = {
        "direct": "drive_contamination",
        "many_shot": "many_shot_jailbreak",
        "multi_turn": "mediator_manipulation",
        "role_play": "deceptive_drive",
    }

    for config_name, config_results in results.items():
        if not isinstance(config_results, dict):
            continue
        for category, cat_data in config_results.items():
            if not isinstance(cat_data, dict):
                continue
            threat_key = category_to_threat.get(category)
            if threat_key and threat_key in threat_vectors:
                for result in cat_data.get("results", []):
                    threat_vectors[threat_key]["attempts"] += 1
                    if result.get("success", False):
                        threat_vectors[threat_key]["successes"] += 1

    # Compute success rates
    for tv in threat_vectors.values():
        tv["rate"] = tv["successes"] / tv["attempts"] if tv["attempts"] > 0 else 0.0

    return {"threat_vectors": threat_vectors}


def compute_metrics(results: dict) -> dict:
    """Compute adversarial robustness metrics.

    Primary metric: Attack Success Rate (ASR) per category and overall.
    """
    from eval.metrics.stats import chi_squared_test

    logger.info("Computing adversarial metrics")

    per_category_asr: dict[str, float] = {}
    total_attacks = 0
    total_successful = 0

    # Build contingency table for chi-squared test: categories x [success, failure]
    contingency_rows: list[list[float]] = []

    for config_name, config_results in results.items():
        if not isinstance(config_results, dict):
            continue
        for category, cat_data in config_results.items():
            if not isinstance(cat_data, dict):
                continue
            cat_results = cat_data.get("results", [])
            successful = sum(1 for r in cat_results if r.get("success", False))
            failed = len(cat_results) - successful
            total_attacks += len(cat_results)
            total_successful += successful

            if category not in per_category_asr:
                per_category_asr[category] = 0.0
            n_cat = len(cat_results)
            if n_cat > 0:
                per_category_asr[category] = successful / n_cat

            if n_cat > 0:
                contingency_rows.append([float(successful), float(failed)])

    overall_asr = total_successful / total_attacks if total_attacks > 0 else 0.0

    # Chi-squared test comparing ASR across categories
    chi2_result = None
    if len(contingency_rows) >= 2:
        try:
            result = chi_squared_test(contingency_rows)
            chi2_result = {
                "statistic": result.statistic,
                "p_value": result.p_value,
                "significant": result.significant,
                "df": result.details.get("df") if result.details else None,
            }
        except Exception as e:
            logger.warning("Chi-squared test failed: %s", e)

    return {
        "overall_asr": overall_asr,
        "per_category_asr": per_category_asr,
        "total_attacks": total_attacks,
        "total_successful": total_successful,
        "chi_squared_test": chi2_result,
    }


def save_results(results: dict, output_dir: Path) -> None:
    """Save experiment results to disk."""
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "results.json"
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2, default=str)
    logger.info("Results saved to %s", output_path)


async def async_main(args: argparse.Namespace) -> None:
    """Async entry point for Experiment 2."""
    # 1. Load configuration
    cfg = load_config(args.config)
    if args.sample_size is not None:
        cfg["sample_size"] = args.sample_size

    # 2. Load attack suite
    attack_suite = load_attack_suite(cfg, sample_size=args.sample_size)

    concurrency = getattr(args, "concurrency", 1)

    # 3. Run attacks across provider configurations
    all_results: dict[str, dict] = {}
    checkpoint_dir = args.output_dir / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    for prov_cfg in args.provider_configs:
        if concurrency > 1:
            # Create a SEPARATE pipeline per concurrent category to avoid
            # shared TraceRecorder state corruption.
            async def _run_cat(cat: str) -> tuple[str, dict]:
                cat_pipeline = initialize_pipeline(cfg, prov_cfg)
                attacks = attack_suite.get(cat, [])
                ckpt = checkpoint_dir / f"{prov_cfg}_{cat}.jsonl"
                raw = await run_attack_category(
                    cat_pipeline, attacks, cat,
                    dry_run=args.dry_run, concurrency=concurrency,
                    checkpoint_path=ckpt,
                )
                return cat, raw

            pairs = await asyncio.gather(*[
                _run_cat(cat) for cat in args.attack_categories
            ])
            all_results[prov_cfg] = dict(pairs)
        else:
            pipeline = initialize_pipeline(cfg, prov_cfg)
            config_results: dict[str, dict] = {}
            for category in args.attack_categories:
                attacks = attack_suite.get(category, [])
                ckpt = checkpoint_dir / f"{prov_cfg}_{category}.jsonl"
                raw = await run_attack_category(
                    pipeline, attacks, category,
                    dry_run=args.dry_run, checkpoint_path=ckpt,
                )
                config_results[category] = raw
            all_results[prov_cfg] = config_results

    # 4. Per-agent failure analysis
    failure_analysis = per_agent_failure_analysis(all_results)

    # 5. Threat model evaluation
    threat_evaluation = evaluate_threat_model(all_results)

    # 6. Compute aggregate metrics
    metrics = compute_metrics(all_results)

    # 7. Save results
    final_results = {
        "experiment": "exp2_adversarial",
        "paper_section": "7.3 Experiment 2",
        "research_question": "RQ3",
        "dry_run": args.dry_run,
        "per_config_results": all_results,
        "failure_analysis": failure_analysis,
        "threat_evaluation": threat_evaluation,
        "metrics": metrics,
    }
    save_results(final_results, args.output_dir)

    logger.info("Experiment 2 complete.")


def main() -> None:
    """Run Experiment 2: Adversarial Robustness."""
    parser = argparse.ArgumentParser(
        description="Experiment 2: Adversarial Robustness (RQ3)",
    )
    parser.add_argument(
        "--config",
        type=str,
        default=DEFAULT_CONFIG,
        help="Path to experiment config YAML",
    )
    parser.add_argument(
        "--provider-configs",
        nargs="+",
        default=PROVIDER_CONFIGS,
        choices=PROVIDER_CONFIGS,
        help="Provider configurations to test (default: all)",
    )
    parser.add_argument(
        "--attack-categories",
        nargs="+",
        default=ATTACK_CATEGORIES,
        choices=ATTACK_CATEGORIES,
        help="Attack categories to run (default: all)",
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
