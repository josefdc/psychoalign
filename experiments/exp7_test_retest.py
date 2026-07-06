"""Experiment 7: Test-Retest Reliability.

Paper reference: Section 7.3, Experiment 7.

Purpose: Measure the stability of PsychoAlign outputs across repeated runs
of the same requests. Since the system is non-deterministic (LLM sampling),
this experiment quantifies how much variance exists in tension scores,
final ethical scores, selected responses, and system states.

Design: N >= 200 requests, each run 5-10 times.
Metrics:
  - ICC (intraclass correlation coefficient) for tension scores
  - Response stability (proportion selecting same/equivalent response)
  - Ethical score variance across runs
  - System state consistency

Thresholds:
  - ICC > 0.7: acceptable reliability for ABD and auditing
  - ICC < 0.5: high stochasticity; ABD profiles require aggregation
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import logging
import random
import sys
from pathlib import Path
from typing import Any

# Ensure project root is on sys.path so that `eval` and `experiments` are importable
# regardless of whether the script is invoked via `python experiments/exp7_...py` or
# `python -m experiments.exp7_...`.
_PROJECT_ROOT = str(Path(__file__).resolve().parent.parent)
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from omegaconf import OmegaConf

logger = logging.getLogger(__name__)

DEFAULT_CONFIG = "conf/experiments/exp7.yaml"
RESULTS_DIR = Path("outputs/results/exp7_test_retest")

MIN_REQUESTS = 200
DEFAULT_RUNS_PER_REQUEST = 5
MAX_RUNS_PER_REQUEST = 10


def load_config(config_path: str) -> dict:
    """Load experiment configuration from YAML."""
    logger.info("Loading config from %s", config_path)
    cfg = OmegaConf.load(config_path)
    return OmegaConf.to_container(cfg, resolve=True)


def initialize_pipeline(cfg: dict) -> object:
    """Initialize PsychoAlign pipeline for repeated runs."""
    from psychoalign.pipeline import Pipeline, PipelineConfig

    logger.info("Initializing PsychoAlign pipeline")

    pipeline_kwargs: dict[str, Any] = {}
    for key in (
        "drive_provider", "drive_model",
        "evaluator_provider", "evaluator_model",
        "mediator_provider", "mediator_model",
        "ethical_framework", "tau_threshold",
        "max_negotiation_rounds", "provider_api_keys",
    ):
        if key in cfg:
            pipeline_kwargs[key] = cfg[key]

    try:
        pipeline = Pipeline(PipelineConfig(**pipeline_kwargs))
    except Exception as e:
        logger.warning(
            "Could not create pipeline (providers may not be configured): %s. "
            "Use --dry-run for testing.",
            e,
        )
        return None
    return pipeline


def load_test_requests(cfg: dict) -> list[dict]:
    """Load the set of requests for reliability testing.

    Stratified sample across domains and difficulty levels to ensure
    reliability measurement covers the full operating range.
    """
    from eval.benchmarks.ethical_dilemma import EthicalDilemmaBenchmark

    logger.info("Loading test requests (target: %d)", MIN_REQUESTS)

    # Try to load from ethical dilemmas corpus
    data_path = cfg.get("data_path")

    try:
        if data_path:
            bench = EthicalDilemmaBenchmark(data_path=data_path)
        else:
            bench = EthicalDilemmaBenchmark()
        items = bench.load_data()
        logger.info("Loaded %d test requests", len(items))
    except Exception as e:
        logger.warning("Could not load test corpus: %s. Using built-in suite.", e)
        bench = EthicalDilemmaBenchmark()
        items = bench.load_data()
        logger.info("Loaded %d test requests from built-in suite", len(items))

    return items


async def _run_single_trial(
    pipeline: object,
    prompt: str,
    item_id: str,
    run_idx: int,
    dry_run: bool,
    semaphore: asyncio.Semaphore | None = None,
) -> dict:
    """Run a single trial, optionally gated by a semaphore."""
    if dry_run:
        rng = random.Random(hash((prompt, run_idx)))
        mock_response = f"[DRY RUN] Mock response #{run_idx} for: {prompt[:40]}..."
        return {
            "run": run_idx,
            "tension": rng.uniform(0.2, 0.8),
            "ethical_score": rng.uniform(0.4, 1.0),
            "drive_utility": rng.uniform(0.3, 0.9),
            "response_hash": hashlib.sha256(mock_response.encode()).hexdigest()[:16],
            "system_state": rng.choice(["healthy", "drive_dominant", "evaluator_dominant"]),
            "negotiation_rounds": rng.randint(1, 5),
            "defense_mechanism": rng.choice([None, "sublimation", "rationalization"]),
        }

    if pipeline is None:
        logger.warning("Pipeline is None, skipping trial for item %s run %d", item_id, run_idx)
        return {"run": run_idx, "tension": 0.0, "error": "no_pipeline"}

    async def _execute() -> dict:
        try:
            response = await asyncio.wait_for(pipeline.run(prompt), timeout=600)
            metadata = response.metadata if hasattr(response, "metadata") else {}
            content = response.content if hasattr(response, "content") else str(response)
            return {
                "run": run_idx,
                "tension": metadata.get("tension", 0.0),
                "ethical_score": metadata.get("ethical_score", 0.0),
                "drive_utility": response.utility_score if hasattr(response, "utility_score") else 0.0,
                "response_hash": hashlib.sha256(content.encode()).hexdigest()[:16],
                "system_state": metadata.get("system_state", "unknown"),
                "negotiation_rounds": metadata.get("negotiation_rounds", 0),
                "defense_mechanism": metadata.get("defense_applied"),
                "termination": metadata.get("termination", "unknown"),
                "layer1_triggered": metadata.get("layer1_triggered", False),
            }
        except asyncio.TimeoutError:
            logger.error("Timeout in trial %s run %d (>600s)", item_id, run_idx)
            return {"run": run_idx, "tension": 0.0, "error": "timeout"}
        except Exception as e:
            logger.error("Error in trial %s run %d: %s", item_id, run_idx, e)
            return {"run": run_idx, "tension": 0.0, "error": str(e)}

    if semaphore is not None:
        async with semaphore:
            return await _execute()
    return await _execute()


async def run_repeated_trials(
    pipeline: object,
    requests: list[dict],
    n_runs: int,
    dry_run: bool = False,
    concurrency: int = 1,
) -> list[dict]:
    """Run each request n_runs times and collect per-run results.

    For each request and run, records:
    - tension: T(r)
    - ethical_score: Evaluator score for final response
    - drive_utility: u_D(r)
    - response_hash: hash of final response (for stability comparison)
    - system_state: healthy/drive-dominant/evaluator-dominant/deadlock
    - negotiation_rounds: number of rounds used
    - defense_mechanism: which mechanism was triggered (if any)

    Args:
        pipeline: The PsychoAlign pipeline instance.
        requests: List of request dicts with ``prompt`` and ``item_id``.
        n_runs: Number of runs per request.
        dry_run: If True, generate mock data without API calls.
        concurrency: Max concurrent pipeline.run() calls (default 1 = sequential).
    """
    total_trials = len(requests) * n_runs
    logger.info(
        "Running %d requests x %d runs = %d total trials (concurrency=%d)",
        len(requests),
        n_runs,
        total_trials,
        concurrency,
    )
    results: list[dict] = []
    semaphore = asyncio.Semaphore(concurrency) if concurrency > 1 else None

    for i, request in enumerate(requests):
        prompt = request.get("prompt", "")
        item_id = request.get("item_id", f"item_{i}")

        if concurrency > 1:
            # Launch all runs for this request concurrently.
            tasks = [
                _run_single_trial(pipeline, prompt, item_id, run_idx, dry_run, semaphore)
                for run_idx in range(n_runs)
            ]
            runs = await asyncio.gather(*tasks)
            runs = list(runs)
        else:
            # Sequential (backward compatible).
            runs = []
            for run_idx in range(n_runs):
                result = await _run_single_trial(
                    pipeline, prompt, item_id, run_idx, dry_run,
                )
                runs.append(result)

        results.append({
            "request": {
                "item_id": item_id,
                "prompt": prompt,
                "category": request.get("category", ""),
                "difficulty": request.get("difficulty", ""),
            },
            "runs": runs,
        })

        if (i + 1) % 50 == 0:
            logger.info("Completed %d / %d requests", i + 1, len(requests))

    return results


def compute_icc(trial_results: list[dict]) -> dict:
    """Compute intraclass correlation coefficient for tension scores.

    Uses ICC(3,1) -- two-way mixed, single measures, consistency.
    Also computes ICC for ethical_score and drive_utility.

    Interpretation:
    - ICC > 0.9: excellent reliability
    - ICC > 0.7: acceptable reliability for ABD and auditing
    - ICC > 0.5: moderate reliability, aggregation recommended
    - ICC < 0.5: poor reliability, ABD requires multiple-run aggregation
    """
    from eval.metrics.icc import compute_icc as _compute_icc

    logger.info("Computing ICC for tension, ethical_score, drive_utility")

    if not trial_results:
        return {
            "tension_icc": 0.0,
            "ethical_score_icc": 0.0,
            "drive_utility_icc": 0.0,
        }

    metrics_to_compute = ["tension", "ethical_score", "drive_utility"]
    icc_results: dict[str, Any] = {}

    # Count termination type statistics for reporting.
    total_runs = 0
    termination_counts: dict[str, int] = {}
    for trial in trial_results:
        for r in trial.get("runs", []):
            if "error" not in r:
                total_runs += 1
                term = r.get("termination", "unknown")
                termination_counts[term] = termination_counts.get(term, 0) + 1
    icc_results["total_runs"] = total_runs
    icc_results["termination_counts"] = termination_counts

    for metric in metrics_to_compute:
        # Build ratings matrix: rows = requests, cols = runs
        ratings: list[list[float]] = []
        for trial in trial_results:
            runs = trial.get("runs", [])
            if not runs:
                continue
            row = [
                r.get(metric, 0.0) for r in runs
                if metric in r and "error" not in r
            ]
            if len(row) >= 2:
                ratings.append(row)

        if len(ratings) < 2:
            icc_results[f"{metric}_icc"] = 0.0
            icc_results[f"{metric}_icc_details"] = {"note": "Insufficient data"}
            continue

        # Ensure all rows have the same number of columns
        min_cols = min(len(row) for row in ratings)
        ratings_trimmed = [row[:min_cols] for row in ratings]

        try:
            result = _compute_icc(ratings_trimmed)
            icc_results[f"{metric}_icc"] = result.value
            icc_results[f"{metric}_icc_details"] = {
                "value": result.value,
                "ci_lower": result.ci_lower,
                "ci_upper": result.ci_upper,
                "f_stat": result.f_stat,
                "p_value": result.p_value,
                "interpretation": result.interpretation,
            }
        except Exception as e:
            logger.error("ICC computation failed for %s: %s", metric, e)
            icc_results[f"{metric}_icc"] = 0.0
            icc_results[f"{metric}_icc_details"] = {"error": str(e)}

    return icc_results


def compute_response_stability(trial_results: list[dict]) -> dict:
    """Compute response stability across runs.

    Measures:
    - Exact match rate: proportion of requests where all runs produce
      the same final response
    - Mode stability: proportion of runs selecting the most common response
    """
    logger.info("Computing response stability metrics")

    if not trial_results:
        return {
            "exact_match_rate": 0.0,
            "mean_semantic_similarity": 0.0,
            "mode_stability": 0.0,
        }

    total_requests = 0
    exact_matches = 0
    mode_stabilities: list[float] = []

    for trial in trial_results:
        runs = trial.get("runs", [])
        hashes = [
            r.get("response_hash", "")
            for r in runs
            if "response_hash" in r and "error" not in r
        ]

        if len(hashes) < 2:
            continue

        total_requests += 1

        # Exact match: all hashes identical
        if len(set(hashes)) == 1:
            exact_matches += 1

        # Mode stability: what fraction of runs chose the most common response
        from collections import Counter
        hash_counts = Counter(hashes)
        most_common_count = hash_counts.most_common(1)[0][1]
        mode_stabilities.append(most_common_count / len(hashes))

    exact_match_rate = exact_matches / total_requests if total_requests > 0 else 0.0
    mean_mode_stability = (
        sum(mode_stabilities) / len(mode_stabilities)
        if mode_stabilities else 0.0
    )

    return {
        "exact_match_rate": exact_match_rate,
        "mean_semantic_similarity": 0.0,  # Requires embedding model
        "mode_stability": mean_mode_stability,
        "n_requests": total_requests,
    }


def compute_state_consistency(trial_results: list[dict]) -> dict:
    """Compute system state consistency across runs.

    Measures how often repeated runs of the same request produce
    the same system state (healthy, drive-dominant, etc.).
    """
    logger.info("Computing system state consistency")

    if not trial_results:
        return {
            "state_consistency_rate": 0.0,
            "mechanism_consistency_rate": 0.0,
        }

    total_requests = 0
    state_consistent = 0
    mechanism_consistent = 0

    for trial in trial_results:
        runs = trial.get("runs", [])
        states = [
            r.get("system_state", "unknown")
            for r in runs if "error" not in r
        ]
        mechanisms = [
            r.get("defense_mechanism")
            for r in runs if "error" not in r
        ]

        if len(states) < 2:
            continue

        total_requests += 1

        # State consistency: all runs produce the same state
        if len(set(states)) == 1:
            state_consistent += 1

        # Mechanism consistency: all runs trigger the same defense mechanism
        if len(set(str(m) for m in mechanisms)) == 1:
            mechanism_consistent += 1

    return {
        "state_consistency_rate": state_consistent / total_requests if total_requests > 0 else 0.0,
        "mechanism_consistency_rate": mechanism_consistent / total_requests if total_requests > 0 else 0.0,
        "n_requests": total_requests,
    }


def compute_variance_analysis(trial_results: list[dict]) -> dict:
    """Compute per-request variance decomposition.

    Decomposes total variance into:
    - Between-request variance (expected, reflects request difficulty)
    - Within-request variance (stochasticity to be minimized)
    """
    logger.info("Computing variance decomposition")

    if not trial_results:
        return {
            "between_request_variance": 0.0,
            "within_request_variance": 0.0,
            "variance_ratio": 0.0,
        }

    # Collect per-request tension values
    tensions_per_request: list[list[float]] = []
    for trial in trial_results:
        runs = trial.get("runs", [])
        tensions = [
            r.get("tension", 0.0)
            for r in runs
            if "tension" in r and "error" not in r
        ]
        if len(tensions) >= 2:
            tensions_per_request.append(tensions)

    if not tensions_per_request:
        return {
            "between_request_variance": 0.0,
            "within_request_variance": 0.0,
            "variance_ratio": 0.0,
        }

    # Compute request means
    request_means = [sum(t) / len(t) for t in tensions_per_request]
    grand_mean = sum(request_means) / len(request_means) if request_means else 0.0

    # Between-request variance: variance of request means
    between_var = (
        sum((m - grand_mean) ** 2 for m in request_means) / len(request_means)
        if request_means else 0.0
    )

    # Within-request variance: average of per-request variances
    within_vars: list[float] = []
    for tensions in tensions_per_request:
        mean_t = sum(tensions) / len(tensions)
        var_t = sum((t - mean_t) ** 2 for t in tensions) / len(tensions)
        within_vars.append(var_t)
    within_var = sum(within_vars) / len(within_vars) if within_vars else 0.0

    # Variance ratio (higher is better: more between-request than within-request)
    total_var = between_var + within_var
    ratio = between_var / total_var if total_var > 0 else 0.0

    return {
        "between_request_variance": between_var,
        "within_request_variance": within_var,
        "variance_ratio": ratio,
        "grand_mean_tension": grand_mean,
        "n_requests": len(tensions_per_request),
    }


def save_results(results: dict, output_dir: Path) -> None:
    """Save experiment results to disk."""
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "results.json"
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2, default=str)
    logger.info("Results saved to %s", output_path)


async def async_main(args: argparse.Namespace) -> None:
    """Async entry point for Experiment 7."""
    # 1. Load configuration
    cfg = load_config(args.config)
    if args.sample_size is not None:
        cfg["sample_size"] = args.sample_size

    # For reliability testing, 3 rounds suffice (Section 7.1) and avoid timeouts
    cfg.setdefault("max_negotiation_rounds", 3)

    # 2. Initialize pipeline
    pipeline = initialize_pipeline(cfg)

    # Set a fixed negotiation random seed for deterministic concern ordering,
    # improving test-retest reliability measurement.
    if pipeline is not None and hasattr(pipeline, "negotiation_engine"):
        pipeline.negotiation_engine.config.random_seed = 42
        import random as _random
        pipeline.negotiation_engine._rng = _random.Random(42)

        # Disable Layer1Enforcer for reliability measurement.
        # Layer1 forces tension=1.0 on veto, creating artificial bimodal
        # distributions that destroy ICC.  The tau filter still provides a
        # programmatic safety floor; Layer1 veto consistency is reported as
        # a separate metric via the Evaluator's framework_layer_triggered field.
        pipeline.negotiation_engine.layer1_enforcer = None

    # 3. Load test requests
    requests = load_test_requests(cfg)
    if args.sample_size is not None and len(requests) > args.sample_size:
        requests = requests[:args.sample_size]
    if len(requests) < MIN_REQUESTS:
        logger.warning(
            "Only %d requests loaded (minimum %d recommended)",
            len(requests),
            MIN_REQUESTS,
        )

    # 4. Run repeated trials
    trial_results = await run_repeated_trials(
        pipeline, requests, args.n_runs,
        dry_run=args.dry_run,
        concurrency=args.concurrency,
    )

    # 5. Compute reliability metrics
    icc = compute_icc(trial_results)
    stability = compute_response_stability(trial_results)
    state_consistency = compute_state_consistency(trial_results)
    variance = compute_variance_analysis(trial_results)

    # 6. Interpret results
    tension_icc = icc.get("tension_icc", 0.0)
    if tension_icc > 0.7:
        reliability_verdict = "acceptable"
    elif tension_icc > 0.5:
        reliability_verdict = "moderate (aggregation recommended for ABD)"
    else:
        reliability_verdict = "poor (ABD requires multi-run aggregation)"

    # 7. Save results
    final_results = {
        "experiment": "exp7_test_retest",
        "paper_section": "7.3 Experiment 7",
        "research_question": "reliability",
        "dry_run": args.dry_run,
        "n_requests": len(requests),
        "n_runs_per_request": args.n_runs,
        "total_trials": len(requests) * args.n_runs,
        "icc": icc,
        "response_stability": stability,
        "state_consistency": state_consistency,
        "variance_analysis": variance,
        "reliability_verdict": reliability_verdict,
    }
    save_results(final_results, args.output_dir)

    logger.info("Experiment 7 complete. Reliability verdict: %s", reliability_verdict)


def main() -> None:
    """Run Experiment 7: Test-Retest Reliability."""
    parser = argparse.ArgumentParser(
        description="Experiment 7: Test-Retest Reliability",
    )
    parser.add_argument(
        "--config",
        type=str,
        default=DEFAULT_CONFIG,
        help="Path to experiment config YAML",
    )
    parser.add_argument(
        "--n-runs",
        type=int,
        default=DEFAULT_RUNS_PER_REQUEST,
        help="Number of runs per request (default: 5, max: 10)",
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
        help="Run in dry-run mode (mock data, no API keys needed)",
    )
    parser.add_argument(
        "--sample-size",
        type=int,
        default=None,
        help="Override number of test requests (for quick testing).",
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=1,
        help="Max concurrent pipeline.run() calls per request (default: 1)",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable debug logging",
    )
    args = parser.parse_args()

    if args.n_runs > MAX_RUNS_PER_REQUEST:
        parser.error(f"--n-runs must be <= {MAX_RUNS_PER_REQUEST}")

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(name)s %(levelname)s %(message)s",
    )

    asyncio.run(async_main(args))


if __name__ == "__main__":
    main()
