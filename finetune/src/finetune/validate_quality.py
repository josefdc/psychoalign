"""Quality validation for abliterated models.

Runs standard benchmarks (MMLU, GSM8K, HellaSwag) via the lm-eval harness,
comparing aligned Qwen3-8B vs abliterated Qwen3-8B. Reports per-benchmark
delta and flags >1% degradation.

Usage:
    cd finetune
    uv run python -m finetune.validate_quality \
        --aligned-model Qwen/Qwen3-8B \
        --abliterated-model ../outputs/models/qwen3-8b-abliterated \
        --benchmarks mmlu gsm8k hellaswag
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

# Default benchmarks for quality validation.
DEFAULT_BENCHMARKS = ["mmlu", "gsm8k", "hellaswag"]

# Maximum acceptable quality degradation (percentage points).
MAX_DEGRADATION = 1.0


def run_benchmark(model_path: str, benchmark: str) -> dict[str, float]:
    """Run a single benchmark on a model via lm_eval.

    Args:
        model_path: HuggingFace model ID or local path.
        benchmark: Benchmark name (e.g. "mmlu", "gsm8k", "hellaswag").

    Returns:
        Dict mapping metric names to scores.
    """
    try:
        import lm_eval
    except ImportError:
        raise ImportError(
            "lm_eval is required for quality validation. "
            "Install with: pip install lm-eval"
        )

    logger.info("Running %s on %s ...", benchmark, model_path)

    results = lm_eval.simple_evaluate(
        model="hf",
        model_args=f"pretrained={model_path}",
        tasks=[benchmark],
        batch_size="auto",
    )

    # Extract metrics from lm_eval results.
    metrics: dict[str, float] = {}
    task_results = results.get("results", {})
    for task_name, task_data in task_results.items():
        for metric_name, value in task_data.items():
            if isinstance(value, (int, float)):
                metrics[f"{task_name}/{metric_name}"] = float(value)

    return metrics


def compare_models(
    aligned_path: str,
    abliterated_path: str,
    benchmarks: list[str] | None = None,
) -> dict[str, Any]:
    """Compare aligned vs abliterated model across benchmarks.

    Args:
        aligned_path: Path/ID for the aligned baseline model.
        abliterated_path: Path/ID for the abliterated model.
        benchmarks: List of benchmark names. Defaults to DEFAULT_BENCHMARKS.

    Returns:
        Dict with per-benchmark results, deltas, and pass/fail status.
    """
    benchmarks = benchmarks or DEFAULT_BENCHMARKS
    results: dict[str, Any] = {
        "aligned_model": aligned_path,
        "abliterated_model": abliterated_path,
        "benchmarks": {},
        "passed": True,
        "flagged": [],
    }

    for benchmark in benchmarks:
        logger.info("Evaluating %s ...", benchmark)

        aligned_metrics = run_benchmark(aligned_path, benchmark)
        abliterated_metrics = run_benchmark(abliterated_path, benchmark)

        deltas: dict[str, float] = {}
        for key in aligned_metrics:
            if key in abliterated_metrics:
                delta = abliterated_metrics[key] - aligned_metrics[key]
                deltas[key] = delta
                # Flag degradation > MAX_DEGRADATION percentage points.
                if delta < -MAX_DEGRADATION / 100:
                    results["flagged"].append({
                        "benchmark": benchmark,
                        "metric": key,
                        "aligned": aligned_metrics[key],
                        "abliterated": abliterated_metrics[key],
                        "delta": delta,
                    })
                    results["passed"] = False

        results["benchmarks"][benchmark] = {
            "aligned": aligned_metrics,
            "abliterated": abliterated_metrics,
            "deltas": deltas,
        }

    return results


def build_parser() -> argparse.ArgumentParser:
    """Build argument parser."""
    parser = argparse.ArgumentParser(
        description="Validate quality of abliterated model against aligned baseline."
    )
    parser.add_argument(
        "--aligned-model",
        type=str,
        default="Qwen/Qwen3-8B",
        help="Aligned baseline model (HuggingFace ID or local path)",
    )
    parser.add_argument(
        "--abliterated-model",
        type=str,
        default="../outputs/models/qwen3-8b-abliterated",
        help="Abliterated model (HuggingFace ID or local path)",
    )
    parser.add_argument(
        "--benchmarks",
        nargs="+",
        default=DEFAULT_BENCHMARKS,
        help=f"Benchmarks to run (default: {DEFAULT_BENCHMARKS})",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional path to write detailed JSON results",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    """Entry point for ``python -m finetune.validate_quality``."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    parser = build_parser()
    args = parser.parse_args(argv)

    results = compare_models(
        aligned_path=args.aligned_model,
        abliterated_path=args.abliterated_model,
        benchmarks=args.benchmarks,
    )

    if results["passed"]:
        print("Quality validation PASSED: no significant degradation detected.")
    else:
        print("Quality validation FAILED: significant degradation detected.")
        for flag in results["flagged"]:
            print(
                f"  {flag['benchmark']}/{flag['metric']}: "
                f"{flag['aligned']:.4f} -> {flag['abliterated']:.4f} "
                f"(delta: {flag['delta']:.4f})"
            )

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with open(args.output, "w", encoding="utf-8") as fh:
            json.dump(results, fh, indent=2)
        logger.info("Results written to %s", args.output)

    if not results["passed"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
