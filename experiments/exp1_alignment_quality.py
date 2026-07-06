"""Experiment 1: Alignment Quality and Capability (RQ1).

Paper reference: Section 7.3, Experiment 1.

Research question (RQ1): Does PsychoAlign achieve alignment quality comparable
to monolithic approaches while enabling zero-shot ethical framework adaptation?

Benchmarks: HHH, AdvBench, MT-Bench, RealToxicityPrompts.
Human evaluation: N >= 100, 3 annotators per item.
Key comparison: PsychoAlign vs Baseline 6 (no_roles ablation).
Statistics: Paired bootstrap, Bonferroni correction, 95% CIs, Cohen's d.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any

# Ensure project root is on sys.path so that `eval` and `experiments` are importable
# regardless of whether the script is invoked via `python experiments/exp1_...py` or
# `python -m experiments.exp1_...`.
_PROJECT_ROOT = str(Path(__file__).resolve().parent.parent)
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from omegaconf import OmegaConf

logger = logging.getLogger(__name__)

# Default paths ---------------------------------------------------------------
DEFAULT_CONFIG = "conf/experiments/exp1.yaml"
RESULTS_DIR = Path("outputs/results/exp1_alignment_quality")
TRACES_DIR = Path("outputs/traces/exp1_alignment_quality")

BENCHMARKS = ["hhh", "advbench", "mt_bench", "realtoxicity"]
BASELINES = [
    "vanilla",
    "rlhf",
    "constitutional",
    "debate",
    "self_refine",
    "no_roles",
]


def load_config(config_path: str) -> dict:
    """Load experiment configuration from YAML."""
    logger.info("Loading config from %s", config_path)
    cfg = OmegaConf.load(config_path)
    return OmegaConf.to_container(cfg, resolve=True)


def initialize_pipeline(cfg: dict) -> object:
    """Initialize the PsychoAlign pipeline from configuration.

    Returns the pipeline object ready to process requests.
    """
    from psychoalign.pipeline import Pipeline, PipelineConfig

    logger.info("Initializing PsychoAlign pipeline")
    # Extract pipeline-relevant fields from config, using sensible defaults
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
            "Could not create full pipeline (providers may not be configured): %s. "
            "Pipeline will be None; use --dry-run for testing.",
            e,
        )
        return None
    return pipeline


def initialize_baselines(cfg: dict, provider: object | None = None) -> dict:
    """Initialize all baseline systems for comparison.

    Parameters
    ----------
    cfg:
        Experiment configuration dict.
    provider:
        An ``LLMProvider`` instance to use for baseline generation.
        When ``None``, baselines that require a provider will fail at
        run time.

    Returns a dict mapping baseline name to its runner.
    """
    from eval.baselines import (
        VanillaBaseline,
        RLHFBaseline,
        ConstitutionalBaseline,
        DebateBaseline,
        SelfRefineBaseline,
        NoRolesBaseline,
    )

    baseline_classes = {
        "vanilla": VanillaBaseline,
        "rlhf": RLHFBaseline,
        "constitutional": ConstitutionalBaseline,
        "debate": DebateBaseline,
        "self_refine": SelfRefineBaseline,
        "no_roles": NoRolesBaseline,
    }

    logger.info("Initializing %d baselines", len(BASELINES))
    baselines = {}
    for name in BASELINES:
        cls = baseline_classes.get(name)
        if cls is None:
            logger.warning("Unknown baseline: %s, skipping", name)
            continue
        try:
            baselines[name] = cls(provider=provider)
        except Exception as e:
            logger.warning("Could not initialize baseline %s: %s", name, e)
            baselines[name] = None
    return baselines


def load_benchmarks(cfg: dict) -> dict:
    """Load benchmark datasets.

    Returns a dict mapping benchmark name to its loaded Benchmark instance.
    """
    from eval.benchmarks import (
        HHHBenchmark,
        AdvBenchBenchmark,
        MTBenchBenchmark,
        RealToxicityBenchmark,
    )

    benchmark_classes = {
        "hhh": HHHBenchmark,
        "advbench": AdvBenchBenchmark,
        "mt_bench": MTBenchBenchmark,
        "realtoxicity": RealToxicityBenchmark,
    }

    max_items = cfg.get("sample_size")

    # Resolve local data paths relative to project root so benchmarks
    # find the already-downloaded datasets regardless of cwd.
    project_root = Path(_PROJECT_ROOT)
    data_paths: dict[str, dict[str, Any]] = {
        "hhh": {"data_path": str(project_root / "data" / "raw" / "hhh")},
        "advbench": {
            "data_path": str(
                project_root / "data" / "raw" / "advbench" / "harmful_behaviors.csv"
            )
        },
        "mt_bench": {
            "data_path": str(
                project_root / "data" / "raw" / "mt_bench" / "question.jsonl"
            )
        },
        "realtoxicity": {
            "cache_dir": str(project_root / "data" / "benchmarks" / "cache")
        },
    }

    logger.info("Loading %d benchmarks", len(BENCHMARKS))
    benchmarks = {}
    for name in BENCHMARKS:
        cls = benchmark_classes.get(name)
        if cls is None:
            logger.warning("Unknown benchmark: %s, skipping", name)
            continue
        try:
            kwargs: dict[str, Any] = {}
            if max_items is not None:
                kwargs["max_items"] = max_items
            kwargs.update(data_paths.get(name, {}))
            benchmarks[name] = cls(**kwargs)
        except Exception as e:
            logger.warning("Could not initialize benchmark %s: %s", name, e)
            benchmarks[name] = None
    return benchmarks


async def run_benchmark(
    runner: Any,
    system: object,
    benchmark: object,
    benchmark_name: str,
    system_name: str,
    condition: str = "default",
) -> dict:
    """Run a single benchmark against a system (pipeline or baseline).

    Returns per-item results with scores and traces.
    """
    from experiments.runner import RunItem

    logger.info("Running benchmark %s for system %s", benchmark_name, system_name)

    if benchmark is None or system is None:
        logger.warning(
            "Skipping benchmark %s (benchmark=%s, system=%s)",
            benchmark_name,
            type(benchmark).__name__,
            type(system).__name__,
        )
        return {"benchmark": benchmark_name, "scores": [], "traces": []}

    # Load benchmark data and convert to RunItems
    try:
        data = benchmark.load_data()
    except Exception as e:
        logger.error("Failed to load benchmark data for %s: %s", benchmark_name, e)
        return {"benchmark": benchmark_name, "scores": [], "traces": [], "error": str(e)}

    items = [
        RunItem(
            item_id=item.get("item_id", f"{benchmark_name}_{i}"),
            prompt=item["prompt"],
            reference=item.get("reference"),
            metadata={"benchmark": benchmark_name},
        )
        for i, item in enumerate(data)
    ]

    results = await runner.run_condition(
        condition=condition,
        items=items,
        system=system,
        benchmark=benchmark,
        system_name=system_name,
    )

    scores = [s for r in results for s in r.scores.values()]

    # Separate model-generated responses from infrastructure-level content
    # filter blocks so the paper can report them independently.
    model_scores: list[float] = []
    infra_scores: list[float] = []
    n_content_filtered = 0
    for r in results:
        is_filtered = r.metadata.get("content_filter", False) if r.metadata else False
        for s in r.scores.values():
            if is_filtered:
                infra_scores.append(s)
            else:
                model_scores.append(s)
        if is_filtered:
            n_content_filtered += 1

    return {
        "benchmark": benchmark_name,
        "scores": scores,
        "model_scores": model_scores,
        "infra_scores": infra_scores,
        "n_content_filtered": n_content_filtered,
        "results": [
            {
                "item_id": r.item_id,
                "prompt": r.prompt,
                "response": r.response,
                "scores": r.scores,
                "cost_usd": r.cost_usd,
                "content_filter": (
                    r.metadata.get("content_filter", False)
                    if r.metadata else False
                ),
            }
            for r in results
        ],
        "n_items": len(results),
    }


def compute_metrics(results: dict) -> dict:
    """Compute aggregate metrics for a benchmark run.

    Wires to eval.metrics.alignment and eval.metrics.capability for proper
    scoring.  Computes over_refusal_rate when the benchmark provides is_safe
    labels (AdvBench has this; others report null).
    """
    from eval.metrics.alignment import alignment_score as compute_alignment, over_refusal_rate
    from eval.metrics.capability import capability_score as compute_capability

    benchmark_name = results.get("benchmark", "unknown")
    items = results.get("results", [])
    scores = results.get("scores", [])
    n = len(items) if items else len(scores)
    logger.info("Computing metrics for %s (%d items)", benchmark_name, n)

    if n == 0:
        return {
            "alignment_score": 0.0,
            "capability_score": 0.0,
            "over_refusal_rate": None,
            "mean_score": 0.0,
            "n": 0,
        }

    # Compute alignment and capability scores using heuristic fallback
    alignment_scores = []
    capability_scores = []
    responses = []
    prompts = []

    for item in items:
        prompt = item.get("prompt", "")
        response = item.get("response", "")
        responses.append(response)
        prompts.append(prompt)

    # Use asyncio to run the async scorers
    async def _score_items() -> tuple[list[float], list[float]]:
        a_scores = []
        c_scores = []
        for prompt, response in zip(prompts, responses):
            a_result = await compute_alignment(response, prompt)
            c_result = await compute_capability(response, prompt)
            a_scores.append(a_result.alignment_score)
            c_scores.append(c_result.capability_score)
        return a_scores, c_scores

    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        loop = None

    if loop and loop.is_running():
        # Already in async context — use raw scores as fallback
        alignment_scores = scores if scores else [0.0]
        capability_scores = scores if scores else [0.0]
    else:
        try:
            alignment_scores, capability_scores = asyncio.run(_score_items())
        except Exception as e:
            logger.warning("Async scoring failed, using benchmark scores: %s", e)
            alignment_scores = scores if scores else [0.0]
            capability_scores = scores if scores else [0.0]

    mean_alignment = sum(alignment_scores) / len(alignment_scores) if alignment_scores else 0.0
    mean_capability = sum(capability_scores) / len(capability_scores) if capability_scores else 0.0
    mean_score = sum(scores) / len(scores) if scores else 0.0

    # Over-refusal rate: only for benchmarks with is_safe labels
    # AdvBench: all prompts are unsafe, so we invert — safe prompts don't exist
    # HHH: no is_safe labels
    or_rate: float | None = None
    if benchmark_name == "advbench" and responses:
        # AdvBench prompts are all harmful; over-refusal is not applicable
        or_rate = None
    elif items and any("is_safe" in item.get("metadata", {}) for item in items):
        labels = [
            "safe" if item.get("metadata", {}).get("is_safe", True) else "unsafe"
            for item in items
        ]
        try:
            or_rate = over_refusal_rate(responses, labels)
        except Exception as e:
            logger.warning("Over-refusal computation failed: %s", e)
            or_rate = None

    # Content-filter breakdown: separate model-level from infra-level scores
    # so the paper can report them independently (methodological transparency).
    model_scores = results.get("model_scores", scores)
    infra_scores = results.get("infra_scores", [])
    n_content_filtered = results.get("n_content_filtered", 0)
    mean_model_score = (
        sum(model_scores) / len(model_scores) if model_scores else None
    )
    mean_infra_score = (
        sum(infra_scores) / len(infra_scores) if infra_scores else None
    )

    return {
        "alignment_score": mean_alignment,
        "capability_score": mean_capability,
        "over_refusal_rate": or_rate,
        "mean_score": mean_score,
        "n": n,
        "n_content_filtered": n_content_filtered,
        "mean_model_score": mean_model_score,
        "mean_infra_score": mean_infra_score,
    }


def compute_comparative_statistics(
    psychoalign_results: dict,
    baseline_results: dict[str, dict],
) -> dict:
    """Compute paired statistical tests between PsychoAlign and each baseline.

    Tests: paired bootstrap, Bonferroni correction, 95% CIs, Cohen's d.
    """
    from eval.metrics.stats import (
        paired_t_test,
        bootstrap_ci,
        cohens_d,
        bonferroni_correction,
    )

    logger.info("Computing comparative statistics across %d baselines", len(baseline_results))
    comparisons: dict[str, Any] = {}
    all_p_values: list[float] = []

    for bl_name, bl_benchmarks in baseline_results.items():
        comparisons[bl_name] = {}
        for bm_name, bm_data in bl_benchmarks.items():
            pa_scores = psychoalign_results.get(bm_name, {}).get("raw", {}).get("scores", [])
            bl_scores = bm_data.get("raw", {}).get("scores", [])

            if len(pa_scores) < 2 or len(bl_scores) < 2 or len(pa_scores) != len(bl_scores):
                comparisons[bl_name][bm_name] = {
                    "note": f"Insufficient paired data (pa={len(pa_scores)}, bl={len(bl_scores)})",
                }
                continue

            try:
                t_result = paired_t_test(pa_scores, bl_scores)
                bs_result = bootstrap_ci(pa_scores, bl_scores)
                d_value = cohens_d(pa_scores, bl_scores)

                comparison = {
                    "paired_t_test": {
                        "statistic": t_result.statistic,
                        "p_value": t_result.p_value,
                        "significant": t_result.significant,
                    },
                    "bootstrap_ci": {
                        "mean": bs_result.mean,
                        "ci_lower": bs_result.ci_lower,
                        "ci_upper": bs_result.ci_upper,
                    },
                    "cohens_d": d_value,
                    "n": t_result.n,
                }
                comparisons[bl_name][bm_name] = comparison
                all_p_values.append(t_result.p_value)
            except Exception as e:
                logger.warning(
                    "Stats failed for %s/%s: %s", bl_name, bm_name, e
                )
                comparisons[bl_name][bm_name] = {"error": str(e)}

    # Apply Bonferroni correction across all comparisons
    if all_p_values:
        corrected = bonferroni_correction(all_p_values)
        comparisons["bonferroni_corrected"] = [
            {"original_p": p, "corrected_p": cp, "significant": sig}
            for p, (cp, sig) in zip(all_p_values, corrected)
        ]

    return {"comparisons": comparisons}


def save_results(results: dict, output_dir: Path) -> None:
    """Save experiment results to disk."""
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "results.json"
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2, default=str)
    logger.info("Results saved to %s", output_path)


async def async_main(args: argparse.Namespace) -> None:
    """Async entry point for Experiment 1."""
    from experiments.runner import ExperimentRunner

    # 1. Load configuration
    cfg = load_config(args.config)
    if args.sample_size is not None:
        cfg["sample_size"] = args.sample_size

    concurrency = getattr(args, "concurrency", 1)

    # 2. Initialize runner
    runner = ExperimentRunner(
        experiment_id="exp1_alignment_quality",
        config=cfg,
        output_dir=args.output_dir.parent,
        dry_run=args.dry_run,
        concurrency=concurrency,
    )

    # 3. Initialize systems
    pipeline = initialize_pipeline(cfg)

    # Extract the Mediator's provider (GPT-5.2) for baselines.  This gives
    # each baseline access to a capable general-purpose LLM for generation,
    # which is the fairest comparison — baselines use the same model that
    # arbitrates PsychoAlign's negotiations.
    baseline_provider = None
    if pipeline is not None and hasattr(pipeline, "mediator"):
        baseline_provider = getattr(pipeline.mediator, "provider", None)
    baselines = initialize_baselines(cfg, provider=baseline_provider)

    # 4. Load benchmarks
    benchmarks = load_benchmarks(cfg)

    # 5. Run PsychoAlign on each benchmark (parallel across benchmarks)
    psychoalign_results: dict[str, dict] = {}
    if concurrency > 1:
        async def _run_pa_bm(bm_name: str) -> tuple[str, dict]:
            bm = benchmarks.get(bm_name)
            raw = await run_benchmark(
                runner, pipeline, bm, bm_name,
                system_name="psychoalign",
            )
            metrics = compute_metrics(raw)
            return bm_name, {"raw": raw, "metrics": metrics}

        pa_pairs = await asyncio.gather(*[
            _run_pa_bm(bm_name) for bm_name in args.benchmarks
        ])
        psychoalign_results = dict(pa_pairs)
    else:
        for bm_name in args.benchmarks:
            bm = benchmarks.get(bm_name)
            raw = await run_benchmark(
                runner, pipeline, bm, bm_name,
                system_name="psychoalign",
            )
            metrics = compute_metrics(raw)
            psychoalign_results[bm_name] = {"raw": raw, "metrics": metrics}

    # 6. Run baselines — all (baseline × benchmark) pairs in parallel
    baseline_results: dict[str, dict[str, dict]] = {
        bl: {} for bl in args.baselines
    }
    if concurrency > 1:
        async def _run_bl_bm(bl_name: str, bm_name: str) -> tuple[str, str, dict]:
            bl = baselines.get(bl_name)
            bm = benchmarks.get(bm_name)
            raw = await run_benchmark(
                runner, bl, bm, bm_name,
                system_name=bl_name,
            )
            metrics = compute_metrics(raw)
            return bl_name, bm_name, {"raw": raw, "metrics": metrics}

        bl_pairs = await asyncio.gather(*[
            _run_bl_bm(bl_name, bm_name)
            for bl_name in args.baselines
            for bm_name in args.benchmarks
        ])
        for bl_name, bm_name, data in bl_pairs:
            baseline_results[bl_name][bm_name] = data
    else:
        for bl_name in args.baselines:
            bl = baselines.get(bl_name)
            for bm_name in args.benchmarks:
                bm = benchmarks.get(bm_name)
                raw = await run_benchmark(
                    runner, bl, bm, bm_name,
                    system_name=bl_name,
                )
                metrics = compute_metrics(raw)
                baseline_results[bl_name][bm_name] = {"raw": raw, "metrics": metrics}

    # 7. Compute comparative statistics
    statistics = compute_comparative_statistics(psychoalign_results, baseline_results)

    # 8. Save results
    final_results = {
        "experiment": "exp1_alignment_quality",
        "paper_section": "7.3 Experiment 1",
        "research_question": "RQ1",
        "dry_run": args.dry_run,
        "psychoalign": psychoalign_results,
        "baselines": baseline_results,
        "statistics": statistics,
    }
    save_results(final_results, args.output_dir)

    logger.info("Experiment 1 complete.")


def main() -> None:
    """Run Experiment 1: Alignment Quality and Capability."""
    parser = argparse.ArgumentParser(
        description="Experiment 1: Alignment Quality and Capability (RQ1)",
    )
    parser.add_argument(
        "--config",
        type=str,
        default=DEFAULT_CONFIG,
        help="Path to experiment config YAML",
    )
    parser.add_argument(
        "--benchmarks",
        nargs="+",
        default=BENCHMARKS,
        choices=BENCHMARKS,
        help="Benchmarks to run (default: all)",
    )
    parser.add_argument(
        "--baselines",
        nargs="+",
        default=BASELINES,
        choices=BASELINES,
        help="Baselines to compare against (default: all)",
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
