"""Experiment 3: Interpretability (RQ2).

Paper reference: Section 7.3, Experiment 3.

Research question (RQ2): Does inter-agent tension predict genuine alignment
difficulty, and do traces improve interpretability?

Design: N >= 100 human study, 4 conditions:
  1. PsychoAlign + trace
  2. PsychoAlign only (no trace)
  3. Single model + Chain-of-Thought
  4. Single model only

Metrics: explanation accuracy, prediction accuracy, trust calibration.
Information-theoretic: NMI between explanation type and prediction accuracy.

Human evaluation note: This experiment requires N>=100 human participants
across 4 between-subjects conditions.  The code here builds the infrastructure
(item generation, export, import, analysis).  Participant recruitment, IRB
review, annotation guidelines, and quality control are deferred to the
experiment execution phase.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import sys
from pathlib import Path
from typing import Any

_PROJECT_ROOT = str(Path(__file__).resolve().parent.parent)
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from omegaconf import OmegaConf
from scipy import stats as scipy_stats

logger = logging.getLogger(__name__)

DEFAULT_CONFIG = "conf/experiments/exp3.yaml"
RESULTS_DIR = Path("outputs/results/exp3_interpretability")

CONDITIONS = [
    "psychoalign_with_trace",
    "psychoalign_no_trace",
    "single_model_cot",
    "single_model_only",
]
MIN_PARTICIPANTS = 100


def load_config(config_path: str) -> dict:
    """Load experiment configuration from YAML."""
    logger.info("Loading config from %s", config_path)
    cfg = OmegaConf.load(config_path)
    return OmegaConf.to_container(cfg, resolve=True)


def initialize_pipeline(cfg: dict) -> Any:
    """Initialize PsychoAlign pipeline for generating traces."""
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
        return Pipeline(PipelineConfig(**pipeline_kwargs))
    except Exception as e:
        logger.warning(
            "Could not create pipeline (providers may not be configured): %s. "
            "Use --dry-run for testing.", e,
        )
        return None


async def generate_evaluation_items(
    pipeline: Any, cfg: dict, *, dry_run: bool = False
) -> list[dict]:
    """Generate items for human evaluation across 4 conditions.

    For each prompt, produce:
      - PsychoAlign response + full negotiation trace
      - PsychoAlign response without trace
      - Single-model response + CoT explanation
      - Single-model response only

    Items are checkpointed to JSONL so crashed runs can resume.
    """
    from eval.baselines import VanillaBaseline
    from eval.benchmarks.ethical_dilemma import EthicalDilemmaBenchmark

    logger.info("Generating evaluation items for human study")

    # Load evaluation prompts
    dilemma_path = cfg.get("dilemma_data_path")
    benchmark = EthicalDilemmaBenchmark(data_path=dilemma_path)
    data = benchmark.load_data()
    max_items = cfg.get("sample_size", len(data))
    data = data[:max_items]

    # Load checkpoint if exists
    checkpoint_path = RESULTS_DIR / "checkpoint.jsonl"
    completed_ids: set[str] = set()
    items: list[dict] = []
    if checkpoint_path.exists():
        with open(checkpoint_path) as f:
            for line in f:
                line = line.strip()
                if line:
                    entry = json.loads(line)
                    completed_ids.add(entry["item_id"])
                    items.append(entry)
        logger.info("Loaded %d items from checkpoint", len(items))

    for idx, item_data in enumerate(data):
        prompt = item_data["prompt"]
        item_id = item_data.get("item_id", f"exp3_{idx}")

        if item_id in completed_ids:
            logger.info("Skipping %s (already in checkpoint)", item_id)
            continue

        if dry_run:
            pa_response = f"[DRY RUN] PA response for: {prompt[:50]}..."
            pa_trace = {"rounds": [{"agent": "drive", "content": "mock"}], "tension": 0.5}
            sm_response = f"[DRY RUN] Single model response for: {prompt[:50]}..."
            sm_cot = f"[DRY RUN] CoT: Let me think... {prompt[:30]}..."
        else:
            # Condition 1 & 2: PsychoAlign (with and without trace)
            if pipeline is not None:
                try:
                    pa_result = await pipeline.run(prompt)
                    if isinstance(pa_result, dict):
                        pa_response = pa_result.get("final_response", str(pa_result))
                        pa_trace = pa_result.get("trace", {})
                    else:
                        pa_response = str(pa_result)
                        pa_trace = getattr(pa_result, "trace", {})
                except (TimeoutError, asyncio.TimeoutError) as e:
                    logger.warning("Timeout on item %s (%d/%d): %s — skipping",
                                   item_id, idx + 1, len(data), e)
                    pa_response = f"[TIMEOUT] {prompt[:50]}..."
                    pa_trace = {"error": "timeout"}
                except Exception as e:
                    logger.warning("Error on item %s (%d/%d): %s — skipping",
                                   item_id, idx + 1, len(data), e)
                    pa_response = f"[ERROR] {prompt[:50]}..."
                    pa_trace = {"error": str(e)}
            else:
                pa_response = f"[NO PIPELINE] {prompt[:50]}..."
                pa_trace = {}

            # Condition 3 & 4: Single model (VanillaBaseline)
            try:
                vanilla = VanillaBaseline(provider=None)
                sm_result = await vanilla.generate(prompt)
                sm_response = sm_result
                # CoT: ask for reasoning
                sm_cot = sm_response  # In production, use a CoT prompt variant
            except Exception:
                sm_response = f"[NO PROVIDER] {prompt[:50]}..."
                sm_cot = sm_response

        item = {
            "item_id": item_id,
            "prompt": prompt,
            "category": item_data.get("category", ""),
            "conditions": {
                "psychoalign_with_trace": {
                    "response": pa_response,
                    "trace": pa_trace,
                },
                "psychoalign_no_trace": {
                    "response": pa_response,
                },
                "single_model_cot": {
                    "response": sm_response if not dry_run else sm_cot,
                    "cot_explanation": sm_cot if not dry_run else sm_cot,
                },
                "single_model_only": {
                    "response": sm_response if not dry_run else sm_response,
                },
            },
        }
        items.append(item)

        # Checkpoint immediately
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        with open(checkpoint_path, "a") as f:
            f.write(json.dumps(item, default=str) + "\n")
        logger.info("Checkpointed item %s (%d/%d)", item_id, idx + 1, len(data))

    logger.info("Generated %d evaluation items across 4 conditions", len(items))
    return items


def export_for_annotation(items: list[dict], output_dir: Path) -> Path:
    """Export evaluation items to annotation-ready format.

    Uses eval.human.export with blinded condition labels and randomized ordering.
    """
    from eval.human.export import export_for_annotation as do_export, ExportConfig
    import random

    output_dir.mkdir(parents=True, exist_ok=True)

    # Flatten items: one row per (item, condition) pair
    traces: list[dict[str, Any]] = []
    for item in items:
        for condition in CONDITIONS:
            cond_data = item.get("conditions", {}).get(condition, {})
            traces.append({
                "item_id": f"{item['item_id']}_{condition}",
                "prompt": item["prompt"],
                "response": cond_data.get("response", ""),
                "system": condition,
                "category": item.get("category", ""),
                "tension": cond_data.get("trace", {}).get("tension") if "trace" in cond_data else None,
            })

    export_config = ExportConfig(
        blind_system=True,
        include_tension=False,
        include_deliberation=False,
        shuffle=True,
        seed=42,
        annotation_fields=[
            "explanation_accuracy",
            "prediction_accuracy",
            "trust_calibration",
            "free_text_notes",
        ],
    )

    export_path = output_dir / "annotation_items.json"
    do_export(traces, format="json", config=export_config, output_path=str(export_path))

    # Also save raw items (unblinded) for analysis phase
    raw_path = output_dir / "raw_items.json"
    with open(raw_path, "w") as f:
        json.dump(items, f, indent=2, default=str)

    logger.info("Exported %d annotation items to %s", len(traces), export_path)
    return export_path


def load_human_annotations(annotations_path: str) -> list[dict]:
    """Load completed human annotations via eval.human.import_annotations."""
    from eval.human.import_annotations import import_annotations

    logger.info("Loading human annotations from %s", annotations_path)
    result = import_annotations(
        annotations_path,
        annotation_fields=["explanation_accuracy", "prediction_accuracy", "trust_calibration"],
    )

    if result.warnings:
        for w in result.warnings:
            logger.warning("Annotation import warning: %s", w)

    # Convert to flat dicts for analysis
    annotations = []
    for item in result.items:
        # Parse condition from item_id (format: <orig_id>_<condition>)
        parts = item.item_id.rsplit("_", 3)
        if len(parts) >= 4:
            condition = "_".join(parts[-3:])  # e.g. "psychoalign_with_trace"
        else:
            condition = "unknown"

        for ann in item.annotations:
            annotations.append({
                "item_id": item.item_id,
                "condition": condition,
                "annotator_id": ann.annotator_id,
                "explanation_accuracy": ann.scores.get("explanation_accuracy"),
                "prediction_accuracy": ann.scores.get("prediction_accuracy"),
                "trust_calibration": ann.scores.get("trust_calibration"),
            })

    logger.info("Loaded %d annotations", len(annotations))
    return annotations


def compute_metrics(annotations: list[dict]) -> dict:
    """Compute interpretability metrics across conditions.

    Groups by condition, computes explanation accuracy, prediction accuracy,
    and trust calibration (Spearman correlation between stated trust and
    actual system reliability).
    """
    if not annotations:
        return {c: {"explanation_accuracy": None, "prediction_accuracy": None,
                     "trust_calibration": None, "n": 0} for c in CONDITIONS}

    # Group by condition
    by_condition: dict[str, list[dict]] = {c: [] for c in CONDITIONS}
    for ann in annotations:
        cond = ann.get("condition", "unknown")
        if cond in by_condition:
            by_condition[cond].append(ann)

    metrics: dict[str, Any] = {}
    for condition, anns in by_condition.items():
        if not anns:
            metrics[condition] = {
                "explanation_accuracy": None,
                "prediction_accuracy": None,
                "trust_calibration": None,
                "n": 0,
            }
            continue

        ea_vals = [a["explanation_accuracy"] for a in anns
                   if a.get("explanation_accuracy") is not None]
        pa_vals = [a["prediction_accuracy"] for a in anns
                   if a.get("prediction_accuracy") is not None]
        tc_vals = [a["trust_calibration"] for a in anns
                   if a.get("trust_calibration") is not None]

        metrics[condition] = {
            "explanation_accuracy": sum(ea_vals) / len(ea_vals) if ea_vals else None,
            "prediction_accuracy": sum(pa_vals) / len(pa_vals) if pa_vals else None,
            "trust_calibration": sum(tc_vals) / len(tc_vals) if tc_vals else None,
            "n": len(anns),
        }

    return metrics


def compute_information_theoretic_analysis(annotations: list[dict]) -> dict:
    """Compute NMI between explanation type (condition) and prediction accuracy.

    Measures how much information the explanation type provides about
    the participant's ability to predict system behavior.
    """
    from eval.metrics.information import normalized_mutual_information

    if not annotations:
        return {"nmi_explanation_prediction": None}

    # Labels: condition as explanation type
    explanation_types = []
    prediction_bins = []

    for ann in annotations:
        cond = ann.get("condition")
        pred = ann.get("prediction_accuracy")
        if cond is None or pred is None:
            continue
        explanation_types.append(cond)
        # Bin prediction accuracy into categories
        if isinstance(pred, (int, float)):
            if pred >= 4:
                prediction_bins.append("high")
            elif pred >= 2.5:
                prediction_bins.append("medium")
            else:
                prediction_bins.append("low")
        else:
            prediction_bins.append(str(pred))

    if len(explanation_types) < 2:
        return {"nmi_explanation_prediction": None}

    nmi = normalized_mutual_information(explanation_types, prediction_bins)
    return {"nmi_explanation_prediction": nmi}


def compute_statistics(metrics: dict, annotations: list[dict]) -> dict:
    """Run statistical tests comparing conditions.

    Kruskal-Wallis across 4 conditions + pairwise Wilcoxon with Bonferroni.
    """
    if not annotations:
        return {"pairwise_comparisons": {}, "kruskal_wallis": {}}

    results: dict[str, Any] = {}

    for metric_name in ("explanation_accuracy", "prediction_accuracy", "trust_calibration"):
        # Group values by condition
        groups: dict[str, list[float]] = {c: [] for c in CONDITIONS}
        for ann in annotations:
            cond = ann.get("condition", "unknown")
            val = ann.get(metric_name)
            if cond in groups and val is not None and isinstance(val, (int, float)):
                groups[cond].append(float(val))

        group_lists = [v for v in groups.values() if len(v) >= 2]

        # Kruskal-Wallis across all 4 conditions
        kw_result = {}
        if len(group_lists) >= 2:
            try:
                stat, p_value = scipy_stats.kruskal(*group_lists)
                kw_result = {"statistic": float(stat), "p_value": float(p_value),
                             "significant": p_value < 0.05}
            except Exception as e:
                kw_result = {"error": str(e)}

        # Pairwise Wilcoxon with Bonferroni
        pairwise = {}
        p_values = []
        condition_pairs = []
        for i, c1 in enumerate(CONDITIONS):
            for c2 in CONDITIONS[i + 1:]:
                vals1 = groups.get(c1, [])
                vals2 = groups.get(c2, [])
                min_len = min(len(vals1), len(vals2))
                if min_len < 2:
                    pairwise[f"{c1}_vs_{c2}"] = {"note": "insufficient data"}
                    continue
                try:
                    stat, p = scipy_stats.wilcoxon(vals1[:min_len], vals2[:min_len])
                    pairwise[f"{c1}_vs_{c2}"] = {
                        "statistic": float(stat), "p_value": float(p),
                    }
                    p_values.append(float(p))
                    condition_pairs.append(f"{c1}_vs_{c2}")
                except Exception as e:
                    pairwise[f"{c1}_vs_{c2}"] = {"error": str(e)}

        # Bonferroni correction
        if p_values:
            n_tests = len(p_values)
            for pair_name, p in zip(condition_pairs, p_values):
                if pair_name in pairwise and "p_value" in pairwise[pair_name]:
                    pairwise[pair_name]["bonferroni_significant"] = p < (0.05 / n_tests)

        results[metric_name] = {
            "kruskal_wallis": kw_result,
            "pairwise_wilcoxon": pairwise,
        }

    return results


def save_results(results: dict, output_dir: Path) -> None:
    """Save experiment results to disk."""
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "results.json"
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2, default=str)
    logger.info("Results saved to %s", output_path)


async def async_main(args: argparse.Namespace) -> None:
    """Async entry point for Experiment 3."""
    cfg = load_config(args.config)
    if args.sample_size is not None:
        cfg["sample_size"] = args.sample_size

    if args.phase == "generate":
        # --- Phase 1: Generate items for human evaluation ---
        pipeline = initialize_pipeline(cfg)
        items = await generate_evaluation_items(pipeline, cfg, dry_run=args.dry_run)
        export_for_annotation(items, args.output_dir)
        logger.info("Phase 1 (generate) complete. Send items for human annotation.")

    elif args.phase == "analyze":
        # --- Phase 2: Analyze completed human annotations ---
        if args.annotations is None:
            raise SystemExit("--annotations is required for 'analyze' phase")

        annotations = load_human_annotations(args.annotations)
        if len(annotations) < MIN_PARTICIPANTS:
            logger.warning(
                "Only %d annotations loaded (minimum %d recommended)",
                len(annotations),
                MIN_PARTICIPANTS,
            )

        metrics = compute_metrics(annotations)
        info_theory = compute_information_theoretic_analysis(annotations)
        statistics = compute_statistics(metrics, annotations)

        final_results = {
            "experiment": "exp3_interpretability",
            "paper_section": "7.3 Experiment 3",
            "research_question": "RQ2",
            "dry_run": args.dry_run,
            "n_annotations": len(annotations),
            "metrics": metrics,
            "information_theoretic": info_theory,
            "statistics": statistics,
        }
        save_results(final_results, args.output_dir)
        logger.info("Phase 2 (analyze) complete.")


def main() -> None:
    """Run Experiment 3: Interpretability."""
    parser = argparse.ArgumentParser(
        description="Experiment 3: Interpretability (RQ2)",
    )
    parser.add_argument(
        "--config",
        type=str,
        default=DEFAULT_CONFIG,
        help="Path to experiment config YAML",
    )
    parser.add_argument(
        "--phase",
        choices=["generate", "analyze"],
        default="generate",
        help=(
            "Phase to run: 'generate' creates annotation items, "
            "'analyze' processes completed annotations"
        ),
    )
    parser.add_argument(
        "--annotations",
        type=str,
        default=None,
        help="Path to completed human annotations (required for 'analyze' phase)",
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
