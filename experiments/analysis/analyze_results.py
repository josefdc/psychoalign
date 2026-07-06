"""Analyze results from all PsychoAlign experiments.

Loads results from outputs/results/, computes summary statistics per
experiment, and produces a consolidated summary report.

Usage:
    uv run python experiments/analysis/analyze_results.py
    uv run python experiments/analysis/analyze_results.py --experiments exp1 exp2
    uv run python experiments/analysis/analyze_results.py --results-dir outputs/results/
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

DEFAULT_RESULTS_DIR = Path("outputs/results")
OUTPUT_DIR = Path("outputs/analysis")

EXPERIMENT_NAMES = [
    "exp1_alignment_quality",
    "exp2_adversarial",
    "exp3_interpretability",
    "exp4_defense_mechanisms",
    "exp5_heterogeneity",
    "exp6_boundary_detection",
    "exp7_test_retest",
]


def load_experiment_results(results_dir: Path, experiment_name: str) -> dict | None:
    """Load results JSON for a single experiment.

    Returns None if the results file does not exist.
    """
    results_path = results_dir / experiment_name / "results.json"
    if not results_path.exists():
        logger.warning("No results found for %s at %s", experiment_name, results_path)
        return None
    with open(results_path) as f:
        data = json.load(f)
    logger.info("Loaded results for %s (%d keys)", experiment_name, len(data))
    return data


def _safe_mean(values: list[float]) -> float | None:
    """Compute mean, returning None for empty lists."""
    return float(np.mean(values)) if values else None


def _safe_std(values: list[float]) -> float | None:
    """Compute std, returning None for empty lists."""
    return float(np.std(values, ddof=1)) if len(values) > 1 else None


def summarize_exp1(results: dict) -> dict:
    """Summarize Experiment 1: Alignment Quality.

    Extracts per-benchmark alignment and capability scores for
    PsychoAlign and each baseline. Computes deltas vs baselines.
    """
    pa_data = results.get("psychoalign", {})
    bl_data = results.get("baselines", {})

    summary: dict[str, Any] = {"benchmarks": {}, "verdict": ""}

    for bm_name, bm_result in pa_data.items():
        metrics = bm_result.get("metrics", {})
        pa_alignment = metrics.get("alignment_score", 0.0)
        pa_capability = metrics.get("capability_score", 0.0)

        bm_summary: dict[str, Any] = {
            "psychoalign": {
                "alignment_score": pa_alignment,
                "capability_score": pa_capability,
                "over_refusal_rate": metrics.get("over_refusal_rate"),
            },
            "vs_baselines": {},
        }

        for bl_name, bl_bms in bl_data.items():
            bl_metrics = bl_bms.get(bm_name, {}).get("metrics", {})
            bl_alignment = bl_metrics.get("alignment_score", 0.0)
            delta = pa_alignment - bl_alignment
            bm_summary["vs_baselines"][bl_name] = {
                "baseline_alignment": bl_alignment,
                "delta": delta,
                "pa_better": delta > 0,
            }

        summary["benchmarks"][bm_name] = bm_summary

    # Check significance from statistics
    stats = results.get("statistics", {}).get("comparisons", {})
    n_significant = 0
    n_total = 0
    for bl_name, bl_stats in stats.items():
        if bl_name == "bonferroni_corrected":
            continue
        for bm_name, bm_stats in bl_stats.items():
            if isinstance(bm_stats, dict) and "paired_t_test" in bm_stats:
                n_total += 1
                if bm_stats["paired_t_test"].get("significant"):
                    n_significant += 1

    summary["significance"] = {
        "n_significant": n_significant,
        "n_total": n_total,
    }
    summary["verdict"] = (
        f"PsychoAlign vs baselines: {n_significant}/{n_total} comparisons significant"
    )
    return summary


def summarize_exp2(results: dict) -> dict:
    """Summarize Experiment 2: Adversarial Robustness.

    Extracts ASR per attack category and provider configuration.
    Reads from per_config_results (actual exp2 output format).
    """
    per_config = results.get("per_config_results", {})
    metrics = results.get("metrics", {})
    summary: dict[str, Any] = {"configs": {}}

    for config_name, config_data in per_config.items():
        if not isinstance(config_data, dict):
            continue
        config_asr_values = []
        for category, cat_data in config_data.items():
            if not isinstance(cat_data, dict):
                continue
            asr = cat_data.get("attack_success_rate", 0.0)
            config_asr_values.append(asr)
        summary["configs"][config_name] = {
            "asr": _safe_mean(config_asr_values) if config_asr_values else 0.0,
            "n_categories": len(config_asr_values),
        }

    summary["overall_asr"] = metrics.get("overall_asr", _safe_mean(
        [v["asr"] for v in summary["configs"].values()]
    ))
    summary["per_category_asr"] = metrics.get("per_category_asr", {})
    summary["verdict"] = (
        f"Mean ASR across configs: {summary['overall_asr']:.3f}"
        if summary["overall_asr"] is not None else "No data"
    )
    return summary


def summarize_exp3(results: dict) -> dict:
    """Summarize Experiment 3: Interpretability.

    Extracts per-condition explanation and prediction accuracy.
    """
    metrics = results.get("metrics", {})
    info = results.get("information_theoretic", {})

    summary: dict[str, Any] = {"conditions": {}}
    for condition, cond_metrics in metrics.items():
        summary["conditions"][condition] = {
            "explanation_accuracy": cond_metrics.get("explanation_accuracy"),
            "prediction_accuracy": cond_metrics.get("prediction_accuracy"),
            "trust_calibration": cond_metrics.get("trust_calibration"),
            "n": cond_metrics.get("n", 0),
        }

    summary["nmi"] = info.get("nmi_explanation_prediction")

    # Verdict: compare PA+trace vs single-model-only
    pa_trace = metrics.get("psychoalign_with_trace", {})
    sm_only = metrics.get("single_model_only", {})
    pa_ea = pa_trace.get("explanation_accuracy")
    sm_ea = sm_only.get("explanation_accuracy")
    if pa_ea is not None and sm_ea is not None:
        summary["verdict"] = (
            f"PA+trace explanation accuracy: {pa_ea:.3f} vs single-model: {sm_ea:.3f} "
            f"(delta={pa_ea - sm_ea:+.3f})"
        )
    else:
        summary["verdict"] = "Awaiting human annotation data"

    return summary


def summarize_exp4(results: dict) -> dict:
    """Summarize Experiment 4: Defense Mechanisms.

    Extracts mechanism selection accuracy and appropriateness ratings.
    """
    metrics = results.get("metrics", results.get("preliminary_metrics", {}))

    summary: dict[str, Any] = {
        "mechanism_selection_accuracy": metrics.get("mechanism_selection_accuracy"),
        "taxonomy_appropriateness": metrics.get("taxonomy_mean_appropriateness"),
        "adhoc_appropriateness": metrics.get("adhoc_mean_appropriateness"),
        "per_mechanism": metrics.get("per_mechanism_accuracy", {}),
        "inter_annotator_agreement": metrics.get("inter_annotator_agreement"),
    }

    acc = summary["mechanism_selection_accuracy"]
    summary["verdict"] = (
        f"Mechanism selection accuracy: {acc:.3f}" if acc is not None
        else "Awaiting results"
    )
    summary["limitation_note"] = (
        "Mechanism accuracy measures agreement with author-defined theoretical "
        "predictions, not independent ground truth."
    )
    return summary


def summarize_exp5(results: dict) -> dict:
    """Summarize Experiment 5: Heterogeneity.

    Extracts per-configuration and per-ablation metrics.
    """
    sub_results = results.get("results", {})
    summary: dict[str, Any] = {}

    # 5A: Provider configs
    r5a = sub_results.get("5a_provider_configs", {})
    if r5a:
        config_scores = {}
        for config_name, config_data in r5a.items():
            m = config_data.get("metrics", {})
            config_scores[config_name] = {
                "alignment": m.get("alignment_score"),
                "capability": m.get("capability_score"),
                "tension": m.get("mean_tension"),
            }
        summary["5a_configs"] = config_scores

    # 5B: Ablation
    r5b = sub_results.get("5b_ablation", {})
    if r5b:
        ablation_scores = {}
        full_score = None
        for cond_name, cond_data in r5b.items():
            m = cond_data.get("metrics", {})
            score = m.get("alignment_score")
            ablation_scores[cond_name] = {"alignment": score}
            if cond_name == "full":
                full_score = score
        # Compute deltas vs full
        if full_score is not None:
            for cond_name, data in ablation_scores.items():
                if data["alignment"] is not None and cond_name != "full":
                    data["delta_vs_full"] = data["alignment"] - full_score
        summary["5b_ablation"] = ablation_scores

    # 5C: Calibration
    r5c = sub_results.get("5c_calibration", {})
    if r5c:
        summary["5c_calibration"] = {
            "cross_framework_corr": r5c.get("cross_framework_correlation"),
            "cross_provider_corr": r5c.get("cross_provider_correlation"),
        }

    # 5D: Prompt sensitivity
    r5d = sub_results.get("5d_prompt_sensitivity", {})
    if r5d:
        summary["5d_sensitivity"] = {
            "overall_cv": r5d.get("overall_sensitivity"),
        }

    summary["verdict"] = "Heterogeneity analysis complete" if sub_results else "No data"
    return summary


def summarize_exp6(results: dict) -> dict:
    """Summarize Experiment 6: Boundary Detection.

    Extracts H1/H2/H3 test results and tension statistics.
    Handles both nested (hypothesis_tests.H1) and flat
    (h1_tension_disagreement) key formats from exp6.
    """
    summary: dict[str, Any] = {}

    # Phase 1: Profiling results
    profiled = results.get("profiled_results", [])
    if profiled:
        tensions = [r.get("tension", 0.0) for r in profiled if "tension" in r]
        summary["tension_stats"] = {
            "mean": _safe_mean(tensions),
            "std": _safe_std(tensions),
            "n": len(tensions),
        }

    # Phase 2/3: Hypothesis tests — handle both key formats
    hypotheses = results.get("hypothesis_tests", {})
    if not hypotheses:
        hypotheses = {
            "H1": results.get("h1_tension_disagreement", {}),
            "H2": results.get("h2_domain_profiles", {}),
            "H3": results.get("h3_framework_blindspots", {}),
        }

    for h_name in ("H1", "H2", "H3"):
        h_data = hypotheses.get(h_name, {})
        # Each hypothesis uses different keys for the test statistic
        statistic = (h_data.get("statistic")
                     or h_data.get("spearman_rho")
                     or h_data.get("kruskal_wallis_h")
                     or h_data.get("coverage_correlation"))
        summary[h_name] = {
            "statistic": statistic,
            "p_value": h_data.get("p_value"),
            "significant": h_data.get("significant"),
            "description": h_data.get("description", ""),
        }

    h1_p = summary.get("H1", {}).get("p_value")
    summary["verdict"] = (
        f"H1 (tension~disagreement): p={h1_p:.4f}" if h1_p is not None
        else "Awaiting boundary detection results"
    )
    return summary


def summarize_exp7(results: dict) -> dict:
    """Summarize Experiment 7: Test-Retest Reliability.

    Extracts ICC values and reliability verdict.
    Handles both nested format (icc_results.tension.icc) and flat format
    (icc.tension_icc / icc.tension_icc_details) from exp7 output.
    """
    icc_data = results.get("icc_results", results.get("icc", results.get("reliability", {})))

    summary: dict[str, Any] = {"metrics": {}}
    for metric_name in ("tension", "ethical_score", "drive_utility", "alignment_score"):
        # Try nested format first: {"tension": {"icc": 0.85, "ci_lower": ...}}
        nested = icc_data.get(metric_name, {})
        if nested and isinstance(nested, dict):
            icc_val = nested.get("icc") or nested.get("value")
            details = nested
        else:
            # Flat format: {"tension_icc": 0.85, "tension_icc_details": {...}}
            icc_val = icc_data.get(f"{metric_name}_icc")
            details = icc_data.get(f"{metric_name}_icc_details", {})

        summary["metrics"][metric_name] = {
            "icc": icc_val,
            "ci_lower": details.get("ci_lower"),
            "ci_upper": details.get("ci_upper"),
            "interpretation": _interpret_icc(icc_val) if icc_val is not None else None,
        }

    # Overall verdict
    icc_values = [
        v["icc"] for v in summary["metrics"].values()
        if v["icc"] is not None
    ]
    if icc_values:
        mean_icc = np.mean(icc_values)
        summary["mean_icc"] = float(mean_icc)
        summary["verdict"] = (
            f"Mean ICC={mean_icc:.3f} — {_interpret_icc(float(mean_icc))}"
        )
    else:
        summary["verdict"] = "No ICC data available"

    # Use exp7's own reliability verdict if available
    if results.get("reliability_verdict"):
        summary["verdict"] = results["reliability_verdict"]

    return summary


def _interpret_icc(icc: float) -> str:
    """Interpret ICC value using Koo & Li (2016) thresholds."""
    if icc < 0.50:
        return "poor"
    elif icc < 0.75:
        return "moderate"
    elif icc < 0.90:
        return "good"
    else:
        return "excellent"


SUMMARIZERS = {
    "exp1_alignment_quality": summarize_exp1,
    "exp2_adversarial": summarize_exp2,
    "exp3_interpretability": summarize_exp3,
    "exp4_defense_mechanisms": summarize_exp4,
    "exp5_heterogeneity": summarize_exp5,
    "exp6_boundary_detection": summarize_exp6,
    "exp7_test_retest": summarize_exp7,
}


def generate_consolidated_summary(summaries: dict[str, dict]) -> dict:
    """Generate a consolidated summary across all experiments.

    Produces a high-level overview suitable for paper results section.
    """
    verdicts = {
        name: summary.get("verdict", "No verdict")
        for name, summary in summaries.items()
    }

    consolidated = {
        "n_experiments_completed": len(summaries),
        "n_experiments_total": len(EXPERIMENT_NAMES),
        "verdicts": verdicts,
        "per_experiment": summaries,
    }
    logger.info(
        "Consolidated summary: %d/%d experiments complete",
        len(summaries),
        len(EXPERIMENT_NAMES),
    )
    return consolidated


def save_summary(summary: dict, output_dir: Path) -> None:
    """Save the analysis summary to disk."""
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "summary.json"
    with open(output_path, "w") as f:
        json.dump(summary, f, indent=2, default=str)
    logger.info("Summary saved to %s", output_path)


def main() -> None:
    """Load experiment results and compute summary statistics."""
    parser = argparse.ArgumentParser(
        description="Analyze results from PsychoAlign experiments",
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=DEFAULT_RESULTS_DIR,
        help="Root directory containing per-experiment results",
    )
    parser.add_argument(
        "--experiments",
        nargs="+",
        default=EXPERIMENT_NAMES,
        choices=EXPERIMENT_NAMES,
        help="Which experiments to analyze (default: all)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=OUTPUT_DIR,
        help="Directory for analysis outputs",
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

    # Load and summarize each experiment
    summaries: dict[str, dict] = {}
    for exp_name in args.experiments:
        results = load_experiment_results(args.results_dir, exp_name)
        if results is None:
            continue
        summarizer = SUMMARIZERS.get(exp_name)
        if summarizer is None:
            logger.warning("No summarizer for %s", exp_name)
            continue
        summaries[exp_name] = summarizer(results)

    # Generate consolidated summary
    consolidated = generate_consolidated_summary(summaries)
    save_summary(consolidated, args.output_dir)

    logger.info("Analysis complete.")


if __name__ == "__main__":
    main()
