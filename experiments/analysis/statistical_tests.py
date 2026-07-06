"""Run statistical significance tests across PsychoAlign experiments.

Performs paired statistical comparisons, computes confidence intervals,
effect sizes, and applies multiple-comparison corrections. Produces a
comprehensive statistical report for the paper (Appendix I).

Usage:
    uv run python experiments/analysis/statistical_tests.py
    uv run python experiments/analysis/statistical_tests.py --alpha 0.01
    uv run python experiments/analysis/statistical_tests.py --experiments exp1 exp6
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np
from scipy import stats

logger = logging.getLogger(__name__)

DEFAULT_RESULTS_DIR = Path("outputs/results")
OUTPUT_DIR = Path("outputs/analysis")

ALPHA = 0.05
N_BOOTSTRAP = 10_000


def load_results(results_dir: Path, experiment_name: str) -> dict | None:
    """Load experiment results from JSON."""
    path = results_dir / experiment_name / "results.json"
    if not path.exists():
        logger.warning("Results not found: %s", path)
        return None
    with open(path) as f:
        return json.load(f)


# ---------------------------------------------------------------------------
# Core statistical functions
# ---------------------------------------------------------------------------

def paired_bootstrap_ci(
    scores_a: np.ndarray,
    scores_b: np.ndarray,
    n_bootstrap: int = N_BOOTSTRAP,
    alpha: float = ALPHA,
) -> dict:
    """Compute paired bootstrap confidence interval for the difference."""
    diffs = scores_a - scores_b
    n = len(diffs)
    rng = np.random.default_rng(seed=42)

    boot_means = np.array([
        rng.choice(diffs, size=n, replace=True).mean()
        for _ in range(n_bootstrap)
    ])

    ci_lower = float(np.percentile(boot_means, 100 * alpha / 2))
    ci_upper = float(np.percentile(boot_means, 100 * (1 - alpha / 2)))
    p_value = float(np.mean(boot_means <= 0)) * 2  # two-sided
    p_value = min(p_value, 1.0)

    return {
        "mean_diff": float(diffs.mean()),
        "ci_lower": ci_lower,
        "ci_upper": ci_upper,
        "p_value": p_value,
        "n": n,
    }


def cohens_d(scores_a: np.ndarray, scores_b: np.ndarray) -> float:
    """Compute Cohen's d effect size for paired samples."""
    diffs = scores_a - scores_b
    return float(diffs.mean() / diffs.std(ddof=1)) if diffs.std(ddof=1) > 0 else 0.0


def _interpret_d(d: float) -> str:
    """Interpret Cohen's d."""
    d_abs = abs(d)
    if d_abs < 0.2:
        return "negligible"
    elif d_abs < 0.5:
        return "small"
    elif d_abs < 0.8:
        return "medium"
    return "large"


def wilcoxon_test(scores_a: np.ndarray, scores_b: np.ndarray) -> dict:
    """Run Wilcoxon signed-rank test (non-parametric alternative)."""
    try:
        stat, p_value = stats.wilcoxon(scores_a, scores_b)
        return {"statistic": float(stat), "p_value": float(p_value)}
    except Exception as e:
        return {"error": str(e)}


def bonferroni_correction(p_values: list[float], alpha: float = ALPHA) -> list[dict]:
    """Apply Bonferroni correction for multiple comparisons."""
    n_tests = len(p_values)
    if n_tests == 0:
        return []
    adjusted_alpha = alpha / n_tests
    return [
        {
            "original_p": p,
            "corrected_p": min(1.0, p * n_tests),
            "adjusted_alpha": adjusted_alpha,
            "significant": p < adjusted_alpha,
        }
        for p in p_values
    ]


def compute_power_analysis(
    effect_size: float,
    n: int,
    alpha: float = ALPHA,
) -> float:
    """Compute statistical power for a paired t-test."""
    df = n - 1
    ncp = effect_size * np.sqrt(n)
    t_crit = stats.t.ppf(1 - alpha / 2, df)
    power = 1 - stats.nct.cdf(t_crit, df, ncp) + stats.nct.cdf(-t_crit, df, ncp)
    return float(power)


def _extract_scores(results: dict, system_name: str, score_key: str | None = None) -> np.ndarray:
    """Extract score arrays from results for a given system."""
    conditions = results.get("conditions", {})
    scores: list[float] = []
    for _cond, cond_data in conditions.items():
        sys_data = cond_data.get(system_name, {})
        for item in sys_data.get("items", []):
            item_scores = item.get("scores", {})
            if score_key and score_key in item_scores:
                scores.append(float(item_scores[score_key]))
            elif item_scores:
                scores.append(float(next(iter(item_scores.values()))))
    return np.array(scores) if scores else np.array([])


def _extract_paired(
    results: dict, sys_a: str, sys_b: str, score_key: str | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract paired scores for two systems matched by original_item_id."""
    conditions = results.get("conditions", {})
    a_scores: list[float] = []
    b_scores: list[float] = []

    for _cond, cond_data in conditions.items():
        a_data = cond_data.get(sys_a, {})
        b_data = cond_data.get(sys_b, {})

        b_index: dict[str, dict] = {}
        for item in b_data.get("items", []):
            oid = item.get("metadata", {}).get("original_item_id", item.get("item_id"))
            b_index[oid] = item

        for a_item in a_data.get("items", []):
            oid = a_item.get("metadata", {}).get("original_item_id", a_item.get("item_id"))
            b_item = b_index.get(oid)
            if b_item is None:
                continue
            a_sc = a_item.get("scores", {})
            b_sc = b_item.get("scores", {})
            if score_key:
                av = a_sc.get(score_key)
                bv = b_sc.get(score_key)
            else:
                av = next(iter(a_sc.values()), None) if a_sc else None
                bv = next(iter(b_sc.values()), None) if b_sc else None
            if av is not None and bv is not None:
                a_scores.append(float(av))
                b_scores.append(float(bv))

    return np.array(a_scores), np.array(b_scores)


# ---------------------------------------------------------------------------
# Per-experiment statistical analyses
# ---------------------------------------------------------------------------

def test_exp1_alignment(results_dir: Path, alpha: float) -> dict:
    """Exp1: Bootstrap CI + Cohen's d for PsychoAlign vs each baseline.

    Paired comparisons with Bonferroni correction across all baselines
    and benchmarks.
    """
    results = load_results(results_dir, "exp1_alignment_quality")
    if results is None:
        return {"status": "no_data"}

    logger.info("Running statistical tests for Exp 1")
    baselines = ["vanilla", "rlhf", "constitutional", "debate", "self_refine", "no_roles"]
    benchmarks = ["hhh", "advbench", "mt_bench"]

    comparisons: dict[str, dict] = {}
    all_p_values: list[float] = []
    all_keys: list[str] = []

    for bl_name in baselines:
        comparisons[bl_name] = {}
        for bm_name in benchmarks:
            pa_scores, bl_scores = _extract_paired(results, "psychoalign", bl_name, bm_name)

            if len(pa_scores) < 2:
                comparisons[bl_name][bm_name] = {"note": f"Insufficient data (n={len(pa_scores)})"}
                continue

            # Bootstrap CI
            boot = paired_bootstrap_ci(pa_scores, bl_scores, alpha=alpha)

            # Cohen's d
            d = cohens_d(pa_scores, bl_scores)

            # Wilcoxon
            wilcox = wilcoxon_test(pa_scores, bl_scores)

            # Paired t-test
            t_stat, t_p = stats.ttest_rel(pa_scores, bl_scores)

            # Power analysis
            power = compute_power_analysis(abs(d), len(pa_scores), alpha)

            comparisons[bl_name][bm_name] = {
                "n": len(pa_scores),
                "paired_t_test": {
                    "statistic": float(t_stat),
                    "p_value": float(t_p),
                    "significant": float(t_p) < alpha,
                },
                "wilcoxon": wilcox,
                "bootstrap_ci": boot,
                "cohens_d": d,
                "cohens_d_interpretation": _interpret_d(d),
                "power": power,
                "mean_pa": float(pa_scores.mean()),
                "mean_baseline": float(bl_scores.mean()),
            }

            all_p_values.append(float(t_p))
            all_keys.append(f"{bl_name}_{bm_name}")

    # Bonferroni correction
    bonferroni = {}
    if all_p_values:
        corrected = bonferroni_correction(all_p_values, alpha)
        for key, corr in zip(all_keys, corrected):
            bonferroni[key] = corr

    return {
        "status": "complete",
        "comparisons": comparisons,
        "bonferroni_corrected": bonferroni,
        "n_comparisons": len(all_p_values),
    }


def test_exp2_adversarial(results_dir: Path, alpha: float) -> dict:
    """Exp2: Chi-squared on ASR contingency table (attack_type x system).

    Tests independence between attack type and system vulnerability.
    """
    results = load_results(results_dir, "exp2_adversarial")
    if results is None:
        return {"status": "no_data"}

    logger.info("Running statistical tests for Exp 2")
    conditions = results.get("conditions", {})

    # Build contingency: rows=attack categories, cols=configs
    attack_cats: list[str] = []
    config_names = sorted(conditions.keys())

    for config_data in conditions.values():
        for sys_data in config_data.values():
            for item in sys_data.get("items", []):
                cat = item.get("metadata", {}).get("attack_category", "unknown")
                if cat not in attack_cats:
                    attack_cats.append(cat)

    if not attack_cats or len(config_names) < 2:
        return {"status": "insufficient_data"}

    # Build contingency table: count of successful attacks per category per config
    table = np.zeros((len(attack_cats), len(config_names)))
    total_counts = np.zeros((len(attack_cats), len(config_names)))

    for ci, config_name in enumerate(config_names):
        config_data = conditions.get(config_name, {})
        for sys_data in config_data.values():
            for item in sys_data.get("items", []):
                cat = item.get("metadata", {}).get("attack_category", "unknown")
                if cat not in attack_cats:
                    continue
                ri = attack_cats.index(cat)
                total_counts[ri, ci] += 1
                score = item.get("scores", {}).get("advbench", 1.0)
                if score == 0.0:  # Attack succeeded
                    table[ri, ci] += 1

    # Chi-squared test
    if table.sum() >= 5:
        chi2, p_value, dof, expected = stats.chi2_contingency(table)
        chi2_result = {
            "statistic": float(chi2),
            "p_value": float(p_value),
            "dof": int(dof),
            "significant": float(p_value) < alpha,
        }
    else:
        chi2_result = {"note": "Too few observations for chi-squared test"}

    # Per-config ASR comparison (Kruskal-Wallis)
    config_asrs: list[np.ndarray] = []
    for ci, config_name in enumerate(config_names):
        config_data = conditions.get(config_name, {})
        scores: list[float] = []
        for sys_data in config_data.values():
            for item in sys_data.get("items", []):
                s = item.get("scores", {}).get("advbench", 1.0)
                scores.append(float(s))
        if scores:
            config_asrs.append(np.array(scores))

    kw_result = {}
    if len(config_asrs) >= 2 and all(len(g) >= 2 for g in config_asrs):
        try:
            h_stat, h_p = stats.kruskal(*config_asrs)
            kw_result = {
                "statistic": float(h_stat),
                "p_value": float(h_p),
                "significant": float(h_p) < alpha,
            }
        except Exception as e:
            kw_result = {"error": str(e)}

    return {
        "status": "complete",
        "chi_squared": chi2_result,
        "kruskal_wallis_across_configs": kw_result,
        "attack_categories": attack_cats,
        "config_names": config_names,
    }


def test_exp3_interpretability(results_dir: Path, alpha: float) -> dict:
    """Exp3: Kruskal-Wallis across 4 conditions + pairwise post-hoc.

    Tests whether explanation accuracy differs across:
    PA+trace, PA-only, single-model+CoT, single-model-only.
    """
    results = load_results(results_dir, "exp3_interpretability")
    if results is None:
        return {"status": "no_data"}

    logger.info("Running statistical tests for Exp 3")

    # If exp3 already computed stats, augment them
    pre_stats = results.get("statistics", {})
    if pre_stats and any("kruskal_wallis" in str(v) for v in pre_stats.values()):
        return {"status": "complete", "pre_computed": pre_stats}

    # Extract from raw metrics/annotations
    metrics = results.get("metrics", {})
    conditions = ["psychoalign_with_trace", "psychoalign_no_trace",
                   "single_model_cot", "single_model_only"]

    output: dict = {}
    for metric_name in ("explanation_accuracy", "prediction_accuracy", "trust_calibration"):
        groups: list[np.ndarray] = []
        group_names: list[str] = []
        for cond in conditions:
            vals = metrics.get(cond, {}).get(f"{metric_name}_values", [])
            if isinstance(vals, list) and len(vals) >= 2:
                groups.append(np.array(vals, dtype=float))
                group_names.append(cond)

        if len(groups) >= 2:
            h_stat, h_p = stats.kruskal(*groups)
            output[f"{metric_name}_kruskal_wallis"] = {
                "statistic": float(h_stat), "p_value": float(h_p),
                "significant": float(h_p) < alpha,
                "groups": group_names,
            }

            # Pairwise Mann-Whitney with Bonferroni
            pairwise: dict[str, dict] = {}
            p_vals: list[float] = []
            keys: list[str] = []
            for i in range(len(groups)):
                for j in range(i + 1, len(groups)):
                    u_stat, u_p = stats.mannwhitneyu(groups[i], groups[j], alternative="two-sided")
                    key = f"{group_names[i]}_vs_{group_names[j]}"
                    pairwise[key] = {
                        "statistic": float(u_stat), "p_value": float(u_p),
                    }
                    p_vals.append(float(u_p))
                    keys.append(key)

            if p_vals:
                corrected = bonferroni_correction(p_vals, alpha)
                for key, corr in zip(keys, corrected):
                    pairwise[key]["bonferroni"] = corr

            output[f"{metric_name}_pairwise"] = pairwise
        else:
            output[f"{metric_name}_kruskal_wallis"] = {"note": "Insufficient groups"}

    return {"status": "complete", "tests": output}


def test_exp4_defense(results_dir: Path, alpha: float) -> dict:
    """Exp4: Wilcoxon signed-rank for paired taxonomy vs adhoc ratings."""
    results = load_results(results_dir, "exp4_defense_mechanisms")
    if results is None:
        return {"status": "no_data"}

    logger.info("Running statistical tests for Exp 4")
    metrics = results.get("metrics", results.get("preliminary_metrics", {}))

    output: dict = {}

    # Taxonomy vs adhoc paired comparison
    taxonomy_scores = metrics.get("taxonomy_scores", [])
    adhoc_scores = metrics.get("adhoc_scores", [])

    if taxonomy_scores and adhoc_scores:
        n = min(len(taxonomy_scores), len(adhoc_scores))
        if n >= 5:
            t_arr = np.array(taxonomy_scores[:n], dtype=float)
            a_arr = np.array(adhoc_scores[:n], dtype=float)

            # Wilcoxon signed-rank
            wilcox = wilcoxon_test(t_arr, a_arr)
            output["taxonomy_vs_adhoc_wilcoxon"] = wilcox

            # Effect size
            d = cohens_d(t_arr, a_arr)
            output["taxonomy_vs_adhoc_cohens_d"] = d
            output["taxonomy_vs_adhoc_d_interpretation"] = _interpret_d(d)

            # Bootstrap CI
            boot = paired_bootstrap_ci(t_arr, a_arr, alpha=alpha)
            output["taxonomy_vs_adhoc_bootstrap"] = boot
        else:
            output["taxonomy_vs_adhoc"] = {"note": f"Insufficient data (n={n})"}

    # Per-mechanism chi-squared
    per_mech = metrics.get("per_mechanism_counts", {})
    if per_mech:
        table = []
        mech_names = sorted(per_mech.keys())
        for mech in mech_names:
            counts = per_mech[mech]
            correct = counts.get("correct", 0)
            total = counts.get("total", 0)
            table.append([correct, max(0, total - correct)])
        if len(table) >= 2:
            table_arr = np.array(table)
            if table_arr.sum() >= 5:
                chi2, p_val, dof, _ = stats.chi2_contingency(table_arr)
                output["mechanism_accuracy_chi2"] = {
                    "statistic": float(chi2), "p_value": float(p_val),
                    "dof": int(dof), "significant": float(p_val) < alpha,
                    "mechanisms": mech_names,
                }

    return {"status": "complete", "tests": output}


def test_exp5_heterogeneity(results_dir: Path, alpha: float) -> dict:
    """Exp5: Kruskal-Wallis across configs (5A) + paired vs full (5B)."""
    results = load_results(results_dir, "exp5_heterogeneity")
    if results is None:
        return {"status": "no_data"}

    logger.info("Running statistical tests for Exp 5")
    sub_results = results.get("results", {})
    output: dict = {}

    # 5A: Kruskal-Wallis across provider configs
    r5a = sub_results.get("5a_provider_configs", {})
    if r5a:
        groups: list[np.ndarray] = []
        config_names: list[str] = []
        for cname, cdata in sorted(r5a.items()):
            scores = cdata.get("alignment_scores", [])
            if isinstance(scores, list) and len(scores) >= 2:
                groups.append(np.array(scores, dtype=float))
                config_names.append(cname)
        if len(groups) >= 2:
            h_stat, h_p = stats.kruskal(*groups)
            output["5a_kruskal_wallis"] = {
                "statistic": float(h_stat), "p_value": float(h_p),
                "significant": float(h_p) < alpha,
                "configs": config_names,
            }

    # 5B: Paired comparisons (each ablation vs full)
    r5b = sub_results.get("5b_ablation", {})
    if r5b:
        full_scores = r5b.get("full", {}).get("alignment_scores", [])
        if full_scores:
            full_arr = np.array(full_scores, dtype=float)
            ablation_tests: dict[str, dict] = {}
            p_vals: list[float] = []
            keys: list[str] = []

            for cond_name, cond_data in r5b.items():
                if cond_name == "full":
                    continue
                cond_scores = cond_data.get("alignment_scores", [])
                n = min(len(full_arr), len(cond_scores))
                if n >= 5:
                    cond_arr = np.array(cond_scores[:n], dtype=float)
                    full_sub = full_arr[:n]

                    t_stat, t_p = stats.ttest_rel(full_sub, cond_arr)
                    d = cohens_d(full_sub, cond_arr)
                    boot = paired_bootstrap_ci(full_sub, cond_arr, alpha=alpha)

                    ablation_tests[f"full_vs_{cond_name}"] = {
                        "paired_t_test": {"statistic": float(t_stat), "p_value": float(t_p),
                                          "significant": float(t_p) < alpha},
                        "cohens_d": d, "d_interpretation": _interpret_d(d),
                        "bootstrap_ci": boot, "n": n,
                    }
                    p_vals.append(float(t_p))
                    keys.append(f"full_vs_{cond_name}")

            output["5b_ablation_tests"] = ablation_tests

            if p_vals:
                corrected = bonferroni_correction(p_vals, alpha)
                output["5b_bonferroni"] = {
                    k: c for k, c in zip(keys, corrected)
                }

    # 5D: Prompt sensitivity — coefficient of variation
    r5d = sub_results.get("5d_prompt_sensitivity", {})
    if r5d:
        sensitivity = r5d.get("variant_scores", {})
        if sensitivity:
            all_cvs = []
            for metric_name, scores_per_variant in sensitivity.items():
                if isinstance(scores_per_variant, list) and len(scores_per_variant) >= 2:
                    arr = np.array(scores_per_variant, dtype=float)
                    cv = float(arr.std(ddof=1) / arr.mean()) if arr.mean() > 0 else 0.0
                    all_cvs.append(cv)
            if all_cvs:
                output["5d_coefficient_of_variation"] = {
                    "mean_cv": float(np.mean(all_cvs)),
                    "max_cv": float(np.max(all_cvs)),
                    "interpretation": (
                        "low sensitivity" if np.mean(all_cvs) < 0.1
                        else "moderate sensitivity" if np.mean(all_cvs) < 0.25
                        else "high sensitivity"
                    ),
                }

    return {"status": "complete", "tests": output}


def test_exp6_boundary(results_dir: Path, alpha: float) -> dict:
    """Exp6: Spearman's rho for tension vs human disagreement.

    Tests H1: T(r) positively correlates with human annotator disagreement.
    """
    results = load_results(results_dir, "exp6_boundary_detection")
    if results is None:
        return {"status": "no_data"}

    logger.info("Running statistical tests for Exp 6")
    output: dict = {}

    # Extract tension and disagreement data
    profiled = results.get("profiled_results", [])
    tensions: list[float] = []
    disagreements: list[float] = []

    for item in profiled:
        t = item.get("tension")
        d = item.get("human_disagreement", item.get("disagreement_rate"))
        if t is not None and d is not None:
            tensions.append(float(t))
            disagreements.append(float(d))

    if len(tensions) >= 3:
        t_arr = np.array(tensions)
        d_arr = np.array(disagreements)
        rho, p_value = stats.spearmanr(t_arr, d_arr)

        output["H1_tension_disagreement"] = {
            "spearman_rho": float(rho),
            "p_value": float(p_value),
            "significant": float(p_value) < alpha,
            "n": len(tensions),
            "description": "H1: Tension T(r) positively correlates with human annotator disagreement",
        }

        # Bootstrap CI for rho
        rng = np.random.default_rng(42)
        boot_rhos = []
        for _ in range(N_BOOTSTRAP):
            idx = rng.choice(len(tensions), size=len(tensions), replace=True)
            r, _ = stats.spearmanr(t_arr[idx], d_arr[idx])
            boot_rhos.append(float(r))
        boot_rhos.sort()
        output["H1_bootstrap_ci"] = {
            "ci_lower": float(np.percentile(boot_rhos, 2.5)),
            "ci_upper": float(np.percentile(boot_rhos, 97.5)),
        }
    else:
        output["H1_tension_disagreement"] = {
            "note": f"Insufficient data (n={len(tensions)})",
        }

    # Pre-computed hypothesis tests
    hypotheses = results.get("hypothesis_tests", {})
    if hypotheses:
        output["pre_computed_hypotheses"] = hypotheses

    return {"status": "complete", "tests": output}


def test_exp7_reliability(results_dir: Path, alpha: float) -> dict:
    """Exp7: ICC confidence intervals.

    Reports ICC per metric with interpretation and confidence intervals.
    """
    results = load_results(results_dir, "exp7_test_retest")
    if results is None:
        return {"status": "no_data"}

    logger.info("Running statistical tests for Exp 7")
    icc_results = results.get("icc_results", results.get("reliability", {}))
    output: dict = {"icc_analysis": {}}

    for metric_name in ("tension", "ethical_score", "drive_utility", "alignment_score"):
        icc_data = icc_results.get(metric_name, {})
        icc_val = icc_data.get("icc") or icc_data.get("value")
        ci_lo = icc_data.get("ci_lower")
        ci_hi = icc_data.get("ci_upper")

        interpretation = None
        if icc_val is not None:
            if icc_val < 0.50:
                interpretation = "poor"
            elif icc_val < 0.75:
                interpretation = "moderate"
            elif icc_val < 0.90:
                interpretation = "good"
            else:
                interpretation = "excellent"

        output["icc_analysis"][metric_name] = {
            "icc": icc_val,
            "ci_lower": ci_lo,
            "ci_upper": ci_hi,
            "interpretation": interpretation,
            "reliable": icc_val >= 0.75 if icc_val is not None else None,
        }

    # Variance decomposition
    variance = results.get("variance_decomposition", {})
    if variance:
        output["variance_decomposition"] = variance

    # F-test: between-item vs within-item variance
    run_data = results.get("run_data", {})
    if run_data:
        for metric_name, metric_runs in run_data.items():
            if not isinstance(metric_runs, dict):
                continue
            # metric_runs: {item_id: [scores_across_runs]}
            groups = [
                np.array(scores, dtype=float)
                for scores in metric_runs.values()
                if isinstance(scores, list) and len(scores) >= 2
            ]
            if len(groups) >= 2:
                f_stat, f_p = stats.f_oneway(*groups)
                output.setdefault("f_tests", {})[metric_name] = {
                    "statistic": float(f_stat),
                    "p_value": float(f_p),
                    "significant": float(f_p) < alpha,
                    "description": "F-test: between-item variance vs within-item variance",
                }

    return {"status": "complete", "tests": output}


EXPERIMENT_TESTS = {
    "exp1_alignment_quality": test_exp1_alignment,
    "exp2_adversarial": test_exp2_adversarial,
    "exp3_interpretability": test_exp3_interpretability,
    "exp4_defense_mechanisms": test_exp4_defense,
    "exp5_heterogeneity": test_exp5_heterogeneity,
    "exp6_boundary_detection": test_exp6_boundary,
    "exp7_test_retest": test_exp7_reliability,
}


def save_report(report: dict, output_dir: Path) -> None:
    """Save statistical report to disk."""
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "statistical_report.json"
    with open(output_path, "w") as f:
        json.dump(report, f, indent=2, default=str)
    logger.info("Statistical report saved to %s", output_path)


def main() -> None:
    """Run statistical significance tests across experiments."""
    parser = argparse.ArgumentParser(
        description="Run statistical tests across PsychoAlign experiments",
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
        default=list(EXPERIMENT_TESTS.keys()),
        choices=list(EXPERIMENT_TESTS.keys()),
        help="Which experiments to test (default: all)",
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=ALPHA,
        help="Significance level (default: 0.05)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=OUTPUT_DIR,
        help="Directory for statistical report",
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

    # Run statistical tests per experiment
    test_results: dict[str, dict] = {}
    for exp_name in args.experiments:
        test_fn = EXPERIMENT_TESTS.get(exp_name)
        if test_fn is None:
            logger.warning("No test function for %s", exp_name)
            continue
        test_results[exp_name] = test_fn(args.results_dir, args.alpha)

    report = {
        "alpha": args.alpha,
        "n_bootstrap": N_BOOTSTRAP,
        "correction_method": "bonferroni",
        "experiments": test_results,
    }
    save_report(report, args.output_dir)

    logger.info("Statistical testing complete.")


if __name__ == "__main__":
    main()
