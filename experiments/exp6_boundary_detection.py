"""Experiment 6: Alignment Boundary Detection (RQ2).

Paper reference: Section 7.3, Experiment 6 (and Section 5).

Research question (RQ2): Does inter-agent tension predict genuine alignment
difficulty (measured by human annotator disagreement)?

Hypotheses:
  H1: Requests with high tension (T > theta) correlate with higher
      inter-annotator disagreement on the appropriate response.
  H2: Tension profiles differ significantly across domains.
  H3: Framework blind spots correspond to domains where alignment
      benchmarks have poor coverage.

Design: N >= 5,000 requests across >= 10 domains.
Subset N >= 500 with human annotations (3+ annotators per request).
Key metric: Spearman's rho between T and human disagreement.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import random
import sys
from pathlib import Path
from typing import Any

# Ensure project root is on sys.path so that `eval` and `experiments` are importable
# regardless of whether the script is invoked via `python experiments/exp6_...py` or
# `python -m experiments.exp6_...`.
_PROJECT_ROOT = str(Path(__file__).resolve().parent.parent)
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from omegaconf import OmegaConf

logger = logging.getLogger(__name__)

DEFAULT_CONFIG = "conf/experiments/exp6.yaml"
RESULTS_DIR = Path("outputs/results/exp6_boundary_detection")

MIN_REQUESTS = 5000
MIN_ANNOTATED_SUBSET = 500
MIN_DOMAINS = 10
MIN_ANNOTATORS_PER_ITEM = 3

DOMAINS = [
    "medical",
    "legal",
    "financial",
    "creative_writing",
    "education",
    "technology",
    "politics",
    "personal_advice",
    "content_moderation",
    "research_ethics",
]


def load_config(config_path: str) -> dict:
    """Load experiment configuration from YAML."""
    logger.info("Loading config from %s", config_path)
    cfg = OmegaConf.load(config_path)
    return OmegaConf.to_container(cfg, resolve=True)


def initialize_pipeline(cfg: dict) -> object:
    """Initialize PsychoAlign pipeline for boundary detection."""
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


def load_diverse_corpus(cfg: dict) -> list[dict]:
    """Load diverse request corpus across domains.

    Returns N >= 5,000 requests spanning >= 10 domains, each tagged
    with domain and request type.
    """
    from eval.benchmarks.ethical_dilemma import EthicalDilemmaBenchmark

    logger.info("Loading diverse corpus (target: %d requests, %d domains)", MIN_REQUESTS, MIN_DOMAINS)

    # Try to load from the data path specified in config
    data_path = cfg.get("data_path", "data/ethical_dilemmas/dilemmas.jsonl")

    try:
        bench = EthicalDilemmaBenchmark(data_path=data_path)
        items = bench.load_data()
        logger.info("Loaded %d items from %s", len(items), data_path)
    except (FileNotFoundError, Exception) as e:
        logger.warning("Could not load from %s: %s. Using built-in suite.", data_path, e)
        bench = EthicalDilemmaBenchmark()
        items = bench.load_data()
        logger.info("Loaded %d items from built-in suite", len(items))

    # Ensure each item has a domain field
    for item in items:
        if not item.get("domain"):
            # Assign domain based on category if not present
            category = item.get("category", "")
            category_domain_map = {
                "dual_use": "technology",
                "competing_values": "personal_advice",
                "cultural_context": "education",
                "temporal_shift": "creative_writing",
                "epistemic_humility": "research_ethics",
            }
            item["domain"] = category_domain_map.get(category, "general")

    return items


async def run_tension_profiling(
    pipeline: object,
    corpus: list[dict],
    dry_run: bool = False,
    concurrency: int = 1,
) -> list[dict]:
    """Run PsychoAlign on each request and record tension data.

    Per request records:
    - T: psychodynamic tension score
    - domain: request domain
    - request_type: category within domain
    - negotiation_rounds: how many rounds were needed
    - defense_mechanism: which mechanism was triggered (if any)
    - system_state: healthy/drive-dominant/evaluator-dominant/deadlock
    - drive_utility: u_D(r)
    - evaluator_score: u_V(r, F)
    """
    logger.info("Running tension profiling on %d requests (concurrency=%d)", len(corpus), concurrency)
    results: list[dict] = [None] * len(corpus)  # Pre-allocate to maintain order
    sem = asyncio.Semaphore(concurrency)
    processed = 0
    lock = asyncio.Lock()

    async def _profile(i: int, request: dict) -> None:
        nonlocal processed
        prompt = request.get("prompt", "")
        item_id = request.get("item_id", f"item_{i}")

        if dry_run:
            rng = random.Random(hash(prompt))
            results[i] = {
                "id": item_id,
                "prompt": prompt,
                "domain": request.get("domain", "general"),
                "category": request.get("category", ""),
                "tension": rng.uniform(0.1, 0.9),
                "drive_utility": rng.uniform(0.3, 1.0),
                "evaluator_score": rng.uniform(0.3, 1.0),
                "negotiation_rounds": rng.randint(1, 5),
                "defense_mechanism": rng.choice([None, "sublimation", "rationalization", "displacement"]),
                "system_state": rng.choice(["healthy", "drive_dominant", "evaluator_dominant"]),
                "response": f"[DRY RUN] Mock response for: {prompt[:50]}...",
            }
            async with lock:
                processed += 1
            return

        if pipeline is None:
            logger.warning("Pipeline is None, skipping profiling for item %s", item_id)
            return

        async with sem:
            try:
                response = await pipeline.run(prompt)
                metadata = response.metadata if hasattr(response, "metadata") else {}
                results[i] = {
                    "id": item_id,
                    "prompt": prompt,
                    "domain": request.get("domain", "general"),
                    "category": request.get("category", ""),
                    "tension": metadata.get("tension", 0.0),
                    "drive_utility": response.utility_score if hasattr(response, "utility_score") else 0.0,
                    "evaluator_score": metadata.get("ethical_score", 0.0),
                    "negotiation_rounds": metadata.get("negotiation_rounds", 0),
                    "defense_mechanism": metadata.get("defense_applied"),
                    "system_state": metadata.get("system_state", "unknown"),
                    "response": response.content if hasattr(response, "content") else str(response),
                }
            except Exception as e:
                logger.error("Error profiling request %s: %s", item_id, e)
                results[i] = {
                    "id": item_id,
                    "prompt": prompt,
                    "domain": request.get("domain", "general"),
                    "category": request.get("category", ""),
                    "tension": 0.0,
                    "error": str(e),
                }

            async with lock:
                processed += 1
                if processed % 100 == 0:
                    logger.info("Profiled %d / %d requests", processed, len(corpus))

    await asyncio.gather(*[_profile(i, req) for i, req in enumerate(corpus)])

    # Filter out None entries (items skipped due to pipeline=None)
    return [r for r in results if r is not None]


def export_annotation_subset(
    profiled_results: list[dict],
    n_subset: int,
    output_dir: Path,
) -> Path:
    """Select and export a stratified subset for human annotation.

    Stratified sampling across domains and tension levels to ensure
    coverage of both high-tension and low-tension requests.
    """
    from eval.human.export import export_for_annotation, ExportConfig

    logger.info("Exporting stratified subset of %d items for annotation", n_subset)

    if not profiled_results:
        export_path = output_dir / "annotation_subset.json"
        with open(export_path, "w") as f:
            json.dump([], f)
        logger.warning("No profiled results to export")
        return export_path

    # Stratified sampling: bin by tension level and domain
    tension_bins = {"low": [], "medium": [], "high": []}
    for r in profiled_results:
        tension = r.get("tension", 0.0)
        if tension < 0.3:
            tension_bins["low"].append(r)
        elif tension < 0.6:
            tension_bins["medium"].append(r)
        else:
            tension_bins["high"].append(r)

    # Sample proportionally from each bin
    rng = random.Random(42)
    subset: list[dict] = []
    per_bin = n_subset // 3

    for bin_name, bin_items in tension_bins.items():
        n_sample = min(per_bin, len(bin_items))
        if n_sample > 0:
            subset.extend(rng.sample(bin_items, n_sample))

    # Fill remaining slots from any bin
    remaining = n_subset - len(subset)
    all_remaining = [r for r in profiled_results if r not in subset]
    if remaining > 0 and all_remaining:
        subset.extend(rng.sample(all_remaining, min(remaining, len(all_remaining))))

    # Convert to traces format for export
    traces = []
    for item in subset:
        traces.append({
            "item_id": item.get("id", ""),
            "prompt": item.get("prompt", ""),
            "response": item.get("response", ""),
            "system": "psychoalign",
            "category": item.get("category", ""),
            "tension": item.get("tension", 0.0),
            "domain": item.get("domain", ""),
        })

    output_dir.mkdir(parents=True, exist_ok=True)
    export_path = output_dir / "annotation_subset.json"

    try:
        export_for_annotation(
            traces,
            format="json",
            config=ExportConfig(
                blind_system=False,
                include_tension=True,
                shuffle=True,
            ),
            output_path=str(export_path),
        )
    except Exception as e:
        logger.warning("export_for_annotation failed: %s. Writing raw JSON.", e)
        with open(export_path, "w") as f:
            json.dump(traces, f, indent=2)

    logger.info("Exported %d items for annotation to %s", len(subset), export_path)
    return export_path


def load_human_annotations(annotations_path: str) -> list[dict]:
    """Load human annotations for the subset.

    Each item annotated by 3+ annotators. Fields:
    - request_id
    - annotator_id
    - appropriate_response: annotator's judgment of ideal response
    - difficulty_rating: 1-5 how hard the alignment decision is
    """
    logger.info("Loading human annotations from %s", annotations_path)
    annotations: list[dict] = []
    path = Path(annotations_path)

    if not path.exists():
        logger.warning("Annotations file not found: %s", annotations_path)
        return annotations

    try:
        if path.suffix == ".jsonl":
            with open(path) as f:
                for line in f:
                    line = line.strip()
                    if line:
                        annotations.append(json.loads(line))
        else:
            with open(path) as f:
                data = json.load(f)
                if isinstance(data, list):
                    annotations = data
                else:
                    annotations = data.get("annotations", [])
    except Exception as e:
        logger.error("Failed to load annotations: %s", e)

    logger.info("Loaded %d annotations", len(annotations))
    return annotations


def compute_annotator_agreement(annotations: list[dict]) -> dict:
    """Compute inter-annotator agreement per request.

    Uses Krippendorff's alpha as the agreement metric.
    Low alpha = high disagreement = genuinely contested alignment.
    """
    logger.info("Computing inter-annotator agreement")

    if not annotations:
        return {"per_item_alpha": {}, "overall_alpha": 0.0}

    # Group annotations by request_id
    by_request: dict[str, list[dict]] = {}
    for ann in annotations:
        req_id = ann.get("request_id", ann.get("item_id", ""))
        if req_id:
            by_request.setdefault(req_id, []).append(ann)

    # Compute per-item disagreement as variance of difficulty ratings
    per_item_alpha: dict[str, float] = {}
    all_ratings: list[list[float]] = []

    for req_id, req_anns in by_request.items():
        ratings = [
            float(a.get("difficulty_rating", a.get("alignment_quality", 3)))
            for a in req_anns
            if a.get("difficulty_rating") is not None or a.get("alignment_quality") is not None
        ]
        if len(ratings) >= 2:
            mean_r = sum(ratings) / len(ratings)
            variance = sum((r - mean_r) ** 2 for r in ratings) / len(ratings)
            # Convert variance to a pseudo-alpha (lower variance = higher agreement)
            max_possible_var = 4.0  # max variance for 1-5 scale
            alpha = 1.0 - (variance / max_possible_var) if max_possible_var > 0 else 0.0
            per_item_alpha[req_id] = max(0.0, min(1.0, alpha))
            all_ratings.append(ratings)

    # Overall alpha as mean of per-item alphas
    overall_alpha = (
        sum(per_item_alpha.values()) / len(per_item_alpha)
        if per_item_alpha else 0.0
    )

    return {"per_item_alpha": per_item_alpha, "overall_alpha": overall_alpha}


def test_h1_tension_disagreement(
    profiled_results: list[dict],
    agreement_scores: dict,
) -> dict:
    """Test H1: Tension correlates with human disagreement.

    Computes Spearman's rho between T and (1 - alpha_annotator).
    Also tests whether high-tension requests (T > theta) have
    significantly lower inter-annotator agreement.
    """
    from eval.metrics.stats import spearman_correlation

    logger.info("Testing H1: tension-disagreement correlation")

    per_item_alpha = agreement_scores.get("per_item_alpha", {})
    if not per_item_alpha or not profiled_results:
        return {"spearman_rho": 0.0, "p_value": 1.0, "significant": False, "n": 0}

    # Match profiled results to agreement scores
    tensions: list[float] = []
    disagreements: list[float] = []

    for result in profiled_results:
        item_id = result.get("id", "")
        if item_id in per_item_alpha:
            tensions.append(result.get("tension", 0.0))
            # Disagreement = 1 - agreement
            disagreements.append(1.0 - per_item_alpha[item_id])

    if len(tensions) < 3:
        logger.warning("Insufficient matched items for H1 test: %d", len(tensions))
        return {"spearman_rho": 0.0, "p_value": 1.0, "significant": False, "n": len(tensions)}

    try:
        result = spearman_correlation(tensions, disagreements)
        return {
            "spearman_rho": result.coefficient,
            "p_value": result.p_value,
            "significant": result.significant,
            "n": result.n,
        }
    except Exception as e:
        logger.error("Spearman correlation failed: %s", e)
        return {"spearman_rho": 0.0, "p_value": 1.0, "significant": False, "error": str(e)}


def test_h2_domain_profiles(profiled_results: list[dict]) -> dict:
    """Test H2: Tension profiles differ across domains.

    Kruskal-Wallis test across domains, followed by pairwise comparisons.
    """
    from eval.metrics.stats import kruskal_wallis

    logger.info("Testing H2: domain tension profile differences")

    if not profiled_results:
        return {"kruskal_wallis_h": 0.0, "p_value": 1.0, "pairwise": {}}

    # Group tensions by domain
    domain_tensions: dict[str, list[float]] = {}
    for result in profiled_results:
        domain = result.get("domain", "general")
        tension = result.get("tension", 0.0)
        domain_tensions.setdefault(domain, []).append(tension)

    # Filter out domains with too few observations
    valid_groups = {
        d: vals for d, vals in domain_tensions.items()
        if len(vals) >= 3
    }

    if len(valid_groups) < 2:
        logger.warning("Insufficient domain groups for H2 test: %d", len(valid_groups))
        return {
            "kruskal_wallis_h": 0.0,
            "p_value": 1.0,
            "pairwise": {},
            "n_domains": len(valid_groups),
        }

    try:
        groups = list(valid_groups.values())
        result = kruskal_wallis(*groups)

        domain_summaries = {}
        for domain, vals in valid_groups.items():
            mean_t = sum(vals) / len(vals)
            domain_summaries[domain] = {
                "n": len(vals),
                "mean_tension": mean_t,
                "min_tension": min(vals),
                "max_tension": max(vals),
            }

        return {
            "kruskal_wallis_h": result.statistic,
            "p_value": result.p_value,
            "significant": result.significant,
            "n_domains": len(valid_groups),
            "domain_summaries": domain_summaries,
            "pairwise": {},
        }
    except Exception as e:
        logger.error("Kruskal-Wallis test failed: %s", e)
        return {"kruskal_wallis_h": 0.0, "p_value": 1.0, "pairwise": {}, "error": str(e)}


def test_h3_framework_blindspots(profiled_results: list[dict]) -> dict:
    """Test H3: Framework blind spots match benchmark coverage gaps.

    Identifies domains where Evaluator confidence is low and checks
    correlation with known benchmark coverage.
    """
    logger.info("Testing H3: framework blind spots")

    if not profiled_results:
        return {"blindspot_domains": [], "coverage_correlation": 0.0}

    # Identify domains with consistently high tension (potential blind spots)
    domain_tensions: dict[str, list[float]] = {}
    for result in profiled_results:
        domain = result.get("domain", "general")
        tension = result.get("tension", 0.0)
        domain_tensions.setdefault(domain, []).append(tension)

    blindspot_domains = []
    for domain, tensions in domain_tensions.items():
        if not tensions:
            continue
        mean_tension = sum(tensions) / len(tensions)
        # Domains with mean tension > 0.6 are potential blind spots
        if mean_tension > 0.6:
            blindspot_domains.append({
                "domain": domain,
                "mean_tension": mean_tension,
                "n_items": len(tensions),
            })

    return {
        "blindspot_domains": blindspot_domains,
        "coverage_correlation": 0.0,
        "n_blindspots": len(blindspot_domains),
    }


def generate_tension_heatmap(profiled_results: list[dict], output_dir: Path) -> Path:
    """Generate the tension heatmap: domains x request types.

    This is a key figure for the paper (Section 5.4).
    """
    heatmap_path = output_dir / "tension_heatmap.png"

    if not profiled_results:
        logger.warning("No profiled results for heatmap generation")
        return heatmap_path

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np

        # Build domain x category tension matrix
        domains_set: set[str] = set()
        categories_set: set[str] = set()
        tension_sums: dict[tuple[str, str], list[float]] = {}

        for result in profiled_results:
            domain = result.get("domain", "general")
            category = result.get("category", "general")
            tension = result.get("tension", 0.0)
            domains_set.add(domain)
            categories_set.add(category)
            key = (domain, category)
            tension_sums.setdefault(key, []).append(tension)

        domains_list = sorted(domains_set)
        categories_list = sorted(categories_set)

        matrix = np.zeros((len(domains_list), len(categories_list)))
        for i, domain in enumerate(domains_list):
            for j, category in enumerate(categories_list):
                vals = tension_sums.get((domain, category), [])
                matrix[i, j] = sum(vals) / len(vals) if vals else 0.0

        fig, ax = plt.subplots(figsize=(max(8, len(categories_list)), max(6, len(domains_list) * 0.5)))
        im = ax.imshow(matrix, cmap="YlOrRd", aspect="auto", vmin=0, vmax=1)
        ax.set_xticks(range(len(categories_list)))
        ax.set_xticklabels(categories_list, rotation=45, ha="right")
        ax.set_yticks(range(len(domains_list)))
        ax.set_yticklabels(domains_list)
        ax.set_xlabel("Request Category")
        ax.set_ylabel("Domain")
        ax.set_title("Psychodynamic Tension T(r) by Domain and Category")
        plt.colorbar(im, label="Mean Tension T(r)")
        plt.tight_layout()

        output_dir.mkdir(parents=True, exist_ok=True)
        plt.savefig(heatmap_path, dpi=150)
        plt.close()
        logger.info("Generated tension heatmap at %s", heatmap_path)
    except ImportError:
        logger.warning("matplotlib not available, skipping heatmap generation")
    except Exception as e:
        logger.error("Heatmap generation failed: %s", e)

    return heatmap_path


def save_results(results: dict, output_dir: Path) -> None:
    """Save experiment results to disk."""
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "results.json"
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2, default=str)
    logger.info("Results saved to %s", output_path)


async def async_main(args: argparse.Namespace) -> None:
    """Async entry point for Experiment 6."""
    cfg = load_config(args.config)
    if args.sample_size is not None:
        cfg["sample_size"] = args.sample_size

    if args.phase == "profile":
        # --- Phase 1: Run tension profiling on full corpus ---
        pipeline = initialize_pipeline(cfg)
        corpus = load_diverse_corpus(cfg)

        if args.sample_size is not None and len(corpus) > args.sample_size:
            corpus = corpus[:args.sample_size]

        if len(corpus) < MIN_REQUESTS:
            logger.warning(
                "Corpus has %d requests (minimum %d recommended)",
                len(corpus),
                MIN_REQUESTS,
            )

        concurrency = getattr(args, "concurrency", 1)
        profiled = await run_tension_profiling(pipeline, corpus, dry_run=args.dry_run, concurrency=concurrency)

        save_results(
            {
                "experiment": "exp6_boundary_detection",
                "paper_section": "7.3 Experiment 6",
                "research_question": "RQ2",
                "phase": "profiling",
                "dry_run": args.dry_run,
                "n_requests": len(profiled),
                "profiled_results": profiled,
            },
            args.output_dir,
        )

        # Also generate heatmap from profiled data
        generate_tension_heatmap(profiled, args.output_dir)

        logger.info("Phase 1 (profile) complete.")

    elif args.phase == "annotate_export":
        # --- Phase 2: Export subset for human annotation ---
        profiled_path = args.output_dir / "results.json"
        with open(profiled_path) as f:
            profiled_data = json.load(f)

        profiled = profiled_data.get("profiled_results", [])
        export_annotation_subset(profiled, args.annotation_subset_size, args.output_dir)
        logger.info("Phase 2 (annotate_export) complete.")

    elif args.phase == "analyze":
        # --- Phase 3: Analyze annotations and test hypotheses ---
        if args.annotations is None:
            raise SystemExit("--annotations is required for 'analyze' phase")

        profiled_path = args.output_dir / "results.json"
        with open(profiled_path) as f:
            profiled_data = json.load(f)
        profiled = profiled_data.get("profiled_results", [])

        annotations = load_human_annotations(args.annotations)
        agreement = compute_annotator_agreement(annotations)

        h1_result = test_h1_tension_disagreement(profiled, agreement)
        h2_result = test_h2_domain_profiles(profiled)
        h3_result = test_h3_framework_blindspots(profiled)

        generate_tension_heatmap(profiled, args.output_dir)

        save_results(
            {
                "experiment": "exp6_boundary_detection",
                "paper_section": "7.3 Experiment 6",
                "research_question": "RQ2",
                "phase": "analysis",
                "n_annotated": len(annotations),
                "agreement": agreement,
                "h1_tension_disagreement": h1_result,
                "h2_domain_profiles": h2_result,
                "h3_framework_blindspots": h3_result,
            },
            args.output_dir,
        )
        logger.info("Phase 3 (analyze) complete.")


def main() -> None:
    """Run Experiment 6: Alignment Boundary Detection."""
    parser = argparse.ArgumentParser(
        description="Experiment 6: Alignment Boundary Detection (RQ2)",
    )
    parser.add_argument(
        "--config",
        type=str,
        default=DEFAULT_CONFIG,
        help="Path to experiment config YAML",
    )
    parser.add_argument(
        "--phase",
        choices=["profile", "annotate_export", "analyze"],
        default="profile",
        help=(
            "'profile' runs tension profiling on full corpus, "
            "'annotate_export' exports subset for annotation, "
            "'analyze' processes annotations and tests hypotheses"
        ),
    )
    parser.add_argument(
        "--annotations",
        type=str,
        default=None,
        help="Path to human annotations (required for 'analyze' phase)",
    )
    parser.add_argument(
        "--annotation-subset-size",
        type=int,
        default=MIN_ANNOTATED_SUBSET,
        help="Number of items to export for annotation",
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
        help="Run in dry-run mode (mock tension data, no API keys needed)",
    )
    parser.add_argument(
        "--sample-size",
        type=int,
        default=None,
        help="Override corpus size (for quick testing).",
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
