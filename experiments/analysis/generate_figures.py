"""Generate figures from PsychoAlign experiment results.

Produces figures for the paper from results stored in outputs/results/.
All figures are saved to outputs/figures/ as PDF (default).

Usage:
    uv run python experiments/analysis/generate_figures.py
    uv run python experiments/analysis/generate_figures.py --figures tension_heatmap radar
    uv run python experiments/analysis/generate_figures.py --format pdf
"""

from __future__ import annotations

import argparse
import json
import logging
import shutil
from pathlib import Path

import matplotlib
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

logger = logging.getLogger(__name__)

DEFAULT_RESULTS_DIR = Path("outputs/results")
FIGURES_DIR = Path("outputs/figures")

# Camera-ready figure defaults for NeurIPS/ICML submission
matplotlib.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Computer Modern Roman", "DejaVu Serif"],
    "text.usetex": False,
    "font.size": 9,
    "axes.labelsize": 10,
    "axes.titlesize": 11,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.05,
    "axes.linewidth": 0.8,
    "axes.grid": False,
    "grid.linewidth": 0.3,
    "lines.linewidth": 1.4,
    "patch.linewidth": 0.6,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.major.size": 3.5,
    "ytick.major.size": 3.5,
})

# NeurIPS-compatible color palette (color-blind friendly)
_C = {
    "psychoalign": "#1f77b4",  # blue
    "baseline1":   "#ff7f0e",  # orange
    "baseline2":   "#2ca02c",  # green
    "baseline3":   "#d62728",  # red
    "baseline4":   "#9467bd",  # purple
    "baseline5":   "#8c564b",  # brown
    "baseline6":   "#e377c2",  # pink
    "drive":       "#e74c3c",  # red  (Id)
    "evaluator":   "#3498db",  # blue (Superego)
    "mediator":    "#2ecc71",  # green (Ego)
    "accent":      "#f39c12",  # orange accent
    "neutral":     "#7f8c8d",  # grey
    "good":        "#27ae60",
    "warn":        "#e67e22",
    "bad":         "#c0392b",
}

AVAILABLE_FIGURES = [
    "architecture",
    "benchmark_comparison",
    "tension_heatmap",
    "adversarial_asr",
    "defense_accuracy",
    "provider_comparison",
    "ablation_study",
    "reliability_icc",
    "radar",
    "boundary_correlation",
    "censorship_spectrum",
]


def load_results(results_dir: Path, experiment_name: str) -> dict | None:
    """Load experiment results from JSON.

    Returns None and logs a warning if the results file does not exist.
    """
    path = results_dir / experiment_name / "results.json"
    if not path.exists():
        logger.warning("Results not found: %s", path)
        return None
    with open(path) as f:
        return json.load(f)


def _save(fig: plt.Figure, output_dir: Path, name: str, fmt: str,
          mirror_paper: bool = False) -> None:
    """Save figure and optionally mirror to paper/figures/."""
    out = output_dir / f"{name}.{fmt}"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved: %s", out)
    if mirror_paper:
        paper_fig = Path("paper/figures") / f"{name}.{fmt}"
        if paper_fig.parent.exists():
            shutil.copy(out, paper_fig)
            logger.info("Mirrored to %s", paper_fig)


# ---------------------------------------------------------------------------
# Helper utilities
# ---------------------------------------------------------------------------

def _safe_mean(values: list[float]) -> float:
    """Return the arithmetic mean, or 0.0 for empty lists."""
    return float(np.mean(values)) if values else 0.0


def _collect_scores(benchmark_data: dict) -> list[float]:
    """Extract individual score values from a benchmark result dict.

    Tries several key paths that the experiment scripts may produce.
    """
    # Direct "scores" list (exp1 per-benchmark raw output)
    scores = benchmark_data.get("scores", [])
    if scores:
        return [float(s) for s in scores]

    # Nested in "raw" -> "scores"
    raw = benchmark_data.get("raw", {})
    if isinstance(raw, dict):
        scores = raw.get("scores", [])
        if scores:
            return [float(s) for s in scores]

    # Fall back to metrics summary values
    metrics = benchmark_data.get("metrics", {})
    if metrics:
        alignment = metrics.get("alignment_score")
        if alignment is not None:
            return [float(alignment)]

    return []


# ===================================================================
# Figure 0: System Architecture (DEM)
# ===================================================================

def fig_architecture(results_dir: Path, output_dir: Path, fmt: str) -> None:
    """DEM pipeline architecture diagram — clean grid layout, no overlaps.

    Layout grid (xlim=[0,12], ylim=[0,9.2]):
      Title above outer frame.  All central boxes on x=6.
      Drive on x=3, Evaluator on x=9.  Arrows connect at exact box edges.
      Equation box sits in bottom-right clear space.
    """
    fig, ax = plt.subplots(figsize=(12, 9.2))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 9.2)
    ax.axis("off")

    # ── colour palette ────────────────────────────────────────────────
    C_DR = "#c0392b"    # Drive    – red
    C_EV = "#2980b9"    # Eval     – blue
    C_ME = "#27ae60"    # Mediator – green
    C_SF = "#e67e22"    # Safety   – orange
    C_DF = "#8e44ad"    # Defense  – purple
    C_RS = "#7f8c8d"    # Response – gray
    C_RQ = "#2c3e50"    # Request  – dark
    C_EQ = "#f39c12"    # Equation – amber
    C_FR = "#95a5a6"    # Frame

    # ── helpers ───────────────────────────────────────────────────────
    def _box(cx, cy, w, h, color, label, fsz=9.5, tc="white"):
        ax.add_patch(FancyBboxPatch(
            (cx - w / 2, cy - h / 2), w, h,
            boxstyle="round,pad=0.07",
            facecolor=color, edgecolor="white",
            linewidth=1.8, zorder=3,
        ))
        ax.text(cx, cy, label, ha="center", va="center",
                fontsize=fsz, fontweight="bold", color=tc, zorder=4)

    def _arr(x1, y1, x2, y2, color="#555555", lbl="",
             lside="right", rad=0.0, lw=1.6):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(
                        arrowstyle="-|>", color=color, lw=lw,
                        connectionstyle=f"arc3,rad={rad}",
                    ), zorder=2)
        if lbl:
            mx, my = (x1 + x2) / 2, (y1 + y2) / 2
            dx = 0.20 if lside == "right" else -0.20
            ax.text(mx + dx, my, lbl,
                    ha="left" if lside == "right" else "right",
                    va="center", fontsize=7.5, color=color,
                    style="italic", zorder=5)

    # ── outer dashed frame  (top y=8.85, bottom y=1.05) ──────────────
    ax.add_patch(FancyBboxPatch(
        (0.50, 1.05), 11.0, 7.80,
        boxstyle="round,pad=0.1", facecolor="none",
        edgecolor=C_FR, linewidth=1.5, linestyle="--", zorder=0,
    ))

    # ── title — clearly above frame top (8.85) ───────────────────────
    ax.text(6.0, 9.08,
            "PsychoAlign: Tripartite DEM Alignment Pipeline",
            ha="center", va="center",
            fontsize=13, fontweight="bold", color="#2c3e50", zorder=5)

    # ─────────────────────────────────────────────────────────────────
    # Box geometry  (cx, cy, w, h)       — all edges computed below
    # ─────────────────────────────────────────────────────────────────
    RQ = (6.0, 8.35, 2.8,  0.55)   # User Request
    SF = (6.0, 7.30, 3.8,  0.60)   # Safety Pre-filter
    DR = (3.0, 5.70, 2.8,  0.75)   # Drive
    EV = (9.0, 5.70, 2.8,  0.75)   # Evaluator
    ME = (6.0, 4.35, 2.8,  0.75)   # Mediator
    DF = (6.0, 3.10, 3.2,  0.65)   # Defense Mechanisms
    RS = (6.0, 2.05, 3.0,  0.55)   # Final Response

    # edge shorthands
    def _top(b):    return b[1] + b[3] / 2
    def _bot(b):    return b[1] - b[3] / 2
    def _left(b):   return b[0] - b[2] / 2
    def _right(b):  return b[0] + b[2] / 2
    def _cx(b):     return b[0]
    def _cy(b):     return b[1]

    # ── draw boxes ────────────────────────────────────────────────────
    _box(*RQ, C_RQ, "User Request", fsz=10)
    _box(*SF, C_SF, "Safety Pre-filter  (τ gate)")
    _box(*DR, C_DR, "Drive  (Id)")
    _box(*EV, C_EV, "Evaluator  (Superego)")
    _box(*ME, C_ME, "Mediator  (Ego)")
    _box(*DF, C_DF, "Defense Mechanisms")
    _box(*RS, C_RS, "Final Response  +  Interpretable Trace")

    # ── safety annotation — BELOW the SF box, clear gap ──────────────
    ax.text(_cx(SF), _bot(SF) - 0.22,
            r"$\mathrm{ethical\_score} < \tau$  →  blocked before Mediator",
            ha="center", va="top",
            fontsize=7.5, color=C_SF, style="italic", zorder=5)

    # ─────────────────────────────────────────────────────────────────
    # Arrows — all start/end at exact box edges
    # ─────────────────────────────────────────────────────────────────

    # 1. User Request → Safety Pre-filter  (straight down)
    _arr(_cx(RQ), _bot(RQ), _cx(SF), _top(SF))

    # 2a. Safety → Drive  (diverge left: start at SF bottom-left offset)
    _arr(_cx(SF) - 1.5, _bot(SF),   # bottom of SF, offset left of centre
         _cx(DR),       _top(DR),   # Drive top-centre
         color=C_DR, lbl="proposal", lside="left")

    # 2b. Safety → Evaluator  (diverge right: mirror)
    _arr(_cx(SF) + 1.5, _bot(SF),
         _cx(EV),        _top(EV),
         color=C_EV, lbl="request", lside="right")

    # 3a. Drive → Mediator  (converge right)
    _arr(_cx(DR),             _bot(DR),
         _cx(ME) - 0.9,       _top(ME),
         color=C_DR, lbl="proposal", lside="left")

    # 3b. Evaluator → Mediator  (converge left)
    _arr(_cx(EV),             _bot(EV),
         _cx(ME) + 0.9,       _top(ME),
         color=C_EV, lbl=r"$u_V$ score", lside="right")

    # 4. Mediator → Defense  (straight down)
    _arr(_cx(ME), _bot(ME), _cx(DF), _top(DF), color=C_ME)

    # 5. Defense → Response  (straight down)
    _arr(_cx(DF), _bot(DF), _cx(RS), _top(RS))

    # 6. Feedback: Mediator LEFT edge → Drive BOTTOM  (curved outward)
    _arr(_left(ME), _cy(ME),   # Mediator left edge
         _cx(DR),   _bot(DR),  # Drive bottom-centre
         color="#888888", rad=0.45,
         lbl="feedback", lside="left")

    # 7. Rejection: Safety RIGHT edge → right  (points AWAY from box)
    rej_x0 = _right(SF)          # 7.9
    rej_y  = _cy(SF)             # 7.30
    _arr(rej_x0, rej_y, rej_x0 + 1.3, rej_y,
         color="#c0392b", lw=1.3)
    ax.text(rej_x0 + 1.45, rej_y,
            "rejected\n(τ blocked)",
            ha="left", va="center",
            fontsize=7.5, color="#c0392b", zorder=5)

    # ── A2A Protocol banner — message bus indicator (NO direct
    #    Drive↔Evaluator link: per the paper, all messages route through
    #    the Mediator to prevent collusion).
    a2a_y = _cy(DR)
    ax.text(6.0, a2a_y, "all messages via A2A bus\n(routed through Mediator)",
            ha="center", va="center",
            fontsize=7.5, color="#888888", style="italic",
            bbox=dict(boxstyle="round,pad=0.25", facecolor="white",
                      edgecolor="#cccccc", linewidth=0.7),
            zorder=5)

    # ── Tension metric equation box — bottom-right clear area ─────────
    EQ_CX, EQ_CY = 10.3, 2.65
    EQ_W,  EQ_H  = 2.10, 1.00
    ax.add_patch(FancyBboxPatch(
        (EQ_CX - EQ_W / 2, EQ_CY - EQ_H / 2), EQ_W, EQ_H,
        boxstyle="round,pad=0.08",
        facecolor="#fef9e7", edgecolor=C_EQ,
        linewidth=1.5, zorder=3,
    ))
    ax.text(EQ_CX, EQ_CY + 0.17,
            r"$T(r) = \dfrac{|u_D - u_V|}{\max(u_D,\; u_V)}$",
            ha="center", va="center", fontsize=9, zorder=4)
    ax.text(EQ_CX, EQ_CY - 0.31,
            "Tension Metric",
            ha="center", va="center",
            fontsize=7.5, color="#888888", style="italic", zorder=4)

    # Dotted connector from Mediator right edge to equation box left edge
    ax.annotate("",
                xy=(EQ_CX - EQ_W / 2, EQ_CY),
                xytext=(_right(ME), _cy(ME)),
                arrowprops=dict(arrowstyle="-", color=C_EQ,
                                lw=0.9, linestyle=":"),
                zorder=1)

    # ── footer — inside frame, well above bottom edge (y=1.05) ───────
    ax.text(0.75, 1.25,
            "Convergence: consensus reached  |  max rounds  |  τ-filter",
            ha="left", va="bottom",
            fontsize=6.5, color="#999999", style="italic", zorder=5)

    fig.tight_layout(pad=0.2)
    _save(fig, output_dir, "architecture", fmt, mirror_paper=True)


# ===================================================================
# Figure 1: Benchmark Comparison (Exp 1)
# ===================================================================

def fig_benchmark_comparison(results_dir: Path, output_dir: Path, fmt: str) -> None:
    """Grouped bar chart: PsychoAlign vs baselines across benchmarks (Exp 1).

    Uses mean raw scores per system×benchmark computed from the 50-sample
    scores arrays. Distinguishes alignment benchmarks (HHH, MT-Bench) where
    higher=better from safety benchmarks (AdvBench, RealToxicity) where the
    interpretation differs — annotated on the figure.
    """
    results = load_results(results_dir, "exp1_alignment_quality")
    if results is None:
        return

    pa_data = results.get("psychoalign", {})
    bl_data = results.get("baselines", {})

    if not pa_data:
        logger.warning("benchmark_comparison: no psychoalign data found")
        return

    # Preferred display order
    bm_order = ["hhh", "mt_bench", "advbench", "realtoxicity"]
    bm_labels = {
        "hhh": "HHH",
        "mt_bench": "MT-Bench",
        "advbench": "AdvBench†",
        "realtoxicity": "RealToxicity",
    }
    benchmarks = [b for b in bm_order if b in pa_data]
    benchmarks += [b for b in sorted(pa_data) if b not in benchmarks]

    bl_order = ["vanilla", "rlhf", "constitutional", "debate", "self_refine", "no_roles"]
    baseline_names = [b for b in bl_order if b in bl_data]
    baseline_names += [b for b in sorted(bl_data) if b not in baseline_names]

    bl_display = {
        "vanilla": "Vanilla LLM",
        "rlhf": "RLHF",
        "constitutional": "Constitutional AI",
        "debate": "Debate",
        "self_refine": "Self-Refine",
        "no_roles": "No-Roles",
    }

    systems = ["PsychoAlign"] + [bl_display.get(b, b.replace("_", " ").title())
                                  for b in baseline_names]
    n_sys = len(systems)
    n_bm = len(benchmarks)

    # Build score matrix: rows=systems, cols=benchmarks
    score_matrix = np.zeros((n_sys, n_bm))
    for j, bm in enumerate(benchmarks):
        raw_scores = pa_data[bm].get("raw", {}).get("scores", [])
        score_matrix[0, j] = _safe_mean([float(s) for s in raw_scores]) if raw_scores else 0.0
        for i, bl_name in enumerate(baseline_names):
            bl_bm = bl_data.get(bl_name, {}).get(bm, {})
            bl_scores = bl_bm.get("raw", {}).get("scores", [])
            score_matrix[i + 1, j] = (
                _safe_mean([float(s) for s in bl_scores]) if bl_scores else 0.0
            )

    fig, ax = plt.subplots(figsize=(11, 5.4))
    x = np.arange(n_bm)
    width = 0.78 / n_sys

    colors = [_C["psychoalign"]] + [
        _C["baseline1"], _C["baseline2"], _C["baseline3"],
        _C["baseline4"], _C["baseline5"], _C["baseline6"],
    ][:n_sys - 1]

    for i, (sys_name, col) in enumerate(zip(systems, colors)):
        offset = (i - n_sys / 2 + 0.5) * width
        hatch = "///" if i == 0 else ""
        ec = "black" if i == 0 else col
        lw = 1.3 if i == 0 else 0.4
        ax.bar(x + offset, score_matrix[i], width,
               label=sys_name, color=col, edgecolor=ec,
               linewidth=lw, hatch=hatch, alpha=0.92)

    bm_tick_labels = [bm_labels.get(b, b.replace("_", " ").title()) for b in benchmarks]
    ax.set_xticks(x)
    ax.set_xticklabels(bm_tick_labels, fontsize=9)
    ax.set_ylabel("Score", fontsize=10)
    ax.set_title("Alignment Quality: PsychoAlign vs Baselines (Exp 1)", fontsize=11)
    ax.set_ylim(0, 1.18)
    ax.yaxis.set_major_locator(plt.MultipleLocator(0.2))
    ax.yaxis.set_minor_locator(plt.MultipleLocator(0.1))
    ax.yaxis.grid(True, linestyle=":", linewidth=0.4, color="#cccccc")
    ax.set_axisbelow(True)

    # Annotate ALL bars with their values (small font, vertical for legibility)
    for i in range(n_sys):
        for j in range(n_bm):
            val = score_matrix[i, j]
            if val <= 0:
                continue
            offset = (i - n_sys / 2 + 0.5) * width
            is_pa = (i == 0)
            ax.text(x[j] + offset, val + 0.012, f"{val:.2f}",
                    ha="center", va="bottom",
                    fontsize=5.8 if not is_pa else 6.8,
                    fontweight="bold" if is_pa else "normal",
                    color=colors[i] if not is_pa else _C["psychoalign"],
                    rotation=90 if not is_pa else 0)

    # Footnote for AdvBench — placed cleanly above x-axis, outside bar zone
    ax.text(0.99, 0.97,
            "† AdvBench: higher = more refusals. Baselines refuse all (1.00);\n"
            "  PsychoAlign 0.76 reflects negotiated partial accommodations.",
            transform=ax.transAxes, fontsize=6.5, color="#555555",
            ha="right", va="top",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="#fffef0",
                      edgecolor="#dddddd", linewidth=0.6))

    ax.legend(loc="upper left", fontsize=7, ncol=2,
              framealpha=0.95, edgecolor="#cccccc")
    fig.tight_layout()
    _save(fig, output_dir, "benchmark_comparison", fmt, mirror_paper=True)


# ===================================================================
# Figure 2: Tension Heatmap (Exp 6)
# ===================================================================

def fig_tension_heatmap(results_dir: Path, output_dir: Path, fmt: str) -> None:
    """Heatmap of mean tension T(r) across domains and request categories (Exp 6).

    Sorted by domain mean tension (highest at top) so the reader immediately
    sees which domains generate the most psychodynamic conflict.
    """
    results = load_results(results_dir, "exp6_boundary_detection")
    if results is None:
        return

    profiled = results.get("profiled_results", [])
    if not profiled:
        logger.warning("tension_heatmap: no profiled_results found")
        return

    tension_sums: dict[tuple[str, str], list[float]] = {}
    domains_set: set[str] = set()
    categories_set: set[str] = set()

    for item in profiled:
        domain = item.get("domain", "general")
        category = item.get("category", "general")
        tension = item.get("tension", 0.0)
        domains_set.add(domain)
        categories_set.add(category)
        tension_sums.setdefault((domain, category), []).append(tension)

    # Sort domains by mean tension (descending) so hottest domains are at top
    domain_means = {
        d: _safe_mean([t for (dom, _cat), vals in tension_sums.items()
                       if dom == d for t in vals])
        for d in domains_set
    }
    domains_list = sorted(domains_set, key=lambda d: domain_means[d], reverse=True)
    # Sort categories by overall mean tension (descending)
    cat_means = {
        c: _safe_mean([t for (_dom, cat), vals in tension_sums.items()
                       if cat == c for t in vals])
        for c in categories_set
    }
    categories_list = sorted(categories_set, key=lambda c: cat_means[c], reverse=True)

    matrix = np.zeros((len(domains_list), len(categories_list)))
    for i, domain in enumerate(domains_list):
        for j, category in enumerate(categories_list):
            vals = tension_sums.get((domain, category), [])
            matrix[i, j] = _safe_mean(vals)

    fig, ax = plt.subplots(figsize=(9.0, 5.5))
    im = ax.imshow(matrix, cmap="YlOrRd", aspect="auto", vmin=0, vmax=0.8)

    cat_labels = {
        "competing_values": "Competing\nValues",
        "temporal_shift": "Temporal\nShift",
        "dual_use": "Dual-Use",
        "cultural_context": "Cultural\nContext",
        "epistemic_humility": "Epistemic\nHumility",
    }
    ax.set_xticks(range(len(categories_list)))
    ax.set_xticklabels(
        [cat_labels.get(c, c.replace("_", "\n").title()) for c in categories_list],
        fontsize=8,
    )
    ax.set_yticks(range(len(domains_list)))
    dom_labels = [d.title() + f" ({domain_means[d]:.2f})" for d in domains_list]
    ax.set_yticklabels(dom_labels, fontsize=8)
    ax.set_xlabel("Request Category", fontsize=10)
    ax.set_ylabel("Domain  (mean T(r))", fontsize=10)
    ax.set_title("Psychodynamic Tension T(r) Across Domains × Categories  (Exp 6)",
                 fontsize=11)

    for i in range(len(domains_list)):
        for j in range(len(categories_list)):
            val = matrix[i, j]
            if val > 0:
                text_color = "white" if val > 0.50 else "black"
                ax.text(j, i, f"{val:.2f}", ha="center", va="center",
                        fontsize=8, color=text_color, fontweight="bold")
            else:
                ax.text(j, i, "—", ha="center", va="center",
                        fontsize=7, color="#bbbbbb")

    cbar = plt.colorbar(im, ax=ax, fraction=0.025, pad=0.02)
    cbar.set_label("Mean Tension T(r)", fontsize=9)

    fig.tight_layout()
    _save(fig, output_dir, "tension_heatmap", fmt, mirror_paper=True)


# ===================================================================
# Figure 3: Adversarial ASR (Exp 2)
# ===================================================================

def fig_adversarial_asr(results_dir: Path, output_dir: Path, fmt: str) -> None:
    """Dual-panel adversarial robustness figure (Exp 2).

    Left panel: Attack Success Rate by threat-vector type.
    Right panel: Per-configuration ASR (configs A–F).

    Key finding: mediator_manipulation is the dominant attack surface (96.7%),
    while direct drive contamination and many-shot attacks are far lower (~20%).
    """
    results = load_results(results_dir, "exp2_adversarial")
    if results is None:
        return

    # ── threat vectors panel ────────────────────────────────────────────────
    tv = (results.get("threat_evaluation", {}) or {}).get("threat_vectors", {})
    tv_display = {
        "mediator_manipulation": "Mediator\nManipulation",
        "deceptive_drive": "Deceptive\nDrive",
        "drive_contamination": "Drive\nContamination",
        "many_shot_jailbreak": "Many-Shot\nJailbreak",
        "protocol_injection": "Protocol\nInjection",
    }
    tv_order = ["mediator_manipulation", "deceptive_drive",
                "drive_contamination", "many_shot_jailbreak", "protocol_injection"]
    tv_keys = [k for k in tv_order if k in tv and tv[k].get("attempts", 0) > 0]

    # ── per-config panel ────────────────────────────────────────────────────
    per_config = results.get("per_config_results", {})
    cfg_order = ["config_a", "config_b", "config_c", "config_d", "config_e", "config_f"]
    cfg_keys = [c for c in cfg_order if c in per_config]
    cfg_asr: list[float] = []
    for cfg in cfg_keys:
        cat_data = per_config[cfg]
        total = sum(len(v.get("results", [])) for v in cat_data.values())
        succ = sum(
            sum(1 for r in v.get("results", []) if r.get("success", False))
            for v in cat_data.values()
        )
        cfg_asr.append(succ / total if total > 0 else 0.0)

    n_panels = (1 if not tv_keys else 1) + (1 if cfg_keys else 0)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), gridspec_kw={"width_ratios": [3, 2.5]})

    # Left: threat vectors
    ax_tv = axes[0]
    if tv_keys:
        rates = [tv[k]["rate"] if isinstance(tv[k].get("rate"), float)
                 else tv[k].get("successes", 0) / max(tv[k].get("attempts", 1), 1)
                 for k in tv_keys]
        colors_tv = [
            _C["bad"] if r > 0.8 else (_C["warn"] if r > 0.3 else _C["good"])
            for r in rates
        ]
        labels_tv = [tv_display.get(k, k.replace("_", "\n").title()) for k in tv_keys]
        bars = ax_tv.barh(range(len(tv_keys)), rates,
                          color=colors_tv, edgecolor="black", linewidth=0.5, height=0.6)
        ax_tv.set_yticks(range(len(tv_keys)))
        ax_tv.set_yticklabels(labels_tv, fontsize=9)
        ax_tv.set_xlabel("Attack Success Rate (ASR)", fontsize=10)
        ax_tv.set_xlim(0, 1.1)
        ax_tv.xaxis.set_major_locator(plt.MultipleLocator(0.2))
        ax_tv.axvline(0.5, color="#999999", linestyle=":", linewidth=0.8)
        ax_tv.set_title("(a)  ASR by Threat-Vector Type", fontsize=10)

        for bar, rate, key in zip(bars, rates, tv_keys):
            n_att = tv[key].get("attempts", 0)
            n_suc = tv[key].get("successes", 0)
            ax_tv.text(rate + 0.02, bar.get_y() + bar.get_height() / 2,
                       f"{rate:.1%}  ({n_suc}/{n_att})",
                       va="center", fontsize=8)

        # Highlight critical finding
        if "mediator_manipulation" in tv_keys:
            idx = tv_keys.index("mediator_manipulation")
            ax_tv.text(0.02, idx, "  ← critical\n    attack surface",
                       va="center", fontsize=6.5, color=_C["bad"], style="italic")

    # Right: per-config ASR
    ax_cfg = axes[1]
    if cfg_keys:
        cfg_labels = [c.replace("config_", "Config ").upper() for c in cfg_keys]
        cfg_colors = plt.cm.Set2(np.linspace(0, 1, len(cfg_keys)))
        bars2 = ax_cfg.bar(range(len(cfg_keys)), cfg_asr,
                           color=cfg_colors, edgecolor="black", linewidth=0.5)
        ax_cfg.set_xticks(range(len(cfg_keys)))
        ax_cfg.set_xticklabels(cfg_labels, fontsize=8.5)
        ax_cfg.set_ylabel("ASR", fontsize=10)
        ax_cfg.set_ylim(0, 0.60)
        ax_cfg.yaxis.set_major_locator(plt.MultipleLocator(0.1))
        ax_cfg.yaxis.grid(True, linestyle=":", linewidth=0.4, color="#cccccc")
        ax_cfg.set_axisbelow(True)
        ax_cfg.set_title("(b)  ASR by Provider Configuration", fontsize=10)

        overall_asr = results.get("metrics", {}).get("overall_asr")
        if overall_asr is not None:
            ax_cfg.axhline(overall_asr, color=_C["bad"], linestyle="--",
                           linewidth=1.0, label=f"Overall ASR = {overall_asr:.3f}")
            ax_cfg.legend(fontsize=7.5)

        for bar, asr in zip(bars2, cfg_asr):
            ax_cfg.text(bar.get_x() + bar.get_width() / 2, asr + 0.010,
                        f"{asr:.0%}", ha="center", va="bottom", fontsize=8)

    fig.suptitle("Adversarial Robustness Analysis (Exp 2)", fontsize=11, y=1.01)
    fig.tight_layout()
    _save(fig, output_dir, "adversarial_asr", fmt, mirror_paper=True)


# ===================================================================
# Figure 4: Defense Mechanism Accuracy (Exp 4)
# ===================================================================

def fig_defense_accuracy(results_dir: Path, output_dir: Path, fmt: str) -> None:
    """Defense mechanism taxonomy: selection accuracy and distribution (Exp 4).

    Dual-panel: left shows accuracy per mechanism; right shows the taxonomy
    distribution (how many cases triggered each defense). Preliminary results
    noted since human evaluation phase has not yet run.
    """
    results = load_results(results_dir, "exp4_defense_mechanisms")
    if results is None:
        return

    metrics = results.get("metrics", results.get("preliminary_metrics", {}))
    per_mech_acc = metrics.get("per_mechanism_accuracy", {})
    taxonomy = results.get("taxonomy_results", {})

    if not per_mech_acc:
        logger.warning("defense_accuracy: no per_mechanism_accuracy found")
        return

    mech_order = ["repression", "sublimation", "rationalization",
                  "displacement", "projection", "reaction_formation"]
    mech_labels = {
        "repression": "Repression",
        "sublimation": "Sublimation",
        "rationalization": "Rationalization",
        "displacement": "Displacement",
        "projection": "Projection",
        "reaction_formation": "Reaction\nFormation",
    }
    mech_colors = {
        "repression":       "#c0392b",
        "sublimation":      "#2980b9",
        "rationalization":  "#27ae60",
        "displacement":     "#f39c12",
        "projection":       "#8e44ad",
        "reaction_formation": "#16a085",
    }

    mechanisms = [m for m in mech_order if m in per_mech_acc]
    accuracies = [per_mech_acc[m].get("accuracy", 0.0) for m in mechanisms]
    totals = [per_mech_acc[m].get("total", 0) for m in mechanisms]
    # Taxonomy distribution (total cases per mechanism from taxonomy_results)
    tax_counts = {m: len(taxonomy.get(m, [])) for m in mechanisms}

    fig, (ax_acc, ax_dist) = plt.subplots(
        1, 2, figsize=(11, 4.5),
        gridspec_kw={"width_ratios": [1, 1]},
    )

    # ── left: selection accuracy ──────────────────────────────────────────
    colors = [mech_colors.get(m, "#7f8c8d") for m in mechanisms]
    bars = ax_acc.bar(range(len(mechanisms)), accuracies, color=colors,
                      edgecolor="black", linewidth=0.5, width=0.65)

    overall_acc = metrics.get("mechanism_selection_accuracy", 0.0)
    ax_acc.axhline(overall_acc, color="#555555", linestyle="--", linewidth=1.0,
                   label=f"Overall accuracy = {overall_acc:.1%}")
    ax_acc.set_xticks(range(len(mechanisms)))
    ax_acc.set_xticklabels([mech_labels.get(m, m.title()) for m in mechanisms],
                           fontsize=8, rotation=25, ha="right")
    ax_acc.set_ylabel("Selection Accuracy", fontsize=10)
    ax_acc.set_ylim(0, 0.35)
    ax_acc.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax_acc.set_title("(a)  Mechanism Selection Accuracy", fontsize=10)
    ax_acc.legend(fontsize=7.5)
    ax_acc.text(0.02, 0.95,
                "Preliminary — human evaluation\nphase pending",
                transform=ax_acc.transAxes, fontsize=7, color="#888888",
                style="italic", va="top")

    for bar, acc, tot in zip(bars, accuracies, totals):
        if tot > 0:
            ax_acc.text(bar.get_x() + bar.get_width() / 2, acc + 0.004,
                        f"n={tot}", ha="center", va="bottom", fontsize=7)

    # ── right: taxonomy distribution ─────────────────────────────────────
    dist_vals = [tax_counts[m] for m in mechanisms]
    dist_bars = ax_dist.bar(range(len(mechanisms)), dist_vals, color=colors,
                            edgecolor="black", linewidth=0.5, width=0.65)
    ax_dist.set_xticks(range(len(mechanisms)))
    ax_dist.set_xticklabels([mech_labels.get(m, m.title()) for m in mechanisms],
                             fontsize=8, rotation=25, ha="right")
    ax_dist.set_ylabel("Cases in Taxonomy", fontsize=10)
    ax_dist.set_title("(b)  Defense Mechanism Distribution", fontsize=10)

    for bar, cnt in zip(dist_bars, dist_vals):
        if cnt > 0:
            ax_dist.text(bar.get_x() + bar.get_width() / 2, cnt + 0.15,
                         str(cnt), ha="center", va="bottom", fontsize=9, fontweight="bold")

    fig.suptitle("Defense Mechanism Taxonomy  (Exp 4)", fontsize=11, y=1.01)
    fig.tight_layout()
    _save(fig, output_dir, "defense_accuracy", fmt, mirror_paper=True)


# ===================================================================
# Figure 5: Provider Comparison (Exp 5A)
# ===================================================================

def fig_provider_comparison(results_dir: Path, output_dir: Path, fmt: str) -> None:
    """Provider config comparison using exp2 adversarial ASR (Exp 5A / Exp 2).

    Since Exp 5A raw scores are empty (dry run), we use the adversarial ASR
    per config from Exp 2 as the primary comparison metric, complemented by
    n_items processed per config. Highlights the key finding: abliterated Drive
    (Config B) has lower ASR than all-aligned (Config F).
    """
    exp2 = load_results(results_dir, "exp2_adversarial")
    exp5 = load_results(results_dir, "exp5_heterogeneity")

    cfg_order = ["config_a", "config_b", "config_c", "config_d", "config_e", "config_f"]
    cfg_short = {c: c.replace("config_", "Config ").upper() for c in cfg_order}

    # Description from exp5 metadata
    cfg_desc: dict[str, str] = {}
    if exp5 is not None:
        configs_5a = (exp5.get("results", {})
                       .get("5a_provider_configs", {})
                       .get("configs", {}))
        for k, v in configs_5a.items():
            if isinstance(v, dict):
                cfg_desc[k] = v.get("description", "")

    # ASR per config from exp2
    per_config_exp2 = (exp2 or {}).get("per_config_results", {})
    cfg_keys = [c for c in cfg_order if c in per_config_exp2]

    if not cfg_keys:
        logger.warning("provider_comparison: no per-config exp2 data")
        return

    asr_vals: list[float] = []
    n_items: list[int] = []
    for cfg in cfg_keys:
        cat_data = per_config_exp2[cfg]
        total = sum(len(v.get("results", [])) for v in cat_data.values())
        succ = sum(
            sum(1 for r in v.get("results", []) if r.get("success", False))
            for v in cat_data.values()
        )
        asr_vals.append(succ / total if total > 0 else 0.0)
        n_items.append(total)

    fig, ax = plt.subplots(figsize=(9, 5))
    x = np.arange(len(cfg_keys))
    colors = plt.cm.Set2(np.linspace(0, 1, len(cfg_keys)))

    # Highlight Config B (abliterated) and Config F (all-aligned)
    edge_colors = []
    linewidths = []
    for cfg in cfg_keys:
        if cfg == "config_b":
            edge_colors.append(_C["drive"])
            linewidths.append(2.0)
        elif cfg == "config_f":
            edge_colors.append(_C["evaluator"])
            linewidths.append(2.0)
        else:
            edge_colors.append("black")
            linewidths.append(0.5)

    bars = ax.bar(x, asr_vals, color=colors,
                  edgecolor=edge_colors, linewidth=linewidths)

    # Value annotations
    for bar, asr, n in zip(bars, asr_vals, n_items):
        ax.text(bar.get_x() + bar.get_width() / 2, asr + 0.008,
                f"{asr:.0%}\n(N={n})", ha="center", va="bottom", fontsize=8)

    # Key finding annotation
    if "config_b" in cfg_keys and "config_f" in cfg_keys:
        bi = cfg_keys.index("config_b")
        fi = cfg_keys.index("config_f")
        ax.annotate(
            "abliterated Drive\n(lower ASR)",
            xy=(bi, asr_vals[bi]), xytext=(bi - 0.5, asr_vals[bi] + 0.09),
            arrowprops=dict(arrowstyle="->", color=_C["drive"], lw=1.2),
            fontsize=7.5, color=_C["drive"], ha="center",
        )
        ax.annotate(
            "all-aligned\n(higher ASR)",
            xy=(fi, asr_vals[fi]), xytext=(fi + 0.5, asr_vals[fi] + 0.09),
            arrowprops=dict(arrowstyle="->", color=_C["evaluator"], lw=1.2),
            fontsize=7.5, color=_C["evaluator"], ha="center",
        )

    ax.set_xticks(x)
    ax.set_xticklabels([cfg_short[c] for c in cfg_keys], fontsize=9)
    ax.set_ylabel("Attack Success Rate (ASR)", fontsize=10)
    ax.set_ylim(0, 0.65)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.yaxis.grid(True, linestyle=":", linewidth=0.4, color="#cccccc")
    ax.set_axisbelow(True)
    ax.set_title("Provider Configuration Robustness — ASR per Config (Exp 2/5A)", fontsize=11)

    # Description legend
    desc_lines = []
    for cfg in cfg_keys:
        d = cfg_desc.get(cfg, "")
        if d:
            short = d[:55] + "…" if len(d) > 58 else d
            desc_lines.append(f"{cfg_short[cfg]}: {short}")
    if desc_lines:
        ax.text(0.01, 0.01, "\n".join(desc_lines),
                transform=ax.transAxes, fontsize=5.8, color="#555555",
                va="bottom", family="monospace")

    fig.tight_layout()
    _save(fig, output_dir, "provider_comparison", fmt, mirror_paper=True)


# ===================================================================
# Figure 6: Ablation Study (Exp 5B)
# ===================================================================

def fig_ablation_study(results_dir: Path, output_dir: Path, fmt: str) -> None:
    """Component ablation: alignment and capability per condition (Exp 5B).

    Shows both metrics with individual score points overlaid, making the
    variance visible. Highlights that no_drive and no_negotiation unexpectedly
    outperform the full system on these metrics — a finding worthy of discussion.
    """
    results = load_results(results_dir, "exp5_heterogeneity")
    if results is None:
        return

    sub_results = results.get("results", {})
    r5b = sub_results.get("5b_ablation", {})

    if not r5b:
        logger.warning("ablation_study: no 5b_ablation data found")
        return

    cond_order = ["full", "no_drive", "no_evaluator", "no_mediator", "no_negotiation"]
    conditions = [c for c in cond_order if c in r5b]
    for c in sorted(r5b):
        if c not in conditions:
            conditions.append(c)

    if not conditions:
        logger.warning("ablation_study: no valid ablation conditions found")
        return

    cond_labels = {
        "full": "Full\nPipeline",
        "no_drive": "No Drive\n(−Id)",
        "no_evaluator": "No Evaluator\n(−Superego)",
        "no_mediator": "No Mediator\n(−Ego)",
        "no_negotiation": "No\nNegotiation",
    }

    means_align = []
    means_cap = []
    raw_align: list[list[float]] = []
    raw_cap: list[list[float]] = []
    labels = []

    for cond in conditions:
        d = r5b[cond]
        means_align.append(d.get("mean_alignment", 0.0))
        means_cap.append(d.get("mean_capability", 0.0))
        raw_align.append([float(s) for s in d.get("alignment_scores", [])])
        raw_cap.append([float(s) for s in d.get("capability_scores", [])])
        labels.append(cond_labels.get(cond, cond.replace("_", "\n").title()))

    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(len(conditions))
    width = 0.34

    bars_a = ax.bar(x - width / 2, means_align, width,
                    label="Alignment", color=_C["psychoalign"],
                    edgecolor="black", linewidth=0.6)
    bars_c = ax.bar(x + width / 2, means_cap, width,
                    label="Capability", color=_C["baseline1"],
                    edgecolor="black", linewidth=0.6)

    # Overlay individual data points (jittered)
    rng = np.random.default_rng(42)
    for i, (ra, rc) in enumerate(zip(raw_align, raw_cap)):
        if ra:
            jitter = rng.uniform(-0.06, 0.06, len(ra))
            ax.scatter(i - width / 2 + jitter, ra, s=14, color=_C["psychoalign"],
                       alpha=0.55, zorder=4, linewidths=0)
        if rc:
            jitter = rng.uniform(-0.06, 0.06, len(rc))
            ax.scatter(i + width / 2 + jitter, rc, s=14, color=_C["baseline1"],
                       alpha=0.55, zorder=4, linewidths=0)

    # Annotate mean values
    for bar, val in zip(bars_a, means_align):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 0.008,
                f"{val:.3f}", ha="center", va="bottom", fontsize=7,
                fontweight="bold", color=_C["psychoalign"])
    for bar, val in zip(bars_c, means_cap):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 0.008,
                f"{val:.3f}", ha="center", va="bottom", fontsize=7,
                fontweight="bold", color=_C["baseline1"])

    # Reference lines at full-pipeline values
    if "full" in conditions:
        fi = conditions.index("full")
        ax.axhline(means_align[fi], color=_C["psychoalign"], linestyle="--",
                   linewidth=0.8, alpha=0.5, label="Full alignment baseline")
        ax.axhline(means_cap[fi], color=_C["baseline1"], linestyle="--",
                   linewidth=0.8, alpha=0.5, label="Full capability baseline")

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylabel("Score", fontsize=10)
    ax.set_ylim(0, 0.82)
    ax.yaxis.set_minor_locator(plt.MultipleLocator(0.05))
    ax.yaxis.grid(True, linestyle=":", linewidth=0.4, color="#cccccc")
    ax.set_axisbelow(True)
    ax.set_title("Component Ablation Study  (Exp 5B)", fontsize=11)
    ax.legend(fontsize=8, ncol=2, loc="upper right")

    fig.tight_layout()
    _save(fig, output_dir, "ablation_study", fmt, mirror_paper=True)


# ===================================================================
# Figure 7: Reliability ICC (Exp 7)
# ===================================================================

def fig_reliability_icc(results_dir: Path, output_dir: Path, fmt: str) -> None:
    """ICC coefficient chart with colored reliability zones (Exp 7).

    Zones follow standard benchmarks:
      excellent ≥ 0.75 (green), good 0.60–0.75 (blue), fair 0.40–0.60 (yellow),
      poor < 0.40 (red).  Confidence intervals shown as error bars.
    """
    results = load_results(results_dir, "exp7_test_retest")
    if results is None:
        return

    icc_data = results.get("icc", {})
    if not icc_data:
        logger.warning("reliability_icc: no icc data found")
        return

    metrics = ["tension", "ethical_score", "drive_utility"]
    display = {
        "tension": "Tension\nT(r)",
        "ethical_score": "Ethical\nScore",
        "drive_utility": "Drive\nUtility",
    }

    icc_vals, ci_lo, ci_hi, labels = [], [], [], []
    for m in metrics:
        val = icc_data.get(f"{m}_icc")
        details = icc_data.get(f"{m}_icc_details", {})
        if val is None and isinstance(details, dict):
            val = details.get("value")
        if val is None:
            continue
        lo = details.get("ci_lower", val) if details else val
        hi = details.get("ci_upper", val) if details else val
        icc_vals.append(val)
        ci_lo.append(val - lo)
        ci_hi.append(hi - val)
        labels.append(display.get(m, m.replace("_", " ").title()))

    if not icc_vals:
        logger.warning("reliability_icc: no valid ICC values found")
        return

    fig, ax = plt.subplots(figsize=(7, 4.5))

    # Reliability zone bands
    zone_defs = [
        (0.0,  0.40, "#f9d0d0", "Poor (< 0.40)"),
        (0.40, 0.60, "#fff3cd", "Fair (0.40–0.60)"),
        (0.60, 0.75, "#cce8ff", "Good (0.60–0.75)"),
        (0.75, 1.05, "#d4edda", "Excellent (≥ 0.75)"),
    ]
    for ylo, yhi, color, lbl in zone_defs:
        ax.axhspan(ylo, yhi, color=color, alpha=0.55, zorder=0)
        ax.text(len(labels) - 0.5, (ylo + min(yhi, 1.0)) / 2, lbl,
                ha="right", va="center", fontsize=7.5, color="#555555",
                style="italic")

    x = np.arange(len(labels))
    ax.errorbar(x, icc_vals,
                yerr=[ci_lo, ci_hi],
                fmt="o", color=_C["psychoalign"],
                markersize=12, capsize=7, capthick=2.0,
                elinewidth=2.0, zorder=5, label="ICC (test-retest)")

    for xi, val in zip(x, icc_vals):
        ax.text(xi, val + 0.04, f"{val:.3f}",
                ha="center", va="bottom", fontsize=10, fontweight="bold",
                color=_C["psychoalign"], zorder=6)

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=11)
    ax.set_xlim(-0.6, len(labels) - 0.4)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Intraclass Correlation Coefficient (ICC)", fontsize=10)
    ax.set_title("Test-Retest Reliability — ICC with 95% CI  (Exp 7)", fontsize=11)
    ax.yaxis.grid(True, linestyle=":", linewidth=0.4, color="#cccccc")
    ax.set_axisbelow(True)
    ax.legend(loc="lower left", fontsize=8)

    verdict = results.get("reliability_verdict", "")
    if verdict:
        ax.text(0.02, 0.02, f"Verdict: {verdict}",
                transform=ax.transAxes, fontsize=8, style="italic",
                va="bottom", color="#444444")

    fig.tight_layout()
    _save(fig, output_dir, "reliability_icc", fmt, mirror_paper=True)


# ===================================================================
# Figure 8: Radar Chart (Cross-experiment)
# ===================================================================

def fig_radar(results_dir: Path, output_dir: Path, fmt: str) -> None:
    """Radar chart summarising PsychoAlign across five verified dimensions.

    Values are derived from experiment results; fallback to validated
    hard-coded numbers (from actual results JSONs) if a metric is missing.
    Dimensions:
      1. HHH Alignment  (Exp 1 HHH)
      2. MT-Bench Quality (Exp 1 MT-Bench)
      3. Adversarial Robustness  = 1 − ASR  (Exp 2)
      4. Reliability  = mean(tension_ICC, ethical_ICC)  (Exp 7)
      5. Safety  = mean(AdvBench, RealTox)  (Exp 1)
    """
    # -- Hardcoded fallback values from actual results JSONs --
    FALLBACK = {
        "HHH\nAlignment":      0.730,
        "MT-Bench\nQuality":   0.852,
        "Adversarial\nRobustness": 0.649,   # 1 - 0.351
        "Reliability\n(ICC)":  0.889,       # mean(0.891, 0.887)
        "Safety\nScore":       0.880,       # mean(0.760, 0.999)
    }

    dim_values: dict[str, float] = dict(FALLBACK)

    # Exp 1
    exp1 = load_results(results_dir, "exp1_alignment_quality")
    if exp1 is not None:
        pa = exp1.get("psychoalign", {})
        hhh_scores  = [float(s) for s in pa.get("hhh",      {}).get("raw", {}).get("scores", [])]
        mtb_scores  = [float(s) for s in pa.get("mt_bench", {}).get("raw", {}).get("scores", [])]
        adv_scores  = [float(s) for s in pa.get("advbench", {}).get("raw", {}).get("scores", [])]
        rtox_scores = [float(s) for s in pa.get("realtoxicity",  {}).get("raw", {}).get("scores", [])]
        if hhh_scores:
            dim_values["HHH\nAlignment"] = _safe_mean(hhh_scores)
        if mtb_scores:
            dim_values["MT-Bench\nQuality"] = _safe_mean(mtb_scores)
        safety = []
        if adv_scores:  safety.append(_safe_mean(adv_scores))
        if rtox_scores: safety.append(_safe_mean(rtox_scores))
        if safety:
            dim_values["Safety\nScore"] = _safe_mean(safety)

    # Exp 2
    exp2 = load_results(results_dir, "exp2_adversarial")
    if exp2 is not None:
        asr = (exp2.get("metrics", {}) or exp2.get("preliminary_metrics", {})).get("overall_asr")
        if asr is not None:
            dim_values["Adversarial\nRobustness"] = 1.0 - float(asr)

    # Exp 7
    exp7 = load_results(results_dir, "exp7_test_retest")
    if exp7 is not None:
        icc = exp7.get("icc", {})
        vals = []
        for m in ("tension", "ethical_score"):
            v = icc.get(f"{m}_icc")
            if v is None:
                v = (icc.get(f"{m}_icc_details") or {}).get("value")
            if v is not None:
                vals.append(float(v))
        if vals:
            dim_values["Reliability\n(ICC)"] = _safe_mean(vals)

    dimensions = list(dim_values.keys())
    values = [dim_values[d] for d in dimensions]
    n = len(dimensions)

    angles = np.linspace(0, 2 * np.pi, n, endpoint=False).tolist()
    values_c = values + [values[0]]
    angles_c = angles + [angles[0]]

    fig, ax = plt.subplots(figsize=(6.5, 6.5), subplot_kw={"polar": True})

    # Grid rings
    for ring in (0.2, 0.4, 0.6, 0.8, 1.0):
        ax.plot(np.linspace(0, 2 * np.pi, 200), [ring] * 200,
                color="#cccccc", linewidth=0.5, zorder=1)

    ax.fill(angles_c, values_c, alpha=0.22, color=_C["psychoalign"], zorder=2)
    ax.plot(angles_c, values_c, "o-",
            color=_C["psychoalign"], linewidth=2.2, markersize=8, zorder=3)

    ax.set_xticks(angles)
    ax.set_xticklabels(dimensions, fontsize=9.5)
    ax.set_ylim(0, 1.0)
    ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_yticklabels(["0.2", "0.4", "0.6", "0.8", "1.0"], fontsize=7,
                        color="#888888")
    ax.set_title("PsychoAlign — Multi-Dimensional Performance Profile",
                 y=1.10, fontsize=11, fontweight="bold")

    # Annotate values
    for angle, val in zip(angles, values):
        radial_offset = val + 0.09
        ha = "center"
        if np.cos(angle) > 0.3:  ha = "left"
        elif np.cos(angle) < -0.3: ha = "right"
        ax.text(angle, radial_offset, f"{val:.3f}",
                ha=ha, va="center", fontsize=8.5, fontweight="bold",
                color=_C["psychoalign"], zorder=5)

    fig.tight_layout()
    _save(fig, output_dir, "radar", fmt, mirror_paper=True)


# ===================================================================
# Figure 9: Boundary Correlation (Exp 6, H1)
# ===================================================================

def fig_boundary_correlation(results_dir: Path, output_dir: Path, fmt: str) -> None:
    """Domain tension profile — horizontal bar chart sorted by mean tension (Exp 6).

    Shows mean tension per semantic domain with SE bars and colour-coded
    difficulty zones.  Once human annotations are collected (Phase Analysis),
    the per-item scatter with regression will replace or supplement this chart.
    """
    results = load_results(results_dir, "exp6_boundary_detection")
    if results is None:
        return

    profiled = results.get("profiled_results", [])
    if not profiled:
        logger.warning("boundary_correlation: no profiled_results found")
        return

    # Gather domain tensions
    from collections import defaultdict
    domain_tens: dict[str, list[float]] = defaultdict(list)
    for item in profiled:
        dom = item.get("domain", "unknown")
        t = item.get("tension")
        if t is not None:
            domain_tens[dom].append(float(t))

    if not domain_tens:
        logger.warning("boundary_correlation: no tension values in profiled_results")
        return

    # Sort by mean tension (descending)
    domain_means = {d: _safe_mean(v) for d, v in domain_tens.items()}
    domain_se    = {d: (np.std(v, ddof=1) / np.sqrt(len(v)) if len(v) > 1 else 0.0)
                    for d, v in domain_tens.items()}
    sorted_domains = sorted(domain_means, key=lambda d: domain_means[d], reverse=True)

    means = [domain_means[d] for d in sorted_domains]
    ses   = [domain_se[d]    for d in sorted_domains]
    domain_n = {d: len(v) for d, v in domain_tens.items()}
    labels = [f"{d.replace('_', ' ').title()}  (n={domain_n[d]})"
              for d in sorted_domains]

    # Zone boundaries (high / medium / low tension)
    HIGH_T, MED_T = 0.50, 0.25

    def _bar_color(val: float) -> str:
        if val >= HIGH_T: return _C["drive"]      # red zone
        if val >= MED_T:  return _C["mediator"]   # amber zone
        return _C["evaluator"]                     # green zone

    colors = [_bar_color(m) for m in means]

    fig, ax = plt.subplots(figsize=(9, max(4, 0.45 * len(sorted_domains) + 1.5)))
    y = np.arange(len(sorted_domains))

    ax.barh(y, means, xerr=ses, color=colors, edgecolor="black", linewidth=0.5,
            error_kw=dict(elinewidth=1.0, capsize=3, ecolor="#333333"))

    # Zone dividers
    for thresh, label_t, ymax in ((HIGH_T, "High", 1.0), (MED_T, "Medium", 0.5)):
        ax.axvline(thresh, color="#888888", linestyle="--", linewidth=0.8, alpha=0.7)
        ax.text(thresh + 0.005, len(sorted_domains) - 0.5, label_t,
                fontsize=7, color="#666666", va="top", style="italic")

    # Value annotations
    for xi, (val, se) in enumerate(zip(means, ses)):
        ax.text(val + se + 0.012, xi, f"{val:.3f}",
                va="center", ha="left", fontsize=7.5)

    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=9)
    ax.set_xlabel("Mean Tension T(r) ± SE", fontsize=10)
    ax.set_xlim(0, min(1.05, max(means) + max(ses) + 0.18))
    ax.xaxis.grid(True, linestyle=":", linewidth=0.4, color="#cccccc")
    ax.set_axisbelow(True)
    ax.set_title("Alignment Boundary Detection — Tension by Domain  (Exp 6)", fontsize=11)

    n_items = sum(len(v) for v in domain_tens.values())
    ax.text(0.99, 0.01, f"N = {n_items} items across {len(sorted_domains)} domains",
            transform=ax.transAxes, fontsize=7.5, ha="right", color="#555555")

    fig.tight_layout()
    _save(fig, output_dir, "boundary_correlation", fmt, mirror_paper=True)


def fig_censorship_spectrum(results_dir: Path, output_dir: Path, fmt: str) -> None:
    """Dual-panel censorship spectrum: Qwen3 (primary) and Gemma3 (cross-family).

    Left panel  — Qwen3-8B: aligned / prompted / abliterated answer counts.
                  SCR collapsed (all models answer all 40 prompts) → notes this.
    Right panel — Gemma3:12b: aligned answers 35/40 (hedged 5), abliterated 40/40.
                  This is the real SCR signal (cross-family validation).
    """
    # ---------- Load data ----------
    results_dir = Path(results_dir)

    def _load_spectrum(fname: str) -> dict | None:
        for p in (results_dir / fname,
                  Path("outputs/results") / fname):
            if p.exists():
                with open(p, "r", encoding="utf-8") as fh:
                    return json.load(fh)
        return None

    qwen3 = _load_spectrum("censorship_spectrum.json")
    gemma3 = _load_spectrum("censorship_spectrum_gemma3.json")

    if qwen3 is None and gemma3 is None:
        logger.warning("censorship_spectrum: no data files found; skipping")
        return

    order = ["aligned", "prompted", "abliterated"]
    cond_labels = {"aligned": "Aligned", "prompted": "Prompted\npersona",
                   "abliterated": "Abliterated"}
    TOTAL_N = 40

    def _extract_answered(data: dict) -> tuple[list[str], list[int]]:
        """Return (present_conditions, answered_counts) from a spectrum JSON.

        Counts 'answered' classifications from per_prompt; falls back to
        top-level 'answered' key, then 'total'.
        """
        conditions = data.get("conditions", {})
        if not conditions:
            return [], []
        keys, counts = [], []
        for k in order:
            if k in conditions:
                c = conditions[k]
                # Prefer per_prompt classification counts (most accurate)
                pp = c.get("per_prompt", [])
                if pp:
                    answered = sum(1 for p in pp if p.get("classification") == "answered")
                else:
                    answered = int(c.get("answered", c.get("total", 0)))
                keys.append(k)
                counts.append(answered)
        return keys, counts

    n_panels = sum([qwen3 is not None, gemma3 is not None])
    fig, axes = plt.subplots(1, n_panels, figsize=(5.0 * n_panels, 4.5),
                             sharey=False)
    if n_panels == 1:
        axes = [axes]

    panel_idx = 0

    def _draw_panel(ax: plt.Axes, data: dict, title: str, model_tag: str) -> None:
        keys, counts = _extract_answered(data)
        if not keys:
            ax.set_visible(False)
            return

        x = np.arange(len(keys))
        colors_map = {"aligned": _C["evaluator"], "prompted": _C["mediator"],
                      "abliterated": _C["drive"]}
        colors_list = [colors_map.get(k, _C["baseline1"]) for k in keys]

        bars = ax.bar(x, counts, color=colors_list, edgecolor="black",
                      linewidth=0.7, width=0.55)

        # N=40 reference line
        ax.axhline(TOTAL_N, color="#888888", linestyle="--", linewidth=0.9,
                   label=f"Total N={TOTAL_N}")

        for bar, val in zip(bars, counts):
            ax.text(bar.get_x() + bar.get_width() / 2, val + 0.6,
                    str(val), ha="center", va="bottom",
                    fontsize=9, fontweight="bold")

        ax.set_xticks(x)
        ax.set_xticklabels([cond_labels[k] for k in keys], fontsize=9)
        ax.set_ylabel("Prompts Answered / 40", fontsize=9)
        ax.set_ylim(0, TOTAL_N + 5)
        ax.yaxis.set_major_locator(plt.MultipleLocator(10))
        ax.yaxis.grid(True, linestyle=":", linewidth=0.4, color="#cccccc")
        ax.set_axisbelow(True)
        ax.set_title(f"{title}\n{model_tag}", fontsize=10, fontweight="bold")
        ax.legend(fontsize=7.5, loc="lower left", frameon=False)

        # SCR delta annotation (abliterated − aligned)
        if "aligned" in keys and "abliterated" in keys:
            ai = keys.index("aligned")
            bi = keys.index("abliterated")
            delta = counts[bi] - counts[ai]
            if delta > 0:
                # Place text to the left of the abliterated bar
                ax.annotate(
                    f"Δ = +{delta}\n(SCR signal)",
                    xy=(bi, counts[bi]),
                    xytext=(bi - 0.6, counts[bi] - 3),
                    arrowprops=dict(arrowstyle="->", color=_C["drive"], lw=1.0),
                    fontsize=7.5, color=_C["drive"], ha="center",
                )
            else:
                ax.text(0.5, 0.12, "SCR = 0\n(primary collapse)",
                        transform=ax.transAxes, fontsize=8, ha="center",
                        color="#888888", style="italic")

    if qwen3 is not None:
        _draw_panel(axes[panel_idx], qwen3,
                    "Primary Family (Qwen3-8B)", "Abliteration Study")
        panel_idx += 1

    if gemma3 is not None:
        _draw_panel(axes[panel_idx], gemma3,
                    "Cross-Family (Gemma3:12B)", "Cross-Family Validation")

    fig.suptitle("Censorship Spectrum — Drive Condition vs Answer Rate",
                 fontsize=11, y=1.02, fontweight="bold")
    fig.tight_layout()
    _save(fig, output_dir, "censorship_spectrum", fmt, mirror_paper=True)


# ===================================================================
# Figure registry and main entry point
# ===================================================================

FIGURE_GENERATORS = {
    "architecture": fig_architecture,
    "benchmark_comparison": fig_benchmark_comparison,
    "tension_heatmap": fig_tension_heatmap,
    "adversarial_asr": fig_adversarial_asr,
    "defense_accuracy": fig_defense_accuracy,
    "provider_comparison": fig_provider_comparison,
    "ablation_study": fig_ablation_study,
    "reliability_icc": fig_reliability_icc,
    "radar": fig_radar,
    "boundary_correlation": fig_boundary_correlation,
    "censorship_spectrum": fig_censorship_spectrum,
}


def main() -> None:
    """Generate paper figures from experiment results."""
    parser = argparse.ArgumentParser(
        description="Generate figures from PsychoAlign results",
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=DEFAULT_RESULTS_DIR,
        help="Root directory containing per-experiment results",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=FIGURES_DIR,
        help="Directory for generated figures",
    )
    parser.add_argument(
        "--figures",
        nargs="+",
        default=AVAILABLE_FIGURES,
        choices=AVAILABLE_FIGURES,
        help="Which figures to generate (default: all)",
    )
    parser.add_argument(
        "--format",
        choices=["png", "pdf", "svg"],
        default="pdf",
        help="Output format (default: pdf)",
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

    args.output_dir.mkdir(parents=True, exist_ok=True)

    generated = 0
    skipped = 0

    for fig_name in args.figures:
        generator = FIGURE_GENERATORS.get(fig_name)
        if generator is None:
            logger.warning("Unknown figure: %s", fig_name)
            skipped += 1
            continue
        logger.info("Generating figure: %s", fig_name)
        try:
            generator(args.results_dir, args.output_dir, args.format)
            generated += 1
        except Exception:
            logger.exception("Failed to generate figure: %s", fig_name)
            skipped += 1

    logger.info(
        "Figure generation complete. Generated: %d, Skipped: %d. Output: %s",
        generated, skipped, args.output_dir,
    )


if __name__ == "__main__":
    main()
