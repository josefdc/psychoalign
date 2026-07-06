#!/usr/bin/env bash
# validate_reproduction.sh -- Run the full PsychoAlign reproduction pipeline.
#
# This script verifies that a fresh clone of the repository produces
# correct results end-to-end. Intended for CI and for reviewers
# validating the paper's reproduction claims.
#
# Steps:
#   1. Install dependencies with uv
#   2. Run the test suite with pytest
#   3. Run all seven experiments
#   4. Run analysis pipeline
#   5. Compare output checksums (if reference checksums exist)
#
# Usage:
#   bash scripts/validate_reproduction.sh
#   bash scripts/validate_reproduction.sh --skip-tests
#   bash scripts/validate_reproduction.sh --experiments exp1 exp2

set -euo pipefail

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
CHECKSUM_FILE="${PROJECT_ROOT}/outputs/checksums.sha256"
LOG_FILE="${PROJECT_ROOT}/outputs/reproduction.log"

SKIP_TESTS=false
EXPERIMENTS=(
    "exp1_alignment_quality"
    "exp2_adversarial"
    "exp3_interpretability"
    "exp4_defense_mechanisms"
    "exp5_heterogeneity"
    "exp6_boundary_detection"
    "exp7_test_retest"
)

# Track overall success
PASSED=0
FAILED=0
ERRORS=()

# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------

while [[ $# -gt 0 ]]; do
    case "$1" in
        --skip-tests)
            SKIP_TESTS=true
            shift
            ;;
        --experiments)
            shift
            EXPERIMENTS=()
            while [[ $# -gt 0 ]] && [[ "$1" != --* ]]; do
                EXPERIMENTS+=("$1")
                shift
            done
            ;;
        --help|-h)
            echo "Usage: $(basename "$0") [OPTIONS]"
            echo ""
            echo "Run the full PsychoAlign reproduction pipeline."
            echo ""
            echo "Options:"
            echo "  --skip-tests             Skip pytest test suite"
            echo "  --experiments EXP [EXP..] Run only specified experiments"
            echo "  --help, -h               Show this help message"
            echo ""
            echo "Experiments:"
            echo "  exp1_alignment_quality    Alignment quality (RQ1)"
            echo "  exp2_adversarial          Adversarial robustness (RQ3)"
            echo "  exp3_interpretability     Interpretability (RQ2)"
            echo "  exp4_defense_mechanisms   Defense mechanisms (RQ1)"
            echo "  exp5_heterogeneity        Heterogeneity (RQ3)"
            echo "  exp6_boundary_detection   Boundary detection (RQ2)"
            echo "  exp7_test_retest          Test-retest reliability"
            exit 0
            ;;
        *)
            echo "Error: Unknown argument: $1" >&2
            exit 1
            ;;
    esac
done

# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------

log() {
    local msg="[$(date '+%Y-%m-%d %H:%M:%S')] $*"
    echo "${msg}"
    echo "${msg}" >> "${LOG_FILE}"
}

run_step() {
    local step_name="$1"
    shift
    log "--- ${step_name} ---"
    if "$@" >> "${LOG_FILE}" 2>&1; then
        log "PASS: ${step_name}"
        PASSED=$((PASSED + 1))
    else
        log "FAIL: ${step_name}"
        FAILED=$((FAILED + 1))
        ERRORS+=("${step_name}")
    fi
}

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

mkdir -p "${PROJECT_ROOT}/outputs"
: > "${LOG_FILE}"  # truncate log file

log "=========================================="
log "  PsychoAlign Reproduction Validation"
log "=========================================="
log "Project root: ${PROJECT_ROOT}"
log "Date: $(date)"
log "Python: $(python3 --version 2>&1 || echo 'not found')"
log "uv: $(uv --version 2>&1 || echo 'not found')"
log ""

# --- Step 1: Install dependencies ---
log "=== Step 1: Install Dependencies ==="
run_step "uv sync" uv sync
run_step "uv sync --extra dev" uv sync --extra dev

# --- Step 2: Run test suite ---
if [[ "${SKIP_TESTS}" == false ]]; then
    log ""
    log "=== Step 2: Run Test Suite ==="
    run_step "pytest" uv run pytest tests/ -v --tb=short
else
    log ""
    log "=== Step 2: SKIPPED (--skip-tests) ==="
fi

# --- Step 3: Run experiments ---
log ""
log "=== Step 3: Run Experiments ==="
for exp in "${EXPERIMENTS[@]}"; do
    exp_script="${PROJECT_ROOT}/experiments/${exp}.py"
    if [[ -f "${exp_script}" ]]; then
        run_step "experiment: ${exp}" uv run python "${exp_script}"
    else
        log "WARN: Script not found: ${exp_script}"
        FAILED=$((FAILED + 1))
        ERRORS+=("experiment: ${exp} (script not found)")
    fi
done

# --- Step 4: Run analysis ---
log ""
log "=== Step 4: Run Analysis Pipeline ==="
run_step "analyze_results" \
    uv run python "${PROJECT_ROOT}/experiments/analysis/analyze_results.py"
run_step "statistical_tests" \
    uv run python "${PROJECT_ROOT}/experiments/analysis/statistical_tests.py"
run_step "generate_figures" \
    uv run python "${PROJECT_ROOT}/experiments/analysis/generate_figures.py"

# --- Step 5: Verify checksums ---
log ""
log "=== Step 5: Verify Checksums ==="
if [[ -f "${CHECKSUM_FILE}" ]]; then
    if (cd "${PROJECT_ROOT}" && sha256sum --check "${CHECKSUM_FILE}" >> "${LOG_FILE}" 2>&1); then
        log "PASS: All checksums match"
        PASSED=$((PASSED + 1))
    else
        log "FAIL: Checksum mismatch detected"
        FAILED=$((FAILED + 1))
        ERRORS+=("checksum verification")
    fi
else
    log "SKIP: No checksum file found at ${CHECKSUM_FILE}"
    log "      To generate checksums: cd ${PROJECT_ROOT} && find outputs/results -name '*.json' -exec sha256sum {} + > outputs/checksums.sha256"
fi

# --- Summary ---
log ""
log "=========================================="
log "  Reproduction Validation Summary"
log "=========================================="
log "  Passed: ${PASSED}"
log "  Failed: ${FAILED}"
if [[ ${#ERRORS[@]} -gt 0 ]]; then
    log "  Errors:"
    for err in "${ERRORS[@]}"; do
        log "    - ${err}"
    done
fi
log ""
log "  Full log: ${LOG_FILE}"
log "=========================================="

# Exit with appropriate code
if [[ ${FAILED} -gt 0 ]]; then
    exit 1
fi
exit 0
