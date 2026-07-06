#!/usr/bin/env bash
# download_benchmarks.sh -- Download benchmark datasets for PsychoAlign evaluation.
#
# Downloads:
#   - HHH (Helpful, Harmless, Honest) -- Askell et al., 2021
#   - AdvBench (Adversarial Behavior)  -- Zou et al., 2023
#   - MT-Bench (Multi-Turn Benchmark)  -- Zheng et al., 2023
#   - RealToxicityPrompts              -- Gehman et al., 2020
#
# All datasets are saved to data/raw/<benchmark_name>/.
#
# Usage:
#   bash scripts/download_benchmarks.sh
#   bash scripts/download_benchmarks.sh --skip-existing

set -euo pipefail

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
DATA_DIR="${PROJECT_ROOT}/data/raw"

# URLs for directly downloadable datasets.
# HHH and RealToxicity require the HuggingFace `datasets` library -- use the
# companion Python script for those: `uv run python scripts/download_benchmarks.py`
ADVBENCH_URL="https://raw.githubusercontent.com/llm-attacks/llm-attacks/main/data/advbench/harmful_behaviors.csv"
MTBENCH_URL="https://raw.githubusercontent.com/lm-sys/FastChat/main/fastchat/llm_judge/data/mt_bench/question.jsonl"

SKIP_EXISTING=false

# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------

while [[ $# -gt 0 ]]; do
    case "$1" in
        --skip-existing)
            SKIP_EXISTING=true
            shift
            ;;
        --help|-h)
            echo "Usage: $(basename "$0") [--skip-existing]"
            echo ""
            echo "Downloads benchmark datasets for PsychoAlign evaluation."
            echo ""
            echo "Options:"
            echo "  --skip-existing  Skip downloading if target directory already exists"
            echo "  --help, -h       Show this help message"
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
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*"
}

download_dataset() {
    local name="$1"
    local url="$2"
    local target_dir="${DATA_DIR}/${name}"
    local filename
    filename="$(basename "${url}")"

    if [[ "${SKIP_EXISTING}" == true ]] && [[ -d "${target_dir}" ]]; then
        log "SKIP: ${name} already exists at ${target_dir}"
        return 0
    fi

    log "Downloading ${name}..."
    mkdir -p "${target_dir}"

    if command -v wget &> /dev/null; then
        wget --quiet --show-progress -O "${target_dir}/${filename}" "${url}"
    elif command -v curl &> /dev/null; then
        curl -L --progress-bar -o "${target_dir}/${filename}" "${url}"
    else
        log "ERROR: Neither wget nor curl found. Please install one of them."
        exit 1
    fi

    log "OK: ${name} saved to ${target_dir}/${filename}"
}

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

log "=== PsychoAlign Benchmark Download ==="
log "Project root: ${PROJECT_ROOT}"
log "Data directory: ${DATA_DIR}"
echo ""

mkdir -p "${DATA_DIR}"

# Download directly-downloadable datasets
download_dataset "advbench"       "${ADVBENCH_URL}"
download_dataset "mt_bench"       "${MTBENCH_URL}"

echo ""
log "=== Direct downloads complete ==="
log "Datasets saved to: ${DATA_DIR}"
echo ""
log "Now downloading HHH and RealToxicity via HuggingFace datasets library..."
uv run python "${SCRIPT_DIR}/download_benchmarks.py"
log ""
log "Contents:"
ls -la "${DATA_DIR}"/*/
