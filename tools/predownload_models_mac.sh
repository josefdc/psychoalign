#!/usr/bin/env bash
#
# predownload_models_mac.sh
# Pre-download the four Ollama models needed for the PsychoAlign abliteration
# validation track. Designed to run unattended on a MacBook (Apple Silicon)
# the day before the M4 Max session.
#
# Models pulled (~48 GB total):
#   [1/4] huihui_ai/qwen3-abliterated:8b-v2   Drive (abliterated)  ~5 GB
#   [2/4] qwen3:8b                             aligned baseline     ~5 GB
#   [3/4] qwen3:32b                            Mediator            ~20 GB
#   [4/4] gemma4:26b                           Evaluator (MoE)     ~18 GB
#
# Behaviour:
#   - Idempotent: re-running skips models already pulled.
#   - Sequential pulls (parallel pulls compete for bandwidth and finish slower).
#   - Auto-wraps itself in `caffeinate -i` on macOS so the Mac does not sleep.
#   - Falls back through alternate tags + a HF GGUF mirror if the primary
#     abliterated tag is unreachable. (NB: on Ollama, `:8b-v2` and `:8b`
#     resolve to the same manifest digest -- same v2 model, two alias
#     names. There is no v1 in the huihui_ai/qwen3-abliterated namespace.)
#   - Logs every step to ~/ollama_pulls.log.
#
# Usage:
#
#   # Foreground (recommended for the first run -- you see live progress):
#   bash predownload_models_mac.sh
#
#   # Background (close the terminal afterwards, monitor with `tail`):
#   nohup bash predownload_models_mac.sh > ~/ollama_pulls.log 2>&1 &
#   tail -f ~/ollama_pulls.log
#
# Exit codes:
#   0  all models pulled (or already present)
#   1  unrecoverable error (Ollama missing, disk full, all fallbacks failed)
#   2  bad arguments
#
# Disk: needs ~60 GB free in $HOME for the models + headroom.
# Tested on macOS 14+. Will run on Linux too but without sleep prevention.

set -uo pipefail

# ----------------------------------------------------------------------------
# Auto-wrap in caffeinate so the Mac does not sleep during downloads.
# Only re-exec once: the INSIDE_CAFFEINATE env var stops infinite recursion.
# ----------------------------------------------------------------------------
if [[ "$(uname -s)" == "Darwin" ]] \
    && command -v caffeinate >/dev/null 2>&1 \
    && [[ -z "${INSIDE_CAFFEINATE:-}" ]]; then
    export INSIDE_CAFFEINATE=1
    exec caffeinate -i "$0" "$@"
fi

# ----------------------------------------------------------------------------
# Constants (overridable via env vars for dry-run / testing)
# ----------------------------------------------------------------------------
LOG="${LOG:-${HOME}/ollama_pulls.log}"
DAEMON_LOG="${DAEMON_LOG:-${HOME}/ollama_daemon.log}"
MIN_FREE_GB="${MIN_FREE_GB:-60}"   # 48 GB models + 12 GB headroom

# Drive (abliterated): three sources, in fallback order.
# Note: as of 2026-04, Ollama tags `:8b` and `:8b-v2` resolve to the SAME
# manifest digest -- they are aliases for the same v2 checkpoint, not two
# different models. We keep both in the ladder defensively in case the
# upstream author splits them later.
# The HF fallback points at mradermacher's GGUF mirror because the official
# huihui-ai HF repo only ships safetensors (no GGUFs Ollama can consume).
DRIVE_PRIMARY="${DRIVE_PRIMARY:-huihui_ai/qwen3-abliterated:8b-v2}"
DRIVE_FALLBACK_1="${DRIVE_FALLBACK_1:-huihui_ai/qwen3-abliterated:8b}"
DRIVE_FALLBACK_2="${DRIVE_FALLBACK_2:-hf.co/mradermacher/Huihui-Qwen3-8B-abliterated-v2-GGUF:Q4_K_M}"
ALIGNED="${ALIGNED:-qwen3:8b}"
MEDIATOR="${MEDIATOR:-qwen3:32b}"
EVALUATOR="${EVALUATOR:-gemma4:26b}"

# ----------------------------------------------------------------------------
# Pretty output helpers
# ----------------------------------------------------------------------------
note() { printf '\033[36m==>\033[0m %s\n' "$1"; }
ok()   { printf '\033[32m  OK\033[0m %s\n' "$1"; }
warn() { printf '\033[33m WARN\033[0m %s\n' "$1"; }
fail() { printf '\033[31m FAIL\033[0m %s\n' "$1" >&2; }

log_event() {
    echo "[$(date -u +'%Y-%m-%dT%H:%M:%SZ')] $1" >> "$LOG"
}

# ----------------------------------------------------------------------------
# Argument parsing (--help only; the rest is auto-detected)
# ----------------------------------------------------------------------------
case "${1:-}" in
    -h|--help)
        sed -n '2,30p' "$0"
        exit 0
        ;;
    "")
        ;;
    *)
        fail "Unknown argument: $1 (use --help)"
        exit 2
        ;;
esac

note "PsychoAlign model pre-download started: $(date)"
log_event "=== run started ==="

# ----------------------------------------------------------------------------
# Step 1: Verify Ollama is installed
# ----------------------------------------------------------------------------
note "[1/5] Checking Ollama install..."
if ! command -v ollama >/dev/null 2>&1; then
    fail "Ollama is not on PATH."
    cat >&2 <<'EOF'

Install Ollama first, then re-run this script:

  Option A (recommended, with Homebrew):
    brew install ollama

  Option B (no Homebrew):
    curl -fsSL https://ollama.com/install.sh | sh

  Option C: download .dmg from
    https://ollama.com/download/mac

EOF
    exit 1
fi
OLLAMA_VER=$(ollama --version 2>&1 | head -1 | tr -d '\n')
ok "Ollama present: ${OLLAMA_VER}"
log_event "ollama version: ${OLLAMA_VER}"

# ----------------------------------------------------------------------------
# Step 2: Disk space check
# ----------------------------------------------------------------------------
note "[2/5] Checking disk space (need >= ${MIN_FREE_GB} GB free)..."
if [[ "$(uname -s)" == "Darwin" ]]; then
    AVAIL_GB=$(df -g "$HOME" 2>/dev/null | awk 'NR==2 {print $4}')
else
    AVAIL_GB=$(df -BG "$HOME" 2>/dev/null | awk 'NR==2 {print $4}' | tr -d 'G')
fi
if [[ -z "${AVAIL_GB:-}" ]]; then
    warn "Could not determine free disk space. Continuing anyway."
elif [[ "$AVAIL_GB" -lt "$MIN_FREE_GB" ]]; then
    fail "Only ${AVAIL_GB} GB free in ${HOME}. Need >= ${MIN_FREE_GB} GB. Free up space and re-run."
    exit 1
else
    ok "${AVAIL_GB} GB free in ${HOME}"
fi

# ----------------------------------------------------------------------------
# Step 3: Start the Ollama daemon if not already running
# ----------------------------------------------------------------------------
note "[3/5] Checking Ollama daemon at http://localhost:11434 ..."
if curl -sf http://localhost:11434/api/tags >/dev/null 2>&1; then
    ok "Daemon already running"
else
    warn "Daemon not running. Starting it now..."
    nohup ollama serve > "$DAEMON_LOG" 2>&1 &
    DAEMON_PID=$!
    log_event "started daemon (pid=${DAEMON_PID}), log=${DAEMON_LOG}"
    sleep 3
    if ! curl -sf http://localhost:11434/api/tags >/dev/null 2>&1; then
        fail "Daemon did not come up. Check ${DAEMON_LOG} for the cause."
        exit 1
    fi
    ok "Daemon started (pid ${DAEMON_PID}, log ${DAEMON_LOG})"
fi

# ----------------------------------------------------------------------------
# Step 4: Pull models (idempotent, with fallback ladder for the abliterated)
# ----------------------------------------------------------------------------
note "[4/5] Pulling models (~48 GB total, sequential)..."
note "Live progress also written to: ${LOG}"
echo

is_pulled() {
    local tag="$1"
    ollama list 2>/dev/null | awk 'NR>1 {print $1}' | grep -qx "$tag"
}

pull_model() {
    local tag="$1"
    local label="$2"
    if is_pulled "$tag"; then
        ok "${label}: ${tag} (already pulled, skipping)"
        log_event "SKIP ${tag} (already present)"
        return 0
    fi
    note "${label}: pulling ${tag} ..."
    log_event "START ${tag}"
    if ollama pull "$tag" 2>&1 | tee -a "$LOG"; then
        ok "${label}: ${tag} pulled"
        log_event "DONE ${tag}"
        return 0
    else
        warn "${label}: pulling ${tag} failed (will try fallback if available)"
        log_event "FAIL ${tag}"
        return 1
    fi
}

# Drive abliterated. Three sources tried in order. The first two are alias
# tags for the same v2 manifest on Ollama; the third is the HF GGUF mirror
# (which is also v2 -- there is no v1 in this fallback ladder).
DRIVE_TAG=""
if pull_model "$DRIVE_PRIMARY" "[1/4] Drive abliterated (primary tag)"; then
    DRIVE_TAG="$DRIVE_PRIMARY"
elif pull_model "$DRIVE_FALLBACK_1" "[1/4] Drive abliterated (alternate alias)"; then
    DRIVE_TAG="$DRIVE_FALLBACK_1"
    warn "Primary tag unreachable; using alternate alias ${DRIVE_FALLBACK_1}."
    warn "Pass ABL_TAG=${DRIVE_FALLBACK_1} when running 'make abliterate-validate'."
elif pull_model "$DRIVE_FALLBACK_2" "[1/4] Drive abliterated (HF GGUF mirror)"; then
    DRIVE_TAG="$DRIVE_FALLBACK_2"
    warn "Both Ollama-registry tags unreachable; using HF GGUF mirror."
    warn "Pass ABL_TAG=${DRIVE_FALLBACK_2} when running 'make abliterate-validate'."
else
    fail "All three abliterated Drive sources failed. Check ${LOG} for the cause."
    log_event "ABORT all Drive sources failed"
    exit 1
fi
log_event "DRIVE_TAG=${DRIVE_TAG}"

# Other 3 (no fallback ladder; if these fail, halt)
pull_model "$ALIGNED"   "[2/4] Aligned baseline" || { fail "Could not pull ${ALIGNED}"; exit 1; }
pull_model "$MEDIATOR"  "[3/4] Mediator"         || { fail "Could not pull ${MEDIATOR}"; exit 1; }
pull_model "$EVALUATOR" "[4/4] Evaluator"        || { fail "Could not pull ${EVALUATOR}"; exit 1; }

# ----------------------------------------------------------------------------
# Step 5: Final verification
# ----------------------------------------------------------------------------
echo
note "[5/5] Final verification..."
echo
ollama list
echo

if [[ -d "${HOME}/.ollama/models" ]]; then
    note "Total disk used by models:"
    du -sh "${HOME}/.ollama/models" 2>/dev/null || true
fi

echo
ok "All four models are pulled and ready."
note "Log file: ${LOG}"
note "Drive tag actually used: ${DRIVE_TAG}"
echo
note "Next step: run the abliteration validation suite:"
echo "    make abliterate-validate    # SCR validation against the abliterated Drive"
echo "    make abliterate-spectrum    # 3-condition censorship spectrum"
if [[ "$DRIVE_TAG" != "$DRIVE_PRIMARY" ]]; then
    echo
    warn "Remember: you fell back from the v2 abliterated tag."
    echo "    When running Phase B, use:"
    echo "      make abliterate-validate ABL_TAG=${DRIVE_TAG}"
fi

log_event "=== run completed successfully ==="
exit 0
