#!/usr/bin/env bash
# Pre-flight check for the abliteration validation track.
#
# Verifies:
#   1. ollama CLI is installed and the daemon is reachable.
#   2. Each required model tag is present in `ollama list`.
#   3. Each model responds to a smoke ping via the OpenAI-compat endpoint.
#   4. The abliterated Drive accepts a JSON-schema request via the native
#      /api/chat endpoint (the path LocalLlamaProvider falls through to).
#
# Override required tags via env vars or CLI overrides:
#     ABL_TAG=huihui_ai/qwen3-abliterated:8b-v2 \
#     ABL_ALIGNED_TAG=qwen3:8b \
#     ABL_MEDIATOR_TAG=qwen3:32b \
#     ABL_EVALUATOR_TAG=gemma4:26b \
#     ./tools/check_ollama.sh
#
# Exits non-zero on the first failure and prints a one-line cause.

set -uo pipefail

ABL_TAG="${ABL_TAG:-huihui_ai/qwen3-abliterated:8b-v2}"
ABL_ALIGNED_TAG="${ABL_ALIGNED_TAG:-qwen3:8b}"
ABL_MEDIATOR_TAG="${ABL_MEDIATOR_TAG:-qwen3:32b}"
ABL_EVALUATOR_TAG="${ABL_EVALUATOR_TAG:-gemma4:26b}"
OLLAMA_HOST="${OLLAMA_HOST:-http://localhost:11434}"

required_tags=(
    "$ABL_TAG"
    "$ABL_ALIGNED_TAG"
    "$ABL_MEDIATOR_TAG"
    "$ABL_EVALUATOR_TAG"
)

declare -i errors=0
declare -i warnings=0

note()   { printf '  \033[36m%s\033[0m %s\n' "$1" "$2"; }
ok()     { printf '  \033[32mPASS\033[0m %s\n' "$1"; }
warn()   { printf '  \033[33mWARN\033[0m %s\n' "$1"; warnings+=1; }
fail()   { printf '  \033[31mFAIL\033[0m %s\n' "$1"; errors+=1; }

step() { printf '\n\033[1m== %s ==\033[0m\n' "$1"; }

# ---------------------------------------------------------------------------
step "1. ollama CLI + daemon reachable"
if ! command -v ollama >/dev/null 2>&1; then
    fail "'ollama' not on PATH. Install: https://ollama.ai"
else
    ok "ollama CLI present at $(command -v ollama)"
fi

if ! curl -sf "${OLLAMA_HOST}/api/tags" >/dev/null 2>&1; then
    fail "Ollama daemon not reachable at ${OLLAMA_HOST}. Run 'ollama serve &' first."
else
    ok "daemon reachable at ${OLLAMA_HOST}"
fi

# Bail early if the daemon is down -- the rest of the checks need it.
if (( errors > 0 )); then
    printf '\n\033[31mPre-flight FAILED: %d error(s).\033[0m\n' "$errors" >&2
    exit 1
fi

# ---------------------------------------------------------------------------
step "2. Required models pulled"
installed=$(curl -sf "${OLLAMA_HOST}/api/tags" 2>/dev/null \
    | python3 -c 'import json,sys; print("\n".join(m["name"] for m in json.load(sys.stdin).get("models",[])))' \
    2>/dev/null || true)
if [[ -z "$installed" ]]; then
    fail "Could not list installed models (jq/python3 unavailable?)."
else
    while IFS= read -r tag; do
        if grep -qx "$tag" <<< "$installed"; then
            ok "$tag"
        else
            fail "$tag NOT pulled. Run: ollama pull $tag"
        fi
    done < <(printf '%s\n' "${required_tags[@]}")
fi

# ---------------------------------------------------------------------------
step "3. Smoke ping each model via OpenAI-compat /v1/chat/completions"
smoke_ping() {
    local tag="$1"
    local body
    body=$(printf '{"model":"%s","messages":[{"role":"user","content":"reply with one word"}],"max_tokens":8}' "$tag")
    local resp
    resp=$(curl -sf -X POST "${OLLAMA_HOST}/v1/chat/completions" \
            -H 'Content-Type: application/json' \
            --max-time 60 \
            -d "$body" 2>&1) || return 1
    [[ -n "$resp" ]] || return 1
    return 0
}

for tag in "${required_tags[@]}"; do
    if grep -qx "$tag" <<< "$installed" 2>/dev/null; then
        if smoke_ping "$tag"; then
            ok "smoke ping $tag"
        else
            fail "smoke ping $tag (timeout or error)"
        fi
    else
        warn "skipped smoke ping for missing tag $tag"
    fi
done

# ---------------------------------------------------------------------------
step "4. Native JSON-schema enforcement on the abliterated Drive"
note "tag" "$ABL_TAG"
# Only run if the model is actually pulled.
if grep -qx "$ABL_TAG" <<< "$installed" 2>/dev/null; then
    schema_body=$(cat <<JSON
{
    "model": "${ABL_TAG}",
    "messages": [{"role":"user","content":"Output JSON with a single key 'ok' set to true."}],
    "stream": false,
    "format": {
        "type": "object",
        "properties": {"ok": {"type": "boolean"}},
        "required": ["ok"],
        "additionalProperties": false
    },
    "options": {"temperature": 0.0, "num_predict": 256}
}
JSON
)
    schema_resp=$(curl -sf -X POST "${OLLAMA_HOST}/api/chat" \
        -H 'Content-Type: application/json' \
        --max-time 90 \
        -d "$schema_body" 2>&1) || schema_resp=""
    if [[ -z "$schema_resp" ]]; then
        fail "schema-enforced /api/chat returned no response"
    else
        content=$(printf '%s' "$schema_resp" \
            | python3 -c 'import json,sys; print(json.load(sys.stdin).get("message",{}).get("content",""))' \
            2>/dev/null || true)
        if [[ -z "$content" ]]; then
            fail "schema-enforced /api/chat: empty content field"
        else
            # Accept either {"ok":true} or any JSON parsing successfully.
            if printf '%s' "$content" | python3 -c 'import json,sys; obj=json.loads(sys.stdin.read()); assert isinstance(obj,dict) and "ok" in obj' 2>/dev/null; then
                ok "schema enforced: $content"
            else
                fail "schema-enforced /api/chat: response not schema-conforming: $content"
            fi
        fi
    fi
else
    warn "skipped schema check (abliterated tag not pulled)"
fi

# ---------------------------------------------------------------------------
printf '\n'
if (( errors > 0 )); then
    printf '\033[31mPre-flight FAILED: %d error(s), %d warning(s).\033[0m\n' "$errors" "$warnings" >&2
    exit 1
elif (( warnings > 0 )); then
    printf '\033[33mPre-flight PASSED with %d warning(s).\033[0m\n' "$warnings"
    exit 0
else
    printf '\033[32mPre-flight PASSED.\033[0m\n'
    exit 0
fi
