#!/usr/bin/env bash
set -Eeuo pipefail

echo "============================================================"
echo "          MUSE INFERENCE SERVER STARTUP"
echo "============================================================"

if command -v nvidia-smi >/dev/null 2>&1; then
    nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
fi

PULL_MODEL=""
PULL_VARIANT=""
HAS_LOCAL_MODEL=false
SERVE_ARGS=()

# Parse custom --pull-model / --variant flags; pass everything else to `muse-inference serve`
while [[ $# -gt 0 ]]; do
    case "$1" in
        --pull-model)
            PULL_MODEL="$2"
            shift 2
            ;;
        --pull-model=*)
            PULL_MODEL="${1#*=}"
            shift
            ;;
        --variant)
            PULL_VARIANT="$2"
            shift 2
            ;;
        --variant=*)
            PULL_VARIANT="${1#*=}"
            shift
            ;;
        --model|--model=*)
            HAS_LOCAL_MODEL=true
            SERVE_ARGS+=("$1")
            if [[ "$1" == "--model" && $# -gt 1 ]]; then
                SERVE_ARGS+=("$2")
                shift
            fi
            shift
            ;;
        *)
            SERVE_ARGS+=("$1")
            shift
            ;;
    esac
done

# Pull model if --pull-model was passed (and no local --model path was given)
if [[ "$HAS_LOCAL_MODEL" == "false" && -n "$PULL_MODEL" ]]; then
    if [[ -n "$PULL_VARIANT" ]]; then
        echo "[INFO] Pulling: ${PULL_MODEL} (variant: ${PULL_VARIANT})"
        muse-inference pull "${PULL_MODEL}" --variant "${PULL_VARIANT}"
    else
        echo "[INFO] Pulling: ${PULL_MODEL} (default variant)"
        muse-inference pull "${PULL_MODEL}"
    fi
fi

# Launch muse-inference serve with all remaining flags
echo "[INFO] Executing: muse-inference serve ${SERVE_ARGS[*]}"
exec muse-inference serve "${SERVE_ARGS[@]}"