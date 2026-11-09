#!/usr/bin/env bash
set -euo pipefail

DATASET="${1:-}"
if [ "$DATASET" != "agentsnet" ] && [ "$DATASET" != "alfworld" ]; then
    echo "usage: $(basename "$0") <agentsnet|alfworld> [hydra overrides...]" >&2
    echo "  e.g. $(basename "$0") agentsnet experiment.arms=[rag_baseline,global_alignment:llm]" >&2
    echo "  env: CONDA_ENV ALFWORLD_DATA DRY_RUN=1" >&2
    exit 2
fi
shift

CONDA_ENV="${CONDA_ENV:-qmul}"
export ALFWORLD_DATA="${ALFWORLD_DATA:-$HOME/.cache/alfworld}"

CMD=(conda run -n "$CONDA_ENV" python experiments/agentsnet_experiment.py "datasets=$DATASET" "$@")

if [ "${DRY_RUN:-0}" = "1" ]; then
    printf '%q ' "${CMD[@]}"
    printf '\n'
    exit 0
fi

"${CMD[@]}"
