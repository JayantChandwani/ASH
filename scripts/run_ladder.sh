#!/usr/bin/env bash
set -euo pipefail

DATASET="${1:-}"
case "$DATASET" in
    agentsnet|alfworld|webshop) ;;
    *)
        echo "usage: $(basename "$0") <agentsnet|alfworld|webshop> [hydra overrides...]" >&2
        echo "  e.g. $(basename "$0") agentsnet experiment.arms=[none,global_alignment:llm]" >&2
        echo "  env: PYTHON CONDA_ENV ALFWORLD_DATA DRY_RUN=1" >&2
        exit 2
        ;;
esac
shift

source "$(dirname "${BASH_SOURCE[0]}")/python_env.sh"
export ALFWORLD_DATA="${ALFWORLD_DATA:-$HOME/.cache/alfworld}"

CMD=("${PY[@]}" "${REPO}/experiments/agentsnet_experiment.py" "datasets=$DATASET" "$@")

if [ "${DRY_RUN:-0}" = "1" ]; then
    echo "python from: ${PY_FROM}"
    printf '%q ' "${CMD[@]}"
    printf '\n'
    exit 0
fi

echo "python from: ${PY_FROM}"
cd "${REPO}"
"${CMD[@]}"
