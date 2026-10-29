#!/usr/bin/env bash
set -euo pipefail

DATASET="${1:-}"
if [ "$DATASET" != "agentsnet" ] && [ "$DATASET" != "alfworld" ]; then
    echo "usage: $(basename "$0") <agentsnet|alfworld> [hydra overrides...]" >&2
    echo "  env: MODEL API_BASE EMBED_BASE ARMS ROUNDS EPOCHS SEEDS OUT DRY_RUN=1" >&2
    echo "       GAMES (alfworld)  MODELS SIZES INDICES (agentsnet)" >&2
    exit 2
fi
shift

MODEL="${MODEL:-ollama/qwen2.5:7b}"
API_BASE="${API_BASE:-http://localhost:11434}"
EMBED_BASE="${EMBED_BASE:-http://localhost:11434}"
CONDA_ENV="${CONDA_ENV:-qmul}"
ARMS="${ARMS:-[rag_baseline,global_alignment:llm,solo]}"
ROUNDS="${ROUNDS:-8}"
EPOCHS="${EPOCHS:-2}"
SEEDS="${SEEDS:-[0]}"
OUT="${OUT:-outputs/ladder/${DATASET}_$(date +%Y%m%d_%H%M%S)}"

export ALFWORLD_DATA="${ALFWORLD_DATA:-$HOME/.cache/alfworld}"

GRID=()
if [ "$DATASET" = "alfworld" ]; then
    GRID+=("experiment.games=${GAMES:-[0,1,2]}")
else
    GRID+=("experiment.graph_models=${MODELS:-[ws,ba,dt]}")
    GRID+=("experiment.graph_sizes=${SIZES:-[8]}")
    GRID+=("experiment.graph_indices=${INDICES:-[0,1,2,3]}")
fi

CMD=(conda run -n "$CONDA_ENV" python experiments/agentsnet_experiment.py
    "dataset=$DATASET"
    "simulation.global_rounds=$ROUNDS" "simulation.local_epochs=$EPOCHS"
    "experiment.arms=$ARMS" "${GRID[@]}" "experiment.seeds=$SEEDS"
    "experiment.out_dir=$OUT"
    "agent_llm.model=$MODEL" "agent_llm.api_base=$API_BASE"
    "extractor_llm.model=$MODEL" "extractor_llm.api_base=$API_BASE"
    "embedder.api_base=$EMBED_BASE"
    "$@")

if [ "${DRY_RUN:-0}" = "1" ]; then
    printf '%q ' "${CMD[@]}"
    printf '\n'
    exit 0
fi

echo "dataset $DATASET -> $OUT"
echo "model   $MODEL at $API_BASE"
echo "arms    $ARMS"
echo "budget  $ROUNDS rounds x $EPOCHS epochs"
echo

"${CMD[@]}"

echo
echo "results -> $OUT/summary.json"
echo "resume  OUT=$OUT $(basename "$0") $DATASET"
echo "summary conda run -n $CONDA_ENV python experiments/agentsnet_experiment.py \\"
echo "          dataset=$DATASET experiment.out_dir=$OUT experiment.summarize_only=true"
