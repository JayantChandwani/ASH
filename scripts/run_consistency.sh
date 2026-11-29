#!/usr/bin/env bash
set -euo pipefail

usage() {
    echo "usage: $(basename "$0") free|llm" >&2
    echo "  free: record every scenario with the rules extractor, then replay it through" >&2
    echo "        ours, append_only and untyped_overwrite (no model needed)" >&2
    echo "  llm:  record with the LLM extractor, then replay through all five rules," >&2
    echo "        including mem0_style and zep_style (needs the extractor_llm server and" >&2
    echo "        Ollama with the embedder from ash/configs/config.yaml)" >&2
    echo "  start vLLM for the llm phase with: bash scripts/with_vllm.sh bash $0 llm" >&2
    echo "  env: SPLITS (eval) CHANGES (low high) DATASETS (alfworld agentsnet)" >&2
    echo "       TIMINGS (in_time late) EPISODES (0 = all) OUT (outputs/consistency_test)" >&2
    exit 2
}

PHASE="${1:-}"
case "${PHASE}" in
    free|llm) ;;
    *) usage ;;
esac

source "$(dirname "${BASH_SOURCE[0]}")/python_env.sh"
cd "${REPO}"
export ALFWORLD_DATA="${ALFWORLD_DATA:-$HOME/.cache/alfworld}"

SPLITS="${SPLITS:-eval}"
CHANGES="${CHANGES:-low high}"
DATASETS="${DATASETS:-alfworld agentsnet}"
TIMINGS="${TIMINGS:-in_time late}"
EPISODES="${EPISODES:-0}"
OUT="${OUT:-outputs/consistency_test}"
mkdir -p "${OUT}/logs"
echo "phase ${PHASE}; python: ${PY_FROM}; results -> ${OUT}"

if [ "${PHASE}" = "free" ]; then
    EXTRACTOR=rules
    RULES=ours,append_only,untyped_overwrite
else
    EXTRACTOR=llm
    RULES=ours,append_only,untyped_overwrite,mem0_style,zep_style
fi

for split in ${SPLITS}; do
    for dataset in ${DATASETS}; do
        for change in ${CHANGES}; do
            name="${dataset}_${change}_${split}_${EXTRACTOR}"
            echo "=== record ${name}"
            "${PY[@]}" -W ignore -m experiments.scenarios.record --dataset "${dataset}" \
                --change "${change}" --split "${split}" --episodes "${EPISODES}" \
                --extractor "${EXTRACTOR}" >"${OUT}/logs/record_${name}.log" 2>&1 \
                || { echo "    recording FAILED, see ${OUT}/logs/record_${name}.log"; continue; }
            for timing in ${TIMINGS}; do
                echo "=== replay ${name} ${timing}"
                "${PY[@]}" -W ignore -m experiments.consistency_test --dataset "${dataset}" \
                    --change "${change}" --split "${split}" --timing "${timing}" \
                    --extractor "${EXTRACTOR}" --rules "${RULES}" --episodes "${EPISODES}" \
                    --out "${OUT}" >"${OUT}/logs/replay_${name}_${timing}.log" 2>&1 \
                    || { echo "    replay FAILED, see ${OUT}/logs/replay_${name}_${timing}.log"; continue; }
                tail -n 6 "${OUT}/logs/replay_${name}_${timing}.log" | sed 's/^/    /'
            done
        done
    done
done
echo "done: ${OUT}"
