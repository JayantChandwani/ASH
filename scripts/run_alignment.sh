#!/usr/bin/env bash
set -euo pipefail

if [ "${1:-}" = "-h" ] || [ "${1:-}" = "--help" ]; then
    echo "usage: $(basename "$0")" >&2
    echo "  the alignment test for every dataset, noise level and embedding model" >&2
    echo "  needs Ollama with both embedding models; no agent model" >&2
    echo "  env: MODELS (nomic-embed-text mxbai-embed-large) DATASETS (alfworld matching" >&2
    echo "       vertex_cover webshop) OUT (outputs/alignment_test) OLLAMA_API_BASE" >&2
    exit 2
fi

source "$(dirname "${BASH_SOURCE[0]}")/python_env.sh"
cd "${REPO}"

MODELS="${MODELS:-nomic-embed-text mxbai-embed-large}"
DATASETS="${DATASETS:-alfworld matching vertex_cover webshop}"
OUT="${OUT:-outputs/alignment_test}"
mkdir -p "${OUT}/logs"
echo "python: ${PY_FROM}; results -> ${OUT}"

run() {
    local dataset="$1" model="$2" label="$3"
    shift 3
    local log="${OUT}/logs/${dataset}_${label}_${model}.log"
    echo "=== ${dataset} ${label} ${model}"
    "${PY[@]}" -W ignore experiments/alignment_test.py --dataset "${dataset}" \
        --model "ollama/${model}" --sweep --out "${OUT}" "$@" >"${log}" 2>&1 \
        || { echo "    FAILED, see ${log}"; return 0; }
    grep -E "^(exact|normaliser|fuzzy|embedding|ladder) " "${log}" | sed 's/^/    /'
}

for model in ${MODELS}; do
    for dataset in ${DATASETS}; do
        for level in N0 N1 N2 N3 N4; do
            run "${dataset}" "${model}" "${level}" --level "${level}"
        done
        run "${dataset}" "${model}" typo-only --noise typo
        if [ -f "data/alignment/paraphrases.${dataset}.json" ]; then
            run "${dataset}" "${model}" paraphrase-only --noise paraphrase
        fi
    done
done
echo "done: ${OUT}"
