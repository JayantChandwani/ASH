#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
source "${SCRIPTS}/python_env.sh"

REF="${REF:-outputs/frontier_full/frontier}"
FILL="${FILL:-outputs/frontier_fill/frontier}"
BUDGET="${BUDGET:-2000}"
FIRST="${FIRST:-2}"
ALFWORLD_FIRST="${ALFWORLD_FIRST:-${FIRST}}"
WEBSHOP_FIRST="${WEBSHOP_FIRST:-${FIRST}}"
COUNT="${COUNT:-40}"
PARTS="${PARTS:-4}"
JOBS="${JOBS:-12}"
RETRIES="${RETRIES:-20}"
SHARING_ARMS="${SHARING_ARMS:-text_notes,rag_baseline:standard,mem0_style,zep_style,ours_typed_ppr}"
SINGLE_ARMS="${SINGLE_ARMS:-none,solo}"

case "${1:-}" in
    -h|--help)
        echo "usage: $(basename "$0")" >&2
        echo "  fills the frontier gaps with the exact settings of the earlier run:" >&2
        echo "  ALFWorld games and WebShop goals FIRST..FIRST+COUNT-1 for every arm at BUDGET," >&2
        echo "  and no sharing and solo on the ws and ba vertex cover graphs" >&2
        echo "  env: REF (${REF}) FILL (${FILL}) BUDGET (2000) FIRST (2) COUNT (40)" >&2
        echo "       ALFWORLD_FIRST, WEBSHOP_FIRST: where the sharing arms start (FIRST)" >&2
        echo "       PARTS (4 parallel parts per grid) JOBS (12) RETRIES (20) DRY_RUN=1" >&2
        echo "  vLLM and Ollama must already run at the addresses in REF's protocol.json" >&2
        exit 0 ;;
esac

servers() {
    "${PY[@]}" - "$1" <<'EOF'
import json
import sys

p = json.load(open(sys.argv[1]))
keys = [("agent_llm", "api_base"), ("extractor_llm", "api_base"), ("embedder", "api_base"),
        ("rag", "llm_base_url"), ("rag", "embedding_base_url")]
print(" ".join(f"{a}.{b}={p[a][b]}" for a, b in keys if p.get(a, {}).get(b)))
EOF
}

part_ids() {
    local part="$1" start="$2" i ids=()
    for ((i = start; i < FIRST + COUNT; i++)); do
        if (( (i - start) % PARTS == part )); then
            ids+=("$i")
        fi
    done
    printf '%s\n' "${ids[@]}" | paste -sd, -
}

all_ids() {
    seq -s, "${FIRST}" $((FIRST + COUNT - 1))
}

dataset_args() {
    case "$1" in
        alfworld) echo alfworld alfworld.train_eval=eval_out_of_distribution "experiment.games=[$2]" \
            simulation.global_rounds=12 simulation.local_epochs=3 experiment.probe_every=3 ;;
        webshop) echo webshop "experiment.goals=[$2]" \
            simulation.global_rounds=6 simulation.local_epochs=2 experiment.probe_every=0 ;;
        vertex_cover) echo agentsnet env.task=vertex_cover "experiment.graph_models=[$2]" \
            "experiment.graph_sizes=[8,16,20,30]" "experiment.graph_indices=[0,1,2]" \
            "experiment.seeds=[0]" simulation.global_rounds=40 simulation.local_epochs=1 \
            experiment.probe_every=3 ;;
    esac
}

commands=()
folders=()

add() {
    local folder="$1" part="$2" arms="$3" budget="$4" args="$5"
    local dir="${FILL}/${folder}/${part}"
    local ref="${REF}/${folder}/protocol.json"
    [ -f "${ref}" ] || { echo "missing ${ref}" >&2; exit 2; }
    local extra=""
    [ "${budget}" -gt 0 ] && extra="sharing.budget_chars=${budget}"
    commands+=("bash ${SCRIPTS}/run_ladder.sh ${args} experiment.arms=[${arms}] ${extra} experiment.probe_retrieval=decision log_kg=true experiment.out_dir=${dir} $(servers "${ref}")")
    folders+=("${folder}/${part}")
}

cd "${REPO}"
for grid in alfworld webshop; do
    start="${ALFWORLD_FIRST}"
    [ "${grid}" = webshop ] && start="${WEBSHOP_FIRST}"
    for ((part = 0; part < PARTS; part++)); do
        add "${grid}_budget_${BUDGET}" "part${part}" "${SHARING_ARMS}" "${BUDGET}" \
            "$(dataset_args "${grid}" "$(part_ids "${part}" "${start}")")"
    done
    add "${grid}_single" "part0" "${SINGLE_ARMS}" 0 "$(dataset_args "${grid}" "$(all_ids)")"
done
for model in ws ba; do
    add vertex_cover_single "${model}" "${SINGLE_ARMS}" 0 "$(dataset_args vertex_cover "${model}")"
done

if [ "${DRY_RUN:-0}" = "1" ]; then
    printf '%s\n' "${commands[@]}"
    echo "=== ${#commands[@]} ladder runs into ${FILL}"
    exit 0
fi

run_with_retries() {
    local command="$1" log="$2" tries=0
    until bash -c "${command}" >>"${log}" 2>&1; do
        if grep -q "was run with different settings" "${log}"; then
            echo "=== settings differ from ${REF}; not retrying (log: ${log})" >&2
            return 1
        fi
        tries=$((tries + 1))
        if [ "${tries}" -ge "${RETRIES}" ]; then
            return 1
        fi
        echo "=== attempt ${tries} stopped; resuming in 60 s (log: ${log})" >>"${log}"
        sleep 60
    done
}

pids=()
for i in "${!commands[@]}"; do
    while [ "$(jobs -rp | wc -l)" -ge "${JOBS}" ]; do
        sleep 10
    done
    dir="${FILL}/${folders[$i]}"
    mkdir -p "${dir}"
    folder="${folders[$i]%/*}"
    [ -f "${dir}/protocol.json" ] || cp "${REF}/${folder}/protocol.json" "${dir}/protocol.json"
    log="${dir}/fill.log"
    echo "=== ${folders[$i]} started (log: ${log})"
    run_with_retries "${commands[$i]}" "${log}" &
    pids+=("$!")
done
failed=0
for i in "${!pids[@]}"; do
    if wait "${pids[$i]}"; then
        echo "=== ${folders[$i]} finished"
    else
        echo "=== ${folders[$i]} did not finish; rerun this script to resume" >&2
        failed=1
    fi
done
exit "${failed}"
