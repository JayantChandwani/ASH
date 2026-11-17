#!/usr/bin/env bash
set -euo pipefail

usage() {
    echo "usage: $(basename "$0") [matching] [alfworld_seen] [alfworld_unseen]" >&2
    echo "  runs the thesis grids (all three by default) with belief probes and fact logs," >&2
    echo "  inside one vLLM session that is stopped at the end, then writes the probe report" >&2
    echo "  env: OUT (outputs/thesis) PROBE_EVERY (3) GPU PORT MAX_LEN" >&2
    echo "       SERVER=running to use an already running vLLM; DRY_RUN=1 to print commands" >&2
}

SCRIPTS="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "${SCRIPTS}/.." && pwd)"
OUT="${OUT:-outputs/thesis}"
PROBE_EVERY="${PROBE_EVERY:-3}"
ARMS="experiment.arms=[none,solo,text_notes:raw,rag_baseline:standard,rag_baseline:hipporag,global_alignment:rules,global_alignment:llm]"
GAMES="experiment.games=[0,1,2,3,4,5,6,7,8,9,10,11]"
COMMON=("${ARMS}" "experiment.probe_every=${PROBE_EVERY}" "log_kg=true")

GRIDS=("$@")
if [ "${#GRIDS[@]}" -eq 0 ]; then
    GRIDS=(matching alfworld_seen alfworld_unseen)
fi
for grid in "${GRIDS[@]}"; do
    case "$grid" in
        matching|alfworld_seen|alfworld_unseen) ;;
        -h|--help) usage; exit 0 ;;
        *) echo "unknown grid: $grid" >&2; usage; exit 2 ;;
    esac
done

grid_command() {
    case "$1" in
        matching)
            echo bash "${SCRIPTS}/run_ladder.sh" agentsnet env.task=matching "${COMMON[@]}" \
                "experiment.graph_models=[ws,ba,dt]" "experiment.graph_sizes=[8]" \
                "experiment.graph_indices=[0,1,2,3]" "experiment.seeds=[0]" \
                simulation.global_rounds=40 simulation.local_epochs=1 \
                "experiment.out_dir=${OUT}/matching" ;;
        alfworld_seen)
            echo bash "${SCRIPTS}/run_ladder.sh" alfworld "${COMMON[@]}" \
                alfworld.train_eval=eval_in_distribution "${GAMES}" \
                simulation.global_rounds=12 simulation.local_epochs=3 \
                "experiment.out_dir=${OUT}/alfworld_seen" ;;
        alfworld_unseen)
            echo bash "${SCRIPTS}/run_ladder.sh" alfworld "${COMMON[@]}" \
                alfworld.train_eval=eval_out_of_distribution "${GAMES}" \
                simulation.global_rounds=12 simulation.local_epochs=3 \
                "experiment.out_dir=${OUT}/alfworld_unseen" ;;
    esac
}

run_all() {
    cd "${REPO}"
    local failed=0 dirs=()
    for grid in "${GRIDS[@]}"; do
        echo "=== ${grid} -> ${OUT}/${grid}"
        read -r -a cmd <<< "$(grid_command "$grid")"
        "${cmd[@]}" || { echo "=== ${grid} did not finish (rerun this script to resume)" >&2; failed=1; }
        [ -f "${OUT}/${grid}/runs.jsonl" ] && dirs+=("${OUT}/${grid}")
    done
    if [ "${#dirs[@]}" -gt 0 ]; then
        source "${SCRIPTS}/python_env.sh"
        "${PY[@]}" "${REPO}/experiments/probe_report.py" "${dirs[@]}" \
            --out "${OUT}/probe_report" --plot || failed=1
    fi
    return "${failed}"
}

if [ "${DRY_RUN:-0}" = "1" ]; then
    for grid in "${GRIDS[@]}"; do grid_command "$grid"; done
    exit 0
fi

if [ "${ASH_THESIS_INNER:-0}" = "1" ] || [ "${SERVER:-}" = "running" ]; then
    run_all
else
    ASH_THESIS_INNER=1 exec bash "${SCRIPTS}/with_vllm.sh" bash "${BASH_SOURCE[0]}" "${GRIDS[@]}"
fi
