#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

SHARING_ARMS="${SHARING_ARMS:-text_notes,rag_baseline:standard,mem0_style,zep_style,ours_typed_ppr}"
SINGLE_ARMS="${SINGLE_ARMS:-none,solo}"
BUDGETS="${BUDGETS:-500,2000}"
PROBE_EVERY="${PROBE_EVERY:-3}"
EXTRA="${EXTRA:-}"

case "${1:-}" in
    -h|--help)
        paper_usage "$0"
        echo "  frontier env: SHARING_ARMS BUDGETS (500,2000) SINGLE_ARMS PROBE_EVERY" >&2
        echo "       EXTRA: more Hydra overrides for every run, e.g." >&2
        echo "       EXTRA='rag.embedding_base_url=http://localhost:11435/v1'" >&2
        exit 0 ;;
esac

grid_probe() {
    case "$1" in
        matching|vertex_cover|alfworld) echo "${PROBE_EVERY}" ;;
        *) echo 0 ;;
    esac
}

count_list() {
    tr ',' '\n' <<<"$1" | grep -c .
}

grid_tasks() {
    case "$1" in
        matching|vertex_cover)
            echo $((3 * $(count_list "${SIZES}") * $(count_list "${INDICES}"))) ;;
        alfworld) echo "${GAMES}" ;;
        webshop) echo "${GOALS}" ;;
    esac
}

frontier_commands() {
    local grid="$1" probe budget
    probe=$(grid_probe "$grid")
    for budget in ${BUDGETS//,/ }; do
        echo "bash ${SCRIPTS}/run_ladder.sh $(grid_args "$grid") experiment.arms=[${SHARING_ARMS}] sharing.budget_chars=${budget} experiment.probe_every=${probe} experiment.probe_retrieval=decision log_kg=true experiment.out_dir=${OUT}/frontier/$(basename "$grid")_budget_${budget} ${EXTRA}"
    done
    echo "bash ${SCRIPTS}/run_ladder.sh $(grid_args "$grid") experiment.arms=[${SINGLE_ARMS}] experiment.probe_every=${probe} experiment.probe_retrieval=decision log_kg=true experiment.out_dir=${OUT}/frontier/$(basename "$grid")_single ${EXTRA}"
}

run_commands() {
    local label="$1"
    shift
    local commands=("$@") i pids=() failed=0
    cd "${REPO}"
    mkdir -p "${OUT}/frontier"
    for i in "${!commands[@]}"; do
        while [ "$(jobs -rp | wc -l)" -ge "${JOBS}" ]; do
            sleep 10
        done
        echo "=== ${label} ${i} started (log: ${OUT}/frontier/${label}_${i}.log)"
        bash -c "${commands[$i]}" >"${OUT}/frontier/${label}_${i}.log" 2>&1 &
        pids+=("$!")
    done
    for i in "${!pids[@]}"; do
        if wait "${pids[$i]}"; then
            echo "=== ${label} ${i} finished"
        else
            echo "=== ${label} ${i} did not finish; rerun to resume (log: ${OUT}/frontier/${label}_${i}.log)" >&2
            failed=1
        fi
    done
    return "${failed}"
}

grids=("$@")
[ "${#grids[@]}" -gt 0 ] || grids=("${ALL_GRIDS[@]}")
check_grids "${grids[@]}" || exit 2

echo "RQ3 frontier: ${SHARING_ARMS} at ${BUDGETS} characters, plus ${SINGLE_ARMS} once, on ${grids[*]}"

with_server "${BASH_SOURCE[0]}" "${grids[@]}" || true

arm_runs=$(($(count_list "${SHARING_ARMS}") * $(count_list "${BUDGETS}") \
    + $(count_list "${SINGLE_ARMS}")))
tasks=0
for grid in "${grids[@]}"; do
    tasks=$((tasks + $(grid_tasks "$grid")))
done

commands=()
for grid in "${grids[@]}"; do
    while IFS= read -r line; do
        commands+=("$line")
    done < <(frontier_commands "$grid")
done

if [ "${DRY_RUN:-0}" = "1" ]; then
    printf '%s\n' "${commands[@]}"
    echo "=== ${#commands[@]} ladder runs, ${arm_runs} arm settings per task, ${tasks} tasks: $((arm_runs * tasks)) episodes"
    exit 0
fi

run_commands frontier "${commands[@]}"
