#!/usr/bin/env bash

PAPER_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SCRIPTS="$(cd "${PAPER_DIR}/.." && pwd)"
REPO="$(cd "${SCRIPTS}/.." && pwd)"

OUT="${OUT:-outputs/paper}"
SIZES="${SIZES:-8,16,20,30}"
INDICES="${INDICES:-0,1,2}"
GAMES="${GAMES:-60}"
GOALS="${GOALS:-100}"
JOBS="${JOBS:-4}"
ALL_GRIDS=(matching vertex_cover alfworld webshop)

paper_usage() {
    echo "usage: $(basename "$1") [matching] [vertex_cover] [alfworld] [webshop]" >&2
    echo "  runs this research question's arms on the evaluation grids (all four by default)," >&2
    echo "  grids side by side against one vLLM server, then stops vLLM" >&2
    echo "  env: OUT (outputs/paper) SIZES (8,16,20,30) INDICES (0,1,2) GAMES (60) GOALS (100)" >&2
    echo "       JOBS (4 grids at once) GPU PORT MODEL MAX_LEN" >&2
    echo "       SERVER=running to use an already running vLLM; DRY_RUN=1 to print commands" >&2
}

numbers() {
    local count="$1"
    seq -s, 0 $((count - 1))
}

grid_args() {
    case "$1" in
        matching|vertex_cover)
            echo agentsnet "env.task=$1" "experiment.graph_models=[ws,ba,dt]" \
                "experiment.graph_sizes=[${SIZES}]" "experiment.graph_indices=[${INDICES}]" \
                "experiment.seeds=[0]" simulation.global_rounds=40 simulation.local_epochs=1 ;;
        alfworld)
            echo alfworld alfworld.train_eval=eval_out_of_distribution \
                "experiment.games=[$(numbers "${GAMES}")]" \
                simulation.global_rounds=12 simulation.local_epochs=3 ;;
        webshop)
            echo webshop "experiment.goals=[$(numbers "${GOALS}")]" \
                simulation.global_rounds=6 simulation.local_epochs=2 ;;
    esac
}

check_grids() {
    local grid
    for grid in "$@"; do
        case "$grid" in
            matching|vertex_cover|alfworld|webshop) ;;
            *) echo "unknown grid: $grid" >&2; return 2 ;;
        esac
    done
}

run_rq() {
    local name="$1" arms="$2" probe_every="$3"
    shift 3
    local grids=("$@")
    [ "${#grids[@]}" -gt 0 ] || grids=("${ALL_GRIDS[@]}")
    check_grids "${grids[@]}" || return 2
    local commands=() grid
    for grid in "${grids[@]}"; do
        commands+=("bash ${SCRIPTS}/run_ladder.sh $(grid_args "$grid") experiment.arms=[${arms}] experiment.probe_every=${probe_every} log_kg=true experiment.out_dir=${OUT}/${name}/${grid}")
    done
    if [ "${DRY_RUN:-0}" = "1" ]; then
        printf '%s\n' "${commands[@]}"
        return 0
    fi
    cd "${REPO}"
    mkdir -p "${OUT}/${name}"
    local failed=0 pids=() i
    for i in "${!grids[@]}"; do
        while [ "$(jobs -rp | wc -l)" -ge "${JOBS}" ]; do
            sleep 10
        done
        echo "=== ${name}/${grids[$i]} started (log: ${OUT}/${name}/${grids[$i]}.log)"
        bash -c "${commands[$i]}" >"${OUT}/${name}/${grids[$i]}.log" 2>&1 &
        pids+=("$!")
    done
    for i in "${!pids[@]}"; do
        if wait "${pids[$i]}"; then
            echo "=== ${name}/${grids[$i]} finished"
        else
            echo "=== ${name}/${grids[$i]} did not finish; rerun to resume (log: ${OUT}/${name}/${grids[$i]}.log)" >&2
            failed=1
        fi
    done
    return "${failed}"
}

with_server() {
    local script="$1"
    shift
    if [ "${DRY_RUN:-0}" = "1" ] || [ "${ASH_PAPER_INNER:-0}" = "1" ] || [ "${SERVER:-}" = "running" ]; then
        return 1
    fi
    ASH_PAPER_INNER=1 exec bash "${SCRIPTS}/with_vllm.sh" bash "${script}" "$@"
}
