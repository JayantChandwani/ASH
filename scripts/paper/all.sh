#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

case "${1:-}" in -h|--help) paper_usage "$0"; echo "  runs rq1, rq3 and rq4 side by side in one vLLM session" >&2; exit 0 ;; esac
with_server "${BASH_SOURCE[0]}" "$@" || true
cd "${REPO}"
mkdir -p "${OUT}"
failed=0
pids=()
for rq in rq1 rq3 rq4; do
    SERVER=running bash "${PAPER_DIR}/${rq}.sh" "$@" >"${OUT}/${rq}.log" 2>&1 &
    pids+=("$!")
    echo "=== ${rq} started (log: ${OUT}/${rq}.log)"
done
for i in 0 1 2; do
    wait "${pids[$i]}" || failed=1
done
echo "=== all research questions done (failed=${failed}); rerun to resume anything unfinished"
exit "${failed}"
