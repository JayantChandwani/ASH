#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

case "${1:-}" in -h|--help) paper_usage "$0"; exit 0 ;; esac
echo "RQ3 (false beliefs): sharing arms with a belief probe every ${PROBE_EVERY:-3} decisions, run apart from RQ1"
grids=("$@")
[ "${#grids[@]}" -gt 0 ] || grids=(matching vertex_cover alfworld)
for grid in "${grids[@]}"; do
    if [ "$grid" = webshop ]; then
        echo "webshop has no belief probes yet; RQ3 runs on matching, vertex_cover and alfworld" >&2
        exit 2
    fi
done
with_server "${BASH_SOURCE[0]}" "${grids[@]}" || true
run_rq rq3 "text_notes,rag_baseline:standard,rag_baseline:hipporag,global_alignment:rules,global_alignment:llm" "${PROBE_EVERY:-3}" "${grids[@]}"
