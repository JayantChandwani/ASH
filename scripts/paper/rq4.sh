#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

case "${1:-}" in -h|--help) paper_usage "$0"; exit 0 ;; esac
echo "RQ4 (property types): facts as text (C), newest-wins text (D) and ours with plain relations (E-off); E comes from RQ1"
with_server "${BASH_SOURCE[0]}" "$@" || true
run_rq rq4 "facts_text:llm,facts_newest:llm,global_alignment:llm:plain" 0 "$@"
