#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

case "${1:-}" in -h|--help) paper_usage "$0"; exit 0 ;; esac
echo "RQ1 (success and cost) and RQ2 (rules vs LLM extractor): every baseline and both of ours"
with_server "${BASH_SOURCE[0]}" "$@" || true
run_rq rq1 "none,solo,text_notes,rag_baseline:standard,rag_baseline:hipporag,global_alignment:rules,global_alignment:llm" 0 "$@"
