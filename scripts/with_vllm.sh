#!/usr/bin/env bash
set -euo pipefail

if [ "$#" -eq 0 ]; then
    echo "usage: $(basename "$0") <command...>" >&2
    echo "  starts vLLM, runs the command, then stops vLLM so the GPU is free again" >&2
    echo "  MAX_LEN is passed to the run as ASH_CONTEXT_TOKENS"
    echo "  env: MODEL PORT GPU MAX_LEN GPU_UTIL WAIT_SECS LOG VLLM_BIN PYTHON CONDA_ENV" >&2
    exit 2
fi

source "$(dirname "${BASH_SOURCE[0]}")/python_env.sh"

MODEL="${MODEL:-Qwen/Qwen2.5-7B-Instruct}"
PORT="${PORT:-8100}"
GPU="${GPU:-0}"
MAX_LEN="${MAX_LEN:-32768}"
export ASH_CONTEXT_TOKENS="${MAX_LEN}"
GPU_UTIL="${GPU_UTIL:-0.85}"
WAIT_SECS="${WAIT_SECS:-900}"
LOG="${LOG:-vllm_${PORT}.log}"
export VLLM_USE_FLASHINFER_SAMPLER="${VLLM_USE_FLASHINFER_SAMPLER:-0}"

if curl -sf "http://localhost:${PORT}/v1/models" >/dev/null; then
    echo "something is already serving on port ${PORT}; pick another PORT" >&2
    exit 1
fi

if [ -n "${VLLM_BIN:-}" ]; then
    SERVE=("${VLLM_BIN}" serve "${MODEL}")
elif command -v vllm >/dev/null 2>&1; then
    SERVE=(vllm serve "${MODEL}")
else
    SERVE=("${PY[@]}" -m vllm.entrypoints.openai.api_server --model "${MODEL}")
fi

echo "starting vLLM: ${MODEL} on GPU ${GPU}, port ${PORT} (log: ${LOG})"
echo "  with: ${SERVE[*]}"
CUDA_VISIBLE_DEVICES="${GPU}" "${SERVE[@]}" --port "${PORT}" \
    --max-model-len "${MAX_LEN}" --gpu-memory-utilization "${GPU_UTIL}" >"${LOG}" 2>&1 &
SERVER=$!

stop() {
    if kill -0 "${SERVER}" 2>/dev/null; then
        echo "stopping vLLM (pid ${SERVER}) to free the GPU"
        kill "${SERVER}" 2>/dev/null || true
        wait "${SERVER}" 2>/dev/null || true
    fi
}
trap stop EXIT
trap 'exit 130' INT TERM HUP

waited=0
until curl -sf "http://localhost:${PORT}/v1/models" >/dev/null; do
    if ! kill -0 "${SERVER}" 2>/dev/null; then
        echo "vLLM exited before it was ready; last lines of ${LOG}:" >&2
        tail -20 "${LOG}" >&2
        exit 1
    fi
    if [ "${waited}" -ge "${WAIT_SECS}" ]; then
        echo "vLLM not ready after ${WAIT_SECS}s; see ${LOG}" >&2
        exit 1
    fi
    sleep 5
    waited=$((waited + 5))
done
echo "vLLM ready after ${waited}s"

"$@"
