#!/usr/bin/env bash

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

if [ -n "${PYTHON:-}" ]; then
    PY=("${PYTHON}")
    PY_FROM="PYTHON"
elif [ -n "${VIRTUAL_ENV:-}" ] && [ -x "${VIRTUAL_ENV}/bin/python" ]; then
    PY=("${VIRTUAL_ENV}/bin/python")
    PY_FROM="active virtualenv ${VIRTUAL_ENV}"
elif [ -x "${REPO}/.venv/bin/python" ]; then
    PY=("${REPO}/.venv/bin/python")
    PY_FROM="${REPO}/.venv"
elif command -v conda >/dev/null 2>&1 \
        && conda env list 2>/dev/null | awk '{print $1}' | grep -qx "${CONDA_ENV:-qmul}"; then
    PY=(conda run --no-capture-output -n "${CONDA_ENV:-qmul}" python)
    PY_FROM="conda env ${CONDA_ENV:-qmul}"
else
    PY=(python3)
    PY_FROM="python3 on PATH"
fi
