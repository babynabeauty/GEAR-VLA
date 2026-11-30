#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
RUNTIME_DIR="${ROOT_DIR}/.venv/libero-runtime"
SOFTWARE_GL_DIR="${RUNTIME_DIR}/local/usr/lib/x86_64-linux-gnu"
export LIBERO_CONFIG_PATH="${LIBERO_CONFIG_PATH:-${ROOT_DIR}/.venv/libero-config}"
export LD_LIBRARY_PATH="${SOFTWARE_GL_DIR}${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
export MUJOCO_GL="${MUJOCO_GL:-osmesa}"
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD="${TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD:-1}"
export PYTHONPATH="${ROOT_DIR}/.venv/libero-source:${ROOT_DIR}/packages/gear-vla-client/src${PYTHONPATH:+:${PYTHONPATH}}"

exec "${RUNTIME_DIR}/bin/python" \
  "${ROOT_DIR}/examples/libero/evaluate.py" "$@"
