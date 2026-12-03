#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
case "${1:-}" in
  libero_spatial|libero_object|libero_goal|libero_10|libero_90)
    suite=$1
    shift
    cd "$ROOT_DIR"
    run_dir="runs/gear_vla_${suite}"
    if [[ $suite == libero_10 ]]; then
      run_dir="runs/gear_vla_libero_long"
    fi
    case "${1:-}" in
      --serve)
        shift
        source_args=(--run-dir "$run_dir")
        for arg in "$@"; do
          case "$arg" in
            --checkpoint|--checkpoint=*|--run-dir|--run-dir=*) source_args=(); break ;;
          esac
        done
        exec "${GEAR_VLA_PYTHON:-python}" scripts/serve_policy.py --config gear_vla_libero "${source_args[@]}" "$@"
        ;;
      -h|--help)
        echo "Evaluate $suite on the simulator host. Use --host HOST or --port PORT to select the model server."
        echo "On the model host, use --serve to load the latest checkpoint from $run_dir or --serve --step N to select a step."
        echo "Use --serve --checkpoint DIR for a copied checkpoint."
        exit 0
        ;;
    esac
    set -- "$@" --suite "$suite" --no-video
    ;;
  smoke)
    shift
    set -- --suite libero_spatial --task-id 0 --max-steps 2 --no-video --output-dir runs/libero_smoke "$@"
    ;;
esac

RUNTIME_DIR="${ROOT_DIR}/.venv/libero-runtime"
SOFTWARE_GL_DIR="${RUNTIME_DIR}/local/usr/lib/x86_64-linux-gnu"
export LIBERO_CONFIG_PATH="${LIBERO_CONFIG_PATH:-${ROOT_DIR}/.venv/libero-config}"
export LD_LIBRARY_PATH="${SOFTWARE_GL_DIR}${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
export MUJOCO_GL="${MUJOCO_GL:-osmesa}"
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD="${TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD:-1}"
export PYTHONPATH="${ROOT_DIR}/.venv/libero-source:${ROOT_DIR}/packages/gear-vla-client/src${PYTHONPATH:+:${PYTHONPATH}}"

exec "${RUNTIME_DIR}/bin/python" \
  "${ROOT_DIR}/examples/libero/evaluate.py" "$@"
