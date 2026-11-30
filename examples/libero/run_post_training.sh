#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PHASE="${1:-stage2}"
GEAR_VLA_PYTHON="${GEAR_VLA_PYTHON:-python}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export TF_NUM_INTRAOP_THREADS="${TF_NUM_INTRAOP_THREADS:-1}"
export TF_NUM_INTEROP_THREADS="${TF_NUM_INTEROP_THREADS:-1}"
export TF_CPP_MIN_LOG_LEVEL="${TF_CPP_MIN_LOG_LEVEL:-2}"
export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"
export PYTHONUNBUFFERED=1

case "$PHASE" in
  stage1)
    preset="${STAGE1_CONFIG:-gear_vla_libero_align}"
    processes="${STAGE1_GPUS:-1}"
    ;;
  stage2|all)
    preset="${STAGE2_CONFIG:-gear_vla_libero_finetune}"
    processes="${STAGE2_GPUS:-8}"
    ;;
  *)
    echo "Usage: examples/libero/run_post_training.sh [stage1|stage2|all] [preset or YAML]" >&2
    exit 2
    ;;
esac

preset="${2:-$preset}"
cd "$ROOT_DIR"
"$GEAR_VLA_PYTHON" - "$preset" <<'PY'
from pathlib import Path
import sys

from gear_vla.training.config import get_config

config = get_config(sys.argv[1])
for path in (
    config.model.base_model_path,
    config.weight_loader.path,
    config.data.source.path,
    config.data.latent_action_tokenizer_path,
):
    if path is not None and not Path(path).exists():
        raise SystemExit(f"Missing training input: {path}")
PY

exec "$GEAR_VLA_PYTHON" -m torch.distributed.run --standalone \
  --nproc-per-node="$processes" scripts/train.py --config "$preset"
