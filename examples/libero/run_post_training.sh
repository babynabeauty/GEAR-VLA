#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PHASE=stage2
usage="Usage: examples/libero/run_post_training.sh [stage1|stage2] [preset or YAML] [--resume-step STEP | --resume-from FILE]"
if (( $# )) && [[ $1 != -* ]]; then
  PHASE=$1
  shift
fi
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
    preset="${STAGE2_CONFIG:-gear_vla_libero}"
    processes="${STAGE2_GPUS:-8}"
    ;;
  *)
    echo "$usage" >&2
    exit 2
    ;;
esac

if (( $# )) && [[ $1 != -* ]]; then
  preset=$1
  shift
  usage="Train with $preset. Use --exp-name NAME for a new run, or --resume-step STEP to continue training."
fi
for arg in "$@"; do
  if [[ $arg == --help || $arg == -h ]]; then
    echo "$usage"
    exit 0
  fi
done
cd "$ROOT_DIR"
"$GEAR_VLA_PYTHON" - --config "$preset" "$@" <<'PY'
from pathlib import Path
from scripts.train import load_train_config

config = load_train_config()
for path in (
    config.model.base_model_path,
    config.weight_loader.path if config.resume_from_checkpoint is None else None,
    config.data.source.path,
    config.data.latent_action_tokenizer_path,
):
    if path is not None and not Path(path).exists():
        raise SystemExit(f"Missing training input: {path}")
PY

exec "$GEAR_VLA_PYTHON" -m torch.distributed.run --standalone \
  --nproc-per-node="$processes" scripts/train.py --config "$preset" "$@"
