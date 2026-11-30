#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PHASE="${1:-stage2}"
CONFIG_OVERRIDE="${2:-}"
STAGE2_GPUS="${STAGE2_GPUS:-8}"
STAGE1_GPUS="${STAGE1_GPUS:-1}"
STAGE1_CONFIG="${STAGE1_CONFIG:-configs/stage1/libero_stage1.yaml}"
STAGE2_CONFIG="${STAGE2_CONFIG:-configs/stage2/libero_stage2.yaml}"
GEAR_VLA_PYTHON="${GEAR_VLA_PYTHON:-python}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export TF_NUM_INTRAOP_THREADS="${TF_NUM_INTRAOP_THREADS:-1}"
export TF_NUM_INTEROP_THREADS="${TF_NUM_INTEROP_THREADS:-1}"
export TF_CPP_MIN_LOG_LEVEL="${TF_CPP_MIN_LOG_LEVEL:-2}"
export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"
export PYTHONUNBUFFERED=1

case "${PHASE}" in
  stage1|stage2) ;;
  all)
    echo "'all' now runs direct Stage 2; Stage 1 is not required by this recipe." >&2
    PHASE="stage2"
    ;;
  *)
    echo "Usage: examples/libero/run_post_training.sh [stage1|stage2|all] [config]" >&2
    exit 2
    ;;
esac

if [[ -n "${CONFIG_OVERRIDE}" ]]; then
  CONFIG_PATH="${CONFIG_OVERRIDE}"
elif [[ "${PHASE}" == "stage1" ]]; then
  CONFIG_PATH="${STAGE1_CONFIG}"
else
  CONFIG_PATH="${STAGE2_CONFIG}"
fi
if [[ "${CONFIG_PATH}" != /* ]]; then
  CONFIG_PATH="${ROOT_DIR}/${CONFIG_PATH}"
fi
if [[ ! -f "${CONFIG_PATH}" ]]; then
  echo "Training config not found: ${CONFIG_PATH}" >&2
  exit 2
fi

required_resources=(
  data/libero_abs_rlds
  artifacts/dual.ckpt
  artifacts/libero_30hz_norm_v5_reference_tail/norm.json
  checkpoints/iflybot_vlm_vggt
)
if grep -q '\${GEAR_VLA_PRETRAINED_270K}' "${CONFIG_PATH}"; then
  if [[ -z "${GEAR_VLA_PRETRAINED_270K:-}" ]]; then
    echo "This config uses \${GEAR_VLA_PRETRAINED_270K}; set it to the 270k warm-start .pt file." >&2
    exit 2
  fi
  required_resources+=("${GEAR_VLA_PRETRAINED_270K}")
else
  required_resources+=(checkpoints/pretrained-vla.pt)
fi

for resource in "${required_resources[@]}"; do
  if [[ "${resource}" = /* ]]; then
    resource_path="${resource}"
  else
    resource_path="${ROOT_DIR}/${resource}"
  fi
  if [[ ! -e "${resource_path}" ]]; then
    echo "Missing required resource: ${resource_path}" >&2
    exit 2
  fi
done

cd "${ROOT_DIR}"
if [[ "${PHASE}" == "stage1" ]]; then
  "${GEAR_VLA_PYTHON}" -m torch.distributed.run \
    --standalone --nproc-per-node="${STAGE1_GPUS}" \
    scripts/train.py --config "${CONFIG_PATH}"
else
  "${GEAR_VLA_PYTHON}" -m torch.distributed.run \
    --standalone --nproc-per-node="${STAGE2_GPUS}" \
    scripts/train.py --config "${CONFIG_PATH}"
fi
