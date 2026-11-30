#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
SOURCE_DIR="${1:?Usage: examples/libero/setup.sh /path/to/LIBERO}"
RUNTIME_DIR="${ROOT_DIR}/.venv/libero-runtime"
LIBERO_DIR="${ROOT_DIR}/.venv/libero-source"
CONFIG_DIR="${ROOT_DIR}/.venv/libero-config"
PYTHON_BIN="${PYTHON_BIN:-python3.10}"

if [[ ! -f "${SOURCE_DIR}/setup.py" ]]; then
  echo "LIBERO source not found at ${SOURCE_DIR}" >&2
  exit 2
fi
SOURCE_DIR="$(cd "${SOURCE_DIR}" && pwd)"
SOURCE_FINGERPRINT="$(
  cd "${SOURCE_DIR}"
  find . -type f ! -path '*/__pycache__/*' ! -name '*.pyc' ! -path './.git/*' -print0 \
    | sort -z \
    | xargs -0 sha256sum \
    | sha256sum \
    | cut -d' ' -f1
)"
SOURCE_RECORD="${CONFIG_DIR}/source.yaml"
if [[ -f "${SOURCE_RECORD}" ]]; then
  RECORDED_FINGERPRINT="$(sed -n 's/^fingerprint: //p' "${SOURCE_RECORD}")"
  if [[ "${RECORDED_FINGERPRINT}" != "${SOURCE_FINGERPRINT}" ]]; then
    echo "Existing LIBERO copy came from a different source tree." >&2
    exit 2
  fi
fi
if [[ ! -d "${LIBERO_DIR}" ]]; then
  mkdir -p "${ROOT_DIR}/.venv"
  cp -a "${SOURCE_DIR}" "${LIBERO_DIR}"
fi
if [[ ! -x "${RUNTIME_DIR}/bin/python" ]]; then
  "${PYTHON_BIN}" -m venv "${RUNTIME_DIR}"
fi

"${RUNTIME_DIR}/bin/python" -m pip install --index-url https://download.pytorch.org/whl/cpu "torch==2.6.0"
"${RUNTIME_DIR}/bin/python" -m pip install \
  "numpy==1.24.4" \
  "mujoco==3.2.3" \
  "robosuite==1.4.0" \
  "bddl==1.0.1" \
  "future==0.18.2" \
  "gym==0.25.2" \
  "imageio>=2.34,<3" \
  "imageio-ffmpeg>=0.5,<1" \
  "tqdm>=4.66,<5" \
  "PyYAML>=6,<7" \
  "websockets>=15,<16" \
  "msgpack>=1.0,<2"
"${RUNTIME_DIR}/bin/python" -m pip install "${ROOT_DIR}/packages/gear-vla-client[libero]"

SITE_PACKAGES="$("${RUNTIME_DIR}/bin/python" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')"
ROBOSUITE_DIR="${SITE_PACKAGES}/robosuite"
if [[ -f "${ROBOSUITE_DIR}/macros.py" && ! -f "${ROBOSUITE_DIR}/macros_private.py" ]]; then
  cp "${ROBOSUITE_DIR}/macros.py" "${ROBOSUITE_DIR}/macros_private.py"
fi

mkdir -p "${CONFIG_DIR}"
cat > "${SOURCE_RECORD}" <<EOF
fingerprint: ${SOURCE_FINGERPRINT}
EOF
"${RUNTIME_DIR}/bin/python" - "${LIBERO_DIR}" "${CONFIG_DIR}/config.yaml" <<'PY'
from pathlib import Path
import sys
import yaml

root = Path(sys.argv[1]) / "libero"
benchmark = root / "libero"
paths = {
    "assets": benchmark / "assets",
    "bddl_files": benchmark / "bddl_files",
    "benchmark_root": benchmark,
    "datasets": root / "datasets",
    "init_states": benchmark / "init_files",
}
Path(sys.argv[2]).write_text(yaml.safe_dump({k: str(v) for k, v in paths.items()}), encoding="utf-8")
PY

echo "LIBERO evaluation environment is ready at ${RUNTIME_DIR}"
