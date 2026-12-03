#!/usr/bin/env bash
set -euo pipefail

exec "$(dirname "${BASH_SOURCE[0]}")/../run_post_training.sh" stage2 gear_vla_libero_spatial "$@"
