#!/usr/bin/env bash
set -euo pipefail

usage="Usage: examples/libero/run_all_suites.sh [host] [output-directory]"
if [[ "${1:-}" == --help || "${1:-}" == -h ]]; then
  echo "$usage"
  exit 0
fi
if (( $# > 2 )); then
  echo "$usage" >&2
  exit 2
fi

cd "$(dirname "${BASH_SOURCE[0]}")/../.."
host="${1:-127.0.0.1}"
if [[ $# -eq 2 ]]; then
  output_dir="$2"
else
  mkdir -p runs/libero_eval
  output_dir="$(mktemp -d "runs/libero_eval/$(date +%Y%m%d-%H%M%S)-XXXXXX")"
fi

for suite in libero_spatial libero_object libero_goal libero_10 libero_90; do
  examples/libero/run_evaluation.sh --host "$host" --suite "$suite" --seed 7 \
    --trials-per-task 1 --no-video --output-dir "$output_dir/$suite"
done

.venv/libero-runtime/bin/python examples/libero/summarize_results.py \
  --run-root "$output_dir" --require-libero-90 --output "$output_dir/summary.json"
