#!/usr/bin/env bash
# Train the fixed 60-step archive LoRA. Optional first argument names its new output root.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd -P)
OUT="${1:-${OUT:-/tmp/glimmer-archive-60}}" bash "$here/run_pipeline.sh" --train-only
