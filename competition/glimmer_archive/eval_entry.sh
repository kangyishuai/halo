#!/usr/bin/env bash
# Score the frozen archive split. Pass --adapter only to the adapter arm.
set -euo pipefail

cd "$(dirname "$0")/../.."
here=competition/glimmer_archive
if [[ -z "${GLIMMER_DATA_DIR:-}" ]]; then
  scratch=$(mktemp -d)
  trap 'rm -r -- "$scratch"' EXIT
  GLIMMER_DATA_DIR="$scratch/data"
  bash "$here/bootstrap_data.sh" "$GLIMMER_DATA_DIR"
else
  bash "$here/bootstrap_data.sh" --verify "$GLIMMER_DATA_DIR"
fi
env -u HF_TOKEN -u HUGGING_FACE_HUB_TOKEN -u HUGGINGFACEHUB_API_TOKEN \
  HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_DISABLE_TELEMETRY=1 \
  "${PYTHON:-python}" "$here/evaluate.py" \
  --data "$GLIMMER_DATA_DIR/test.jsonl" \
  --reasoning-effort low --max-new-tokens 256 --batch-size 8 "$@"
