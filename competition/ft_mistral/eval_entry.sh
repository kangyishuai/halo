#!/usr/bin/env bash
# Score one model on the frozen test split, anonymously: the base model by default, or --adapter.
# Run from anywhere: bash competition/ft_mistral/eval_entry.sh --output /tmp/eval/adapter.jsonl --adapter <owner/name>
# --adapter accepts a local directory or a Hub repo id; the decoded protocol is pinned to max_new_tokens 64.
set -euo pipefail

cd "$(dirname "$0")/../.."
if [[ -z "${FT_MISTRAL_DATA:-}" ]]; then
  scratch=$(mktemp -d)
  trap 'rm -r -- "$scratch"' EXIT
  FT_MISTRAL_DATA="$scratch/data"
  bash competition/ft_mistral/bootstrap_data.sh "$FT_MISTRAL_DATA" >&2
fi
env -u HF_TOKEN -u HUGGING_FACE_HUB_TOKEN \
  HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_DISABLE_TELEMETRY=1 \
  "${PYTHON:-python}" competition/ft_mistral/evaluate.py \
  --data "$FT_MISTRAL_DATA/independent-test.jsonl" \
  --max-new-tokens 64 \
  --pin-template \
  "$@"
