#!/usr/bin/env bash
# Reproduce the candidate end to end: pinned R2 data, seed-42 LoRA, base eval, adapter eval.
#
# Usage: bash competition/scope_qa/run_pipeline.sh [--seed N] [--output-dir DIR]
#            [--data-mode auto|public|generate] [--dry-run]
# The script trains on one visible GPU and writes every output outside the repository tree.
# No training row, eval row or weight is committed: the loader rebuilds each split from its
# pinned generator or takes it from the pinned public Hugging Face revision.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
SCOPE_DIR="$ROOT/competition/scope_qa"
SEED=42
DATA_MODE="auto"
TMP_ROOT="${TMPDIR:-/tmp}"
TMP_ROOT="${TMP_ROOT%/}"
OUTPUT_DIR="${OUTPUT_DIR:-$TMP_ROOT/ft-hf-scope-pipeline}"
DRY_RUN=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --seed) SEED="$2"; shift 2 ;;
    --seed=*) SEED="${1#*=}"; shift ;;
    --output-dir) OUTPUT_DIR="$2"; shift 2 ;;
    --output-dir=*) OUTPUT_DIR="${1#*=}"; shift ;;
    --data-mode) DATA_MODE="$2"; shift 2 ;;
    --data-mode=*) DATA_MODE="${1#*=}"; shift ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help) sed -n '2,8p' "$0"; exit 0 ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
done

case "$DATA_MODE" in
  auto|public|generate) ;;
  *) echo "--data-mode must be auto, public or generate" >&2; exit 2 ;;
esac

TRAIN_DIR="$OUTPUT_DIR/train"
BASE_DIR="$OUTPUT_DIR/eval-base"
ADAPTER_DIR="$OUTPUT_DIR/eval-adapter"
CHECKPOINT="$TRAIN_DIR/checkpoints/checkpoint-60"
REPORT="$OUTPUT_DIR/report.json"
export FT_HF_DATA_DIR="$OUTPUT_DIR/data"

TRAIN_ARGS=(--seed "$SEED" --output-dir "$TRAIN_DIR" --data-dir "$FT_HF_DATA_DIR" --data-mode "$DATA_MODE")
BASE_ARGS=(--seed "$SEED" --output-dir "$BASE_DIR" --data-mode "$DATA_MODE")
ADAPTER_ARGS=(--adapter "$CHECKPOINT" --seed "$SEED" --output-dir "$ADAPTER_DIR" --data-mode "$DATA_MODE")
if [[ "$DRY_RUN" -eq 1 ]]; then
  TRAIN_ARGS+=(--dry-run)
  BASE_ARGS+=(--dry-run)
  ADAPTER_ARGS+=(--dry-run)
fi

bash "$SCOPE_DIR/train_r2.sh" "${TRAIN_ARGS[@]}"
bash "$SCOPE_DIR/eval.sh" "${BASE_ARGS[@]}"
bash "$SCOPE_DIR/eval.sh" "${ADAPTER_ARGS[@]}"

if [[ "$DRY_RUN" -eq 1 ]]; then
  printf 'REPORT=%s\n' "$REPORT"
  exit 0
fi

PYTHON_BIN="${PYTHON_BIN:-python}"
"$PYTHON_BIN" "$SCOPE_DIR/report.py" \
  "$BASE_DIR/summary.json" "$ADAPTER_DIR/summary.json" "$REPORT"
printf 'report: %s\n' "$REPORT"
