#!/usr/bin/env bash
# Generate or download the pinned R2 training split, then train the seed-42 LoRA candidate.
#
# Usage: bash competition/scope_qa/train_r2.sh [--seed N] [--output-dir DIR] [--data-dir DIR]
#            [--data-mode auto|public|generate] [--dry-run]
# The training rows are never committed: the loader rebuilds them from the pinned generator
# or takes them from the pinned public Hugging Face revision, and checks the declared SHA-256.
# Outputs stay outside the repository tree unless --output-dir points inside it.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
SCOPE_DIR="$ROOT/competition/scope_qa"
SEED=42
TMP_ROOT="${TMPDIR:-/tmp}"
TMP_ROOT="${TMP_ROOT%/}"
OUTPUT_DIR="${OUTPUT_DIR:-$TMP_ROOT/ft-hf-scope-r2}"
DATA_DIR=""
DATA_MODE="auto"
DRY_RUN=0
PYTHON_BIN="${PYTHON_BIN:-python}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --seed) SEED="$2"; shift 2 ;;
    --seed=*) SEED="${1#*=}"; shift ;;
    --output-dir) OUTPUT_DIR="$2"; shift 2 ;;
    --output-dir=*) OUTPUT_DIR="${1#*=}"; shift ;;
    --data-dir) DATA_DIR="$2"; shift 2 ;;
    --data-dir=*) DATA_DIR="${1#*=}"; shift ;;
    --data-mode) DATA_MODE="$2"; shift 2 ;;
    --data-mode=*) DATA_MODE="${1#*=}"; shift ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help) sed -n '2,8p' "$0"; exit 0 ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
done

if ! [[ "$SEED" =~ ^[0-9]+$ ]] || (( SEED > 4294967295 )); then
  echo "--seed must be an integer between 0 and 4294967295" >&2
  exit 2
fi
case "$DATA_MODE" in
  auto|public|generate) ;;
  *) echo "--data-mode must be auto, public or generate" >&2; exit 2 ;;
esac
if [[ -z "$DATA_DIR" ]]; then
  DATA_DIR="$OUTPUT_DIR/data"
fi
CHECKPOINT_DIR="$OUTPUT_DIR/checkpoints"
CHECKPOINT="$CHECKPOINT_DIR/checkpoint-60"
RUN_CONFIG="$OUTPUT_DIR/sft.runtime.yaml"
LOADER="$SCOPE_DIR/load_data.py"
CONFIG="$SCOPE_DIR/r2/sft.yaml"
MATERIALIZE="$SCOPE_DIR/materialize_config.py"
TRAIN="$ROOT/scripts/training/sft.py"

for path in "$LOADER" "$CONFIG" "$MATERIALIZE" "$TRAIN"; do
  if [[ ! -f "$path" ]]; then
    echo "missing required file: $path" >&2
    exit 2
  fi
done

load=(
  "$PYTHON_BIN" "$LOADER"
  "--source=r2_train"
  "--output=$DATA_DIR/train.jsonl"
  "--mode=$DATA_MODE"
)
materialize=(
  "$PYTHON_BIN" "$MATERIALIZE" "$CONFIG" "$RUN_CONFIG"
  "--dataset=$DATA_DIR/train.jsonl"
  "--output-dir=$CHECKPOINT_DIR"
)
train=(
  "$PYTHON_BIN" "$TRAIN" "$RUN_CONFIG"
  "--seed=$SEED"
  "--data_seed=$SEED"
  "--report_to=none"
)

if [[ "$DRY_RUN" -eq 1 ]]; then
  load+=("--dry-run")
  printf 'DATA_DIR=%s\n' "$DATA_DIR"
  printf 'RUN_CONFIG=%s\n' "$RUN_CONFIG"
  printf '%q ' "${load[@]}"; printf '\n'
  printf '%q ' "${materialize[@]}"; printf '\n'
  printf '%q ' "${train[@]}"; printf '\n'
  printf 'CHECKPOINT=%s\n' "$CHECKPOINT"
  exit 0
fi

mkdir -p "$DATA_DIR" "$CHECKPOINT_DIR"
"${load[@]}"
"${materialize[@]}"
"${train[@]}"

if [[ ! -d "$CHECKPOINT" ]]; then
  echo "training finished without $CHECKPOINT" >&2
  exit 1
fi
printf 'checkpoint: %s\n' "$CHECKPOINT"
