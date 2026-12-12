#!/usr/bin/env bash
# Reproduce the GPT-OSS scope-QA result end to end: rebuild the pinned data, train the
# seed-42 LoRA, then score the base model and the adapter with the requested eval seeds.
#
# Usage: bash competition/scope_qa/run_pipeline.sh [--seed N] [--eval-seeds "0 1 2"]
#            [--output-dir DIR] [--adapter PATH_OR_HUB_ID] [--skip-train] [--train-only] [--dry-run]
# Every output, including the rebuilt rows, stays outside the repository tree.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
SCOPE="$ROOT/competition/scope_qa"
SEED=42
EVAL_SEEDS="0 1 2"
TMP_ROOT="${TMPDIR:-/tmp}"
TMP_ROOT="${TMP_ROOT%/}"
OUTPUT_DIR="${OUTPUT_DIR:-$TMP_ROOT/ft-gpt-oss-scope-pipeline}"
ADAPTER=""
SKIP_TRAIN=0
TRAIN_ONLY=0
DRY_RUN=0
PYTHON_BIN="${PYTHON_BIN:-python}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --seed) SEED="$2"; shift 2 ;;
    --seed=*) SEED="${1#*=}"; shift ;;
    --eval-seeds) EVAL_SEEDS="$2"; shift 2 ;;
    --eval-seeds=*) EVAL_SEEDS="${1#*=}"; shift ;;
    --output-dir) OUTPUT_DIR="$2"; shift 2 ;;
    --output-dir=*) OUTPUT_DIR="${1#*=}"; shift ;;
    --adapter) ADAPTER="$2"; shift 2 ;;
    --adapter=*) ADAPTER="${1#*=}"; shift ;;
    --skip-train) SKIP_TRAIN=1; shift ;;
    --train-only) TRAIN_ONLY=1; shift ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help) sed -n '2,9p' "$0"; exit 0 ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
done

if ! [[ "$SEED" =~ ^[0-9]+$ ]] || (( SEED > 4294967295 )); then
  echo "--seed must be an integer between 0 and 4294967295" >&2
  exit 2
fi
EVAL_SEEDS="${EVAL_SEEDS//,/ }"
eval_seed_list=()
read -r -a eval_seed_list <<< "$EVAL_SEEDS" || true
if [[ "${#eval_seed_list[@]}" -eq 0 ]]; then
  echo "--eval-seeds must name at least one seed" >&2
  exit 2
fi
for eval_seed in "${eval_seed_list[@]}"; do
  if ! [[ "$eval_seed" =~ ^[0-9]+$ ]] || (( eval_seed > 4294967295 )); then
    echo "--eval-seeds entries must be integers between 0 and 4294967295" >&2
    exit 2
  fi
done

# Every run writes, including the rebuilt rows, outside the repository tree.
absolute_output="$OUTPUT_DIR"
if [[ "$absolute_output" != /* ]]; then
  absolute_output="$PWD/$absolute_output"
fi
case "$absolute_output" in
  "$ROOT"|"$ROOT"/*) echo "output must be outside the repository tree: $OUTPUT_DIR" >&2; exit 2 ;;
esac

TRAIN_DIR="$OUTPUT_DIR/train"
TRAIN_CONFIG="$TRAIN_DIR/sft.runtime.yaml"
CHECKPOINT="$TRAIN_DIR/checkpoints/checkpoint-60"
DATA_DIR="$OUTPUT_DIR/data"
TRAIN_DATA="$DATA_DIR/train.jsonl"
TEST_DATA="$DATA_DIR/test.jsonl"
EVAL_DIR="$OUTPUT_DIR/eval"

if [[ "$TRAIN_ONLY" == 1 && ( -n "$ADAPTER" || "$SKIP_TRAIN" == 1 ) ]]; then
  echo "--train-only needs a training run" >&2
  exit 2
fi

if [[ -n "$ADAPTER" ]]; then
  SKIP_TRAIN=1
elif [[ "$SKIP_TRAIN" -eq 1 ]]; then
  ADAPTER="$CHECKPOINT"
fi

if [[ "$DRY_RUN" -eq 1 ]]; then
  printf 'TRAIN_CONFIG=%s\n' "$TRAIN_CONFIG"
  printf 'CHECKPOINT=%s\n' "$CHECKPOINT"
  printf 'DATA_TRAIN=%s\n' "$TRAIN_DATA"
  printf 'DATA_TEST=%s\n' "$TEST_DATA"
  printf 'LOAD_TRAIN: '
  printf '%q ' "$PYTHON_BIN" "$SCOPE/load_data.py" --source=gptoss_train "--output=$TRAIN_DATA"
  printf '\nLOAD_TEST: '
  printf '%q ' "$PYTHON_BIN" "$SCOPE/load_data.py" --source=gptoss_test "--output=$TEST_DATA"
  printf '\n'
  effective_adapter="${ADAPTER:-$CHECKPOINT}"
  if [[ -z "$ADAPTER" ]]; then
    printf 'TRAIN: '
    printf '%q ' "$PYTHON_BIN" scripts/training/sft.py "$TRAIN_CONFIG"
    printf '\n'
  fi
  if [[ "$TRAIN_ONLY" == 1 ]]; then exit 0; fi
  printf 'ADAPTER=%q\n' "$effective_adapter"
  printf 'EVAL: ADAPTER=%q DATASET=%q OUT=%q SEEDS=%q bash %q\n' \
    "$effective_adapter" "$TEST_DATA" "$EVAL_DIR" "$EVAL_SEEDS" "$SCOPE/compare_gptoss.sh"
  printf 'REPORT=%s\n' "$OUTPUT_DIR/report.json"
  exit 0
fi

mkdir -p "$DATA_DIR"
"$PYTHON_BIN" "$SCOPE/load_data.py" --source=gptoss_train "--output=$TRAIN_DATA"
"$PYTHON_BIN" "$SCOPE/load_data.py" --source=gptoss_test "--output=$TEST_DATA"

if [[ -z "$ADAPTER" ]]; then
  mkdir -p "$TRAIN_DIR"
  export HF_HUB_DISABLE_IMPLICIT_TOKEN=1
  export HF_HUB_DISABLE_TELEMETRY=1
  export TOKENIZERS_PARALLELISM=false
  unset HF_TOKEN HUGGING_FACE_HUB_TOKEN
  "$PYTHON_BIN" - "$SCOPE/sft-gptoss-scope.yaml" "$TRAIN_CONFIG" \
    "$TRAIN_DATA" "$TRAIN_DIR/checkpoints" <<'PY'
import sys

import yaml

source, destination, dataset, output_dir = sys.argv[1:]
with open(source, encoding="utf-8") as handle:
    config = yaml.safe_load(handle)
config["dataset"] = dataset
config["output_dir"] = output_dir
with open(destination, "w", encoding="utf-8") as handle:
    yaml.safe_dump(config, handle, sort_keys=False)
PY

  if ! (cd "$ROOT" && "$PYTHON_BIN" scripts/training/sft.py "$TRAIN_CONFIG") \
      > "$TRAIN_DIR/train.log" 2>&1; then
    tail -n 80 "$TRAIN_DIR/train.log" >&2
    echo "training failed; full log: $TRAIN_DIR/train.log" >&2
    exit 1
  fi
  if [[ ! -f "$CHECKPOINT/adapter_config.json" ]]; then
    echo "training finished without $CHECKPOINT/adapter_config.json" >&2
    exit 1
  fi
  ADAPTER="$CHECKPOINT"
fi

if [[ "$TRAIN_ONLY" == 1 ]]; then
  printf 'checkpoint: %s\n' "$CHECKPOINT"
  exit 0
fi

if [[ "$ADAPTER" == /* || "$ADAPTER" == ./* || "$ADAPTER" == ../* ]]; then
  if [[ ! -f "$ADAPTER/adapter_config.json" ]]; then
    echo "local adapter not found: $ADAPTER" >&2
    exit 2
  fi
fi

export HF_HUB_DISABLE_IMPLICIT_TOKEN=1
export HF_HUB_DISABLE_TELEMETRY=1
export TOKENIZERS_PARALLELISM=false
unset HF_TOKEN HUGGING_FACE_HUB_TOKEN

ADAPTER="$ADAPTER" DATASET="$TEST_DATA" OUT="$EVAL_DIR" SEEDS="$EVAL_SEEDS" \
  PYTHON="$PYTHON_BIN" bash "$SCOPE/compare_gptoss.sh"
"$PYTHON_BIN" "$SCOPE/report.py" "$EVAL_DIR" --seeds "${eval_seed_list[@]}" \
  --out "$OUTPUT_DIR/report.json"
printf 'report: %s\n' "$OUTPUT_DIR/report.json"
