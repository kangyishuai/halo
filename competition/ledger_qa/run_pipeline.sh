#!/usr/bin/env bash
# Reproduce the ledger result end to end: train the seed-42 60-step LoRA, then score the
# base model and the adapter in separate processes and merge the two reports.
#
# Usage: bash competition/ledger_qa/run_pipeline.sh [--seed N] [--eval-seed N]
#            [--output-dir DIR] [--adapter PATH] [--skip-train] [--train-only] [--limit N] [--dry-run]
# The script trains on one visible GPU and writes every output outside the repository tree.
# It installs nothing: torch, transformers, peft and safetensors come from the pinned image.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
LEDGER="$ROOT/competition/ledger_qa"
SEED=42
EVAL_SEED=42
TMP_ROOT="${TMPDIR:-/tmp}"
TMP_ROOT="${TMP_ROOT%/}"
OUTPUT_DIR="${OUTPUT_DIR:-$TMP_ROOT/ft-gemma-ledger-pipeline}"
ADAPTER=""
SKIP_TRAIN=0
TRAIN_ONLY=0
LIMIT=""
DRY_RUN=0
PYTHON_BIN="${PYTHON_BIN:-python}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --seed) SEED="$2"; shift 2 ;;
    --seed=*) SEED="${1#*=}"; shift ;;
    --eval-seed) EVAL_SEED="$2"; shift 2 ;;
    --eval-seed=*) EVAL_SEED="${1#*=}"; shift ;;
    --output-dir) OUTPUT_DIR="$2"; shift 2 ;;
    --output-dir=*) OUTPUT_DIR="${1#*=}"; shift ;;
    --adapter) ADAPTER="$2"; shift 2 ;;
    --adapter=*) ADAPTER="${1#*=}"; shift ;;
    --skip-train) SKIP_TRAIN=1; shift ;;
    --train-only) TRAIN_ONLY=1; shift ;;
    --limit) LIMIT="$2"; shift 2 ;;
    --limit=*) LIMIT="${1#*=}"; shift ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help) sed -n '2,9p' "$0"; exit 0 ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
done

for value in "$SEED" "$EVAL_SEED"; do
  if ! [[ "$value" =~ ^[0-9]+$ ]] || (( value > 4294967295 )); then
    echo "--seed and --eval-seed must be integers between 0 and 4294967295" >&2
    exit 2
  fi
done
if [[ -n "$LIMIT" ]] && { ! [[ "$LIMIT" =~ ^[0-9]+$ ]] || (( LIMIT < 1 )); }; then
  echo "--limit must be a positive integer" >&2
  exit 2
fi

# Reference check: every run writes outside the repository tree.
absolute_output="$OUTPUT_DIR"
if [[ "$absolute_output" != /* ]]; then
  absolute_output="$PWD/$absolute_output"
fi
case "$absolute_output" in
  "$ROOT"|"$ROOT"/*) echo "output must be outside the repository tree: $OUTPUT_DIR" >&2; exit 2 ;;
esac
OUTPUT_DIR="$absolute_output"

TRAIN_DIR="$OUTPUT_DIR/train"
TRAIN_CONFIG="$TRAIN_DIR/sft.runtime.yaml"
CHECKPOINT="$TRAIN_DIR/checkpoints/checkpoint-60"
EVAL_DIR="$OUTPUT_DIR/eval"

if [[ -n "$ADAPTER" ]]; then
  SKIP_TRAIN=1
elif [[ "$SKIP_TRAIN" -eq 1 ]]; then
  ADAPTER="$CHECKPOINT"
fi
if [[ -n "$ADAPTER" ]] && [[ -d "$ADAPTER" ]]; then
  ADAPTER="$(cd "$ADAPTER" && pwd)"
fi

if [[ "$DRY_RUN" -eq 1 ]]; then
  printf 'OUTPUT_DIR=%s\n' "$OUTPUT_DIR"
  printf 'TRAIN_CONFIG=%s\n' "$TRAIN_CONFIG"
  printf 'CHECKPOINT=%s\n' "$CHECKPOINT"
  if [[ -z "$ADAPTER" ]]; then
    printf 'TRAIN: %s scripts/training/sft.py %s\n' "$PYTHON_BIN" "$TRAIN_CONFIG"
  fi
  if [[ "$TRAIN_ONLY" -eq 1 ]]; then exit 0; fi
  effective_adapter="${ADAPTER:-$CHECKPOINT}"
  printf 'ADAPTER=%s\n' "$effective_adapter"
  printf 'EVAL_BASE: bash %s --arm base --adapter %s --seed %s --output-dir %s\n' \
    "$LEDGER/eval.sh" "$effective_adapter" "$EVAL_SEED" "$EVAL_DIR/base"
  printf 'EVAL_ADAPTER: bash %s --arm adapter --adapter %s --seed %s --output-dir %s\n' \
    "$LEDGER/eval.sh" "$effective_adapter" "$EVAL_SEED" "$EVAL_DIR/adapter"
  printf 'REPORT: %s -m competition.ledger_qa.report --base %s --adapter %s --out %s\n' \
    "$PYTHON_BIN" "$EVAL_DIR/base/report.json" "$EVAL_DIR/adapter/report.json" "$OUTPUT_DIR/report.json"
  exit 0
fi

export HF_HUB_DISABLE_IMPLICIT_TOKEN=1
export HF_HUB_DISABLE_TELEMETRY=1
export TOKENIZERS_PARALLELISM=false
unset HF_TOKEN HUGGING_FACE_HUB_TOKEN
scratch=$(mktemp -d)
trap 'rm -r -- "$scratch"' EXIT
PYTHON_BIN="$PYTHON_BIN" bash "$LEDGER/bootstrap_data.sh" "$scratch"

if [[ -z "$ADAPTER" ]]; then
  mkdir -p "$TRAIN_DIR"
  "$PYTHON_BIN" - "$LEDGER/sft.yaml" "$TRAIN_CONFIG" "$scratch/train.jsonl" "$TRAIN_DIR/checkpoints" <<'PY'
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
if [[ "$TRAIN_ONLY" -eq 1 ]]; then exit 0; fi

if [[ -n "$LIMIT" ]]; then
  eval_base=(bash "$LEDGER/eval.sh" --arm base --adapter "$ADAPTER" --seed "$EVAL_SEED"
    --output-dir "$EVAL_DIR/base" --limit "$LIMIT")
  eval_adapter=(bash "$LEDGER/eval.sh" --arm adapter --adapter "$ADAPTER" --seed "$EVAL_SEED"
    --output-dir "$EVAL_DIR/adapter" --limit "$LIMIT")
else
  eval_base=(bash "$LEDGER/eval.sh" --arm base --adapter "$ADAPTER" --seed "$EVAL_SEED"
    --output-dir "$EVAL_DIR/base")
  eval_adapter=(bash "$LEDGER/eval.sh" --arm adapter --adapter "$ADAPTER" --seed "$EVAL_SEED"
    --output-dir "$EVAL_DIR/adapter")
fi

"${eval_base[@]}" --dataset "$scratch/test.jsonl"
"${eval_adapter[@]}" --dataset "$scratch/test.jsonl"
(cd "$ROOT" && "$PYTHON_BIN" -m competition.ledger_qa.report \
  --base "$EVAL_DIR/base/report.json" \
  --adapter "$EVAL_DIR/adapter/report.json" \
  --out "$OUTPUT_DIR/report.json")
printf 'report: %s\n' "$OUTPUT_DIR/report.json"
