#!/usr/bin/env bash
# Score the base Gemma 4 model or one LoRA adapter on the frozen ledger test set.
#
# Usage: bash competition/ledger_qa/eval.sh [--adapter PATH] [--arm base|adapter|both]
#            [--seed N] [--dataset PATH] [--output-dir DIR] [--batch-size N]
#            [--max-new-tokens N] [--limit N] [--dry-run]
# The run is anonymous: implicit HuggingFace tokens and telemetry are disabled, and one
# arm is scored per process so the two arms never share a loaded model.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
LEDGER="$ROOT/competition/ledger_qa"
DATASET=""
ADAPTER=""
ARM="auto"
SEED=42
BATCH_SIZE=8
MAX_NEW_TOKENS=64
LIMIT=""
TMP_ROOT="${TMPDIR:-/tmp}"
TMP_ROOT="${TMP_ROOT%/}"
OUTPUT_DIR=""
DRY_RUN=0
PYTHON_BIN="${PYTHON_BIN:-python}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --adapter) ADAPTER="$2"; shift 2 ;;
    --adapter=*) ADAPTER="${1#*=}"; shift ;;
    --arm) ARM="$2"; shift 2 ;;
    --arm=*) ARM="${1#*=}"; shift ;;
    --seed) SEED="$2"; shift 2 ;;
    --seed=*) SEED="${1#*=}"; shift ;;
    --dataset) DATASET="$2"; shift 2 ;;
    --dataset=*) DATASET="${1#*=}"; shift ;;
    --output-dir) OUTPUT_DIR="$2"; shift 2 ;;
    --output-dir=*) OUTPUT_DIR="${1#*=}"; shift ;;
    --batch-size) BATCH_SIZE="$2"; shift 2 ;;
    --batch-size=*) BATCH_SIZE="${1#*=}"; shift ;;
    --max-new-tokens) MAX_NEW_TOKENS="$2"; shift 2 ;;
    --max-new-tokens=*) MAX_NEW_TOKENS="${1#*=}"; shift ;;
    --limit) LIMIT="$2"; shift 2 ;;
    --limit=*) LIMIT="${1#*=}"; shift ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help) sed -n '2,11p' "$0"; exit 0 ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
done

if ! [[ "$SEED" =~ ^[0-9]+$ ]] || (( SEED > 4294967295 )); then
  echo "--seed must be an integer between 0 and 4294967295" >&2
  exit 2
fi
if ! [[ "$BATCH_SIZE" =~ ^[0-9]+$ ]] || (( BATCH_SIZE < 1 )); then
  echo "--batch-size must be a positive integer" >&2
  exit 2
fi
if ! [[ "$MAX_NEW_TOKENS" =~ ^[0-9]+$ ]] || (( MAX_NEW_TOKENS < 1 )); then
  echo "--max-new-tokens must be a positive integer" >&2
  exit 2
fi
if [[ -n "$LIMIT" ]] && { ! [[ "$LIMIT" =~ ^[0-9]+$ ]] || (( LIMIT < 1 )); }; then
  echo "--limit must be a positive integer" >&2
  exit 2
fi
if [[ -n "$DATASET" && ! -f "$DATASET" ]]; then
  echo "missing frozen eval set: $DATASET" >&2
  exit 2
fi
if [[ "$ARM" == "auto" ]]; then
  if [[ -n "$ADAPTER" ]]; then ARM="adapter"; else ARM="base"; fi
fi
case "$ARM" in
  base)
    if [[ -n "$ADAPTER" ]] && [[ ! -d "$ADAPTER" ]]; then
      echo "template source is not a directory: $ADAPTER" >&2; exit 2
    fi ;;
  adapter|both)
    if [[ -z "$ADAPTER" ]]; then echo "--adapter is required with --arm $ARM" >&2; exit 2; fi
    if [[ ! -f "$ADAPTER/adapter_config.json" ]]; then echo "adapter not found: $ADAPTER" >&2; exit 2; fi ;;
  *) echo "--arm must be base, adapter or both" >&2; exit 2 ;;
esac
if [[ -z "$OUTPUT_DIR" ]]; then
  OUTPUT_DIR="$TMP_ROOT/ft-gemma-ledger-eval-$ARM"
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
if [[ -z "$DATASET" ]]; then
  scratch=$(mktemp -d)
  trap 'rm -r -- "$scratch"' EXIT
  PYTHON_BIN="$PYTHON_BIN" bash "$LEDGER/bootstrap_data.sh" "$scratch" >&2
  DATASET="$scratch/test.jsonl"
fi
DATASET="$(cd "$(dirname "$DATASET")" && pwd)/$(basename "$DATASET")"

export HF_HUB_DISABLE_IMPLICIT_TOKEN=1
export HF_HUB_DISABLE_TELEMETRY=1
export TOKENIZERS_PARALLELISM=false
unset HF_TOKEN HUGGING_FACE_HUB_TOKEN

evaluate=(
  "$PYTHON_BIN" -m competition.ledger_qa.evaluate
  --dataset "$DATASET"
  --output "$OUTPUT_DIR"
  --arm "$ARM"
  --seed "$SEED"
  --batch-size "$BATCH_SIZE"
  --max-new-tokens "$MAX_NEW_TOKENS"
)
if [[ -n "$ADAPTER" ]]; then
  evaluate+=(--adapter "$ADAPTER")
fi
if [[ -n "$LIMIT" ]]; then
  evaluate+=(--limit "$LIMIT")
fi

if [[ "$DRY_RUN" -eq 1 ]]; then
  printf 'ARM=%s\n' "$ARM"
  printf 'DATASET=%s\n' "$DATASET"
  printf 'OUTPUT_DIR=%s\n' "$OUTPUT_DIR"
  printf 'SEED=%s\n' "$SEED"
  printf 'HF_HUB_DISABLE_IMPLICIT_TOKEN=%s\n' "$HF_HUB_DISABLE_IMPLICIT_TOKEN"
  printf '%q ' "${evaluate[@]}"; printf '\n'
  exit 0
fi

mkdir -p "$OUTPUT_DIR"
(cd "$ROOT" && "${evaluate[@]}")
