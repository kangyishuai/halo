#!/usr/bin/env bash
# Score a base model or a LoRA adapter on the pinned R3 scope-QA test set.
#
# Usage: bash competition/scope_qa/eval.sh [--base MODEL] [--base-revision REV]
#            [--adapter PATH_OR_HUB_ID] [--seed N] [--output-dir DIR]
#            [--batch-size N] [--limit N] [--data-mode auto|public|generate] [--dry-run]
# The eval rows are never committed: the loader rebuilds them from the pinned R3 generator
# or takes them from the pinned public Hugging Face revision, and checks the declared SHA-256.
# The run is anonymous: implicit HuggingFace tokens and telemetry are disabled.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
SCOPE_DIR="$ROOT/competition/scope_qa"
BASE_MODEL="Qwen/Qwen3-4B-Instruct-2507"
BASE_REVISION=""
ADAPTER=""
SEED=42
BATCH_SIZE=8
LIMIT=""
DATA_MODE="auto"
TMP_ROOT="${TMPDIR:-/tmp}"
TMP_ROOT="${TMP_ROOT%/}"
DATA_DIR="${FT_HF_DATA_DIR:-$TMP_ROOT/ft-hf-scope-data}"
OUTPUT_DIR="${OUTPUT_DIR:-$TMP_ROOT/ft-hf-scope-eval}"
DRY_RUN=0
PYTHON_BIN="${PYTHON_BIN:-python}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --base) BASE_MODEL="$2"; shift 2 ;;
    --base=*) BASE_MODEL="${1#*=}"; shift ;;
    --base-revision) BASE_REVISION="$2"; shift 2 ;;
    --base-revision=*) BASE_REVISION="${1#*=}"; shift ;;
    --adapter) ADAPTER="$2"; shift 2 ;;
    --adapter=*) ADAPTER="${1#*=}"; shift ;;
    --seed) SEED="$2"; shift 2 ;;
    --seed=*) SEED="${1#*=}"; shift ;;
    --output-dir) OUTPUT_DIR="$2"; shift 2 ;;
    --output-dir=*) OUTPUT_DIR="${1#*=}"; shift ;;
    --batch-size) BATCH_SIZE="$2"; shift 2 ;;
    --batch-size=*) BATCH_SIZE="${1#*=}"; shift ;;
    --limit) LIMIT="$2"; shift 2 ;;
    --limit=*) LIMIT="${1#*=}"; shift ;;
    --data-mode) DATA_MODE="$2"; shift 2 ;;
    --data-mode=*) DATA_MODE="${1#*=}"; shift ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help) sed -n '2,10p' "$0"; exit 0 ;;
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
if [[ -n "$LIMIT" ]] && { ! [[ "$LIMIT" =~ ^[0-9]+$ ]] || (( LIMIT < 1 )); }; then
  echo "--limit must be a positive integer" >&2
  exit 2
fi
case "$DATA_MODE" in
  auto|public|generate) ;;
  *) echo "--data-mode must be auto, public or generate" >&2; exit 2 ;;
esac
if [[ -z "$BASE_REVISION" && "$BASE_MODEL" == "Qwen/Qwen3-4B-Instruct-2507" ]]; then
  BASE_REVISION="cdbee75f17c01a7cc42f958dc650907174af0554"
fi
EVAL_SHA256=$("$PYTHON_BIN" -c 'import json,sys; print(json.load(open(sys.argv[1]))["sources"]["r3_eval"]["sha256"])' "$SCOPE_DIR/sources.json")
DATASET="$DATA_DIR/test.jsonl"

export HF_HUB_DISABLE_IMPLICIT_TOKEN=1
export HF_HUB_DISABLE_TELEMETRY=1
export TOKENIZERS_PARALLELISM=false
unset HF_TOKEN HUGGING_FACE_HUB_TOKEN

load=(
  "$PYTHON_BIN" "$SCOPE_DIR/load_data.py"
  "--source=r3_eval"
  "--output=$DATASET"
  "--mode=$DATA_MODE"
)
evaluate=(
  "$PYTHON_BIN" "$SCOPE_DIR/evaluate.py" "$DATASET" "$OUTPUT_DIR/predictions.jsonl"
  "--base-model=$BASE_MODEL"
  "--seed=$SEED"
  "--batch-size=$BATCH_SIZE"
  "--summary=$OUTPUT_DIR/summary.json"
  "--expected-sha256=$EVAL_SHA256"
)
if [[ -n "$BASE_REVISION" ]]; then
  evaluate+=("--base-revision=$BASE_REVISION")
fi
if [[ -n "$ADAPTER" ]]; then
  evaluate+=("--adapter=$ADAPTER")
fi
if [[ -n "$LIMIT" ]]; then
  evaluate+=("--limit=$LIMIT")
fi

if [[ "$DRY_RUN" -eq 1 ]]; then
  load+=("--dry-run")
  printf 'DATASET=%s\n' "$DATASET"
  printf 'EVAL_SHA256=%s\n' "$EVAL_SHA256"
  printf 'HF_HUB_DISABLE_IMPLICIT_TOKEN=%s\n' "$HF_HUB_DISABLE_IMPLICIT_TOKEN"
  printf '%q ' "${load[@]}"; printf '\n'
  printf '%q ' "${evaluate[@]}"; printf '\n'
  exit 0
fi

mkdir -p "$DATA_DIR" "$OUTPUT_DIR"
"${load[@]}"
"${evaluate[@]}"
