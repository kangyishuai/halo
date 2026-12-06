#!/usr/bin/env bash
# Score the base gpt-oss-20b model or a LoRA adapter on the frozen scope-QA test set.
#
# Usage: bash competition/scope_qa/eval.sh [--base MODEL] [--base-revision REV]
#            [--adapter PATH_OR_HUB_ID] [--seed N] [--output-dir DIR] [--dataset FILE]
#            [--batch-size N] [--temperature T] [--top-p P] [--limit N] [--dry-run]
# With no --dataset the pinned test split is rebuilt by load_data.py outside the repository.
# The run is anonymous: implicit HuggingFace tokens and telemetry are disabled.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
SCOPE="$ROOT/competition/scope_qa"
DATASET=""
DATASET_PROVIDED=0
TEMPLATE="$SCOPE/gpt-oss-harmony-2030-01-01.jinja"
BASE_MODEL="openai/gpt-oss-20b"
BASE_REVISION="6cee5e81ee83917806bbde320786a8fb61efebee"
ADAPTER=""
SEED=0
BATCH_SIZE=8
TEMPERATURE=1.0
TOP_P=1.0
MAX_NEW_TOKENS=512
LIMIT=""
TMP_ROOT="${TMPDIR:-/tmp}"
TMP_ROOT="${TMP_ROOT%/}"
OUTPUT_DIR="${OUTPUT_DIR:-$TMP_ROOT/ft-gpt-oss-scope-eval}"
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
    --dataset) DATASET="$2"; DATASET_PROVIDED=1; shift 2 ;;
    --dataset=*) DATASET="${1#*=}"; DATASET_PROVIDED=1; shift ;;
    --batch-size) BATCH_SIZE="$2"; shift 2 ;;
    --batch-size=*) BATCH_SIZE="${1#*=}"; shift ;;
    --temperature) TEMPERATURE="$2"; shift 2 ;;
    --temperature=*) TEMPERATURE="${1#*=}"; shift ;;
    --top-p) TOP_P="$2"; shift 2 ;;
    --top-p=*) TOP_P="${1#*=}"; shift ;;
    --max-new-tokens) MAX_NEW_TOKENS="$2"; shift 2 ;;
    --max-new-tokens=*) MAX_NEW_TOKENS="${1#*=}"; shift ;;
    --limit) LIMIT="$2"; shift 2 ;;
    --limit=*) LIMIT="${1#*=}"; shift ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help) sed -n '2,9p' "$0"; exit 0 ;;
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
if [[ ! -f "$TEMPLATE" ]]; then
  echo "missing pinned template: $TEMPLATE" >&2
  exit 2
fi

# Every run writes outside the repository tree.
absolute_output="$OUTPUT_DIR"
if [[ "$absolute_output" != /* ]]; then
  absolute_output="$PWD/$absolute_output"
fi
case "$absolute_output" in
  "$ROOT"|"$ROOT"/*) echo "output must be outside the repository tree: $OUTPUT_DIR" >&2; exit 2 ;;
esac

if [[ -z "$DATASET" ]]; then
  DATASET="$OUTPUT_DIR/data/test.jsonl"
fi
if [[ "$DATASET_PROVIDED" -eq 1 && ! -f "$DATASET" ]]; then
  echo "missing eval set: $DATASET" >&2
  exit 2
fi

export HF_HUB_DISABLE_IMPLICIT_TOKEN=1
export HF_HUB_DISABLE_TELEMETRY=1
export TOKENIZERS_PARALLELISM=false
unset HF_TOKEN HUGGING_FACE_HUB_TOKEN

evaluate=(
  "$PYTHON_BIN" "$SCOPE/evaluate_gptoss.py"
  --dataset "$DATASET"
  --out "$OUTPUT_DIR/predictions.jsonl"
  --summary "$OUTPUT_DIR/summary.json"
  --model "$BASE_MODEL"
  --revision "$BASE_REVISION"
  --adapter "$ADAPTER"
  --template "$TEMPLATE"
  --attn-implementation eager
  --reasoning-effort low
  --seed "$SEED"
  --temperature "$TEMPERATURE"
  --top-p "$TOP_P"
  --max-new-tokens "$MAX_NEW_TOKENS"
  --batch-size "$BATCH_SIZE"
)
if [[ -n "$LIMIT" ]]; then
  evaluate+=(--limit "$LIMIT")
fi

if [[ "$DRY_RUN" -eq 1 ]]; then
  printf 'DATASET=%s\n' "$DATASET"
  printf 'TEMPLATE=%s\n' "$TEMPLATE"
  printf 'HF_HUB_DISABLE_IMPLICIT_TOKEN=%s\n' "$HF_HUB_DISABLE_IMPLICIT_TOKEN"
  printf 'LOAD_TEST: '
  printf '%q ' "$PYTHON_BIN" "$SCOPE/load_data.py" --source=gptoss_test "--output=$DATASET"
  printf '\nEVALUATE: '
  printf '%q ' "${evaluate[@]}"; printf '\n'
  exit 0
fi

if [[ ! -f "$DATASET" ]]; then
  mkdir -p "$(dirname "$DATASET")"
  "$PYTHON_BIN" "$SCOPE/load_data.py" --source=gptoss_test "--output=$DATASET"
fi
if [[ ! -f "$DATASET" ]]; then
  echo "missing eval set: $DATASET" >&2
  exit 2
fi

mkdir -p "$OUTPUT_DIR"
"${evaluate[@]}"
