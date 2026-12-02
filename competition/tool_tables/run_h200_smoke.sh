#!/usr/bin/env bash
# One H200, two LoRA steps, then the official-transformers base/adapter comparison on the same eight test rows.
# Run from anywhere: bash competition/tool_tables/run_h200_smoke.sh
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export PYTHONPATH="$REPO_ROOT/competition${PYTHONPATH:+:$PYTHONPATH}"

LIMIT="${LIMIT:-8}"
OUT_DIR="${OUT_DIR:-/tmp/tool-tables-inkling2-smoke}"
TRAIN_DIR="${TRAIN_DIR:-$REPO_ROOT/checkpoints/tool-tables-inkling2-smoke}"
ADAPTER="$TRAIN_DIR/checkpoint-2"

if [[ -e "$TRAIN_DIR" ]]; then
  echo "training output $TRAIN_DIR already exists; remove it or set TRAIN_DIR to a fresh directory" >&2
  exit 1
fi
mkdir -p "$OUT_DIR"

echo "== two-step LoRA SFT =="
python3 scripts/training/sft.py competition/tool_tables/sft_smoke.yaml --output_dir="$TRAIN_DIR"

if [[ ! -d "$ADAPTER" ]]; then
  echo "expected the two-step adapter at $ADAPTER; the training run did not save it" >&2
  exit 1
fi

echo "== base, free-call tool loop =="
python3 competition/tool_tables/cuda_compare.py run \
  --trace free \
  --limit "$LIMIT" \
  --output "$OUT_DIR/base.jsonl" \
  --summary "$OUT_DIR/base.summary.json"

echo "== adapter, free-call tool loop =="
python3 competition/tool_tables/cuda_compare.py run \
  --trace free \
  --limit "$LIMIT" \
  --adapter "$ADAPTER" \
  --output "$OUT_DIR/adapter.jsonl" \
  --summary "$OUT_DIR/adapter.summary.json"

echo "== base versus adapter =="
python3 competition/tool_tables/cuda_compare.py report \
  --base-summary "$OUT_DIR/base.summary.json" \
  --adapter-summary "$OUT_DIR/adapter.summary.json" \
  --output "$OUT_DIR/comparison.json"

echo "evidence: $OUT_DIR"
