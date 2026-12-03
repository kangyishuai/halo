#!/usr/bin/env bash
# FT-INKLING-FULL-01 CPU-first runbook. The default command runs no GPU. GPU subcommands refuse unless
# FT_INKLING_EXECUTE=1 is set in the environment; see `bash run.sh print`.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
EXP="$ROOT/competition/ft-inkling-full-01"
TOOLS="$EXP/tools"
PANEL="$EXP/data/dev-panel.jsonl"
OUT="${FT_OUT:-/tmp/ft-inkling-full-01}"
TRAIN_DIR="${FT_TRAIN_DIR:-$OUT/train}"
ADAPTER="$TRAIN_DIR/checkpoint-60"
export PYTHONPATH="$ROOT/competition:$TOOLS${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

usage() {
  cat <<'EOF'
Usage: bash run.sh <command>

  selftest   CPU only: preflight, existing audit and existing unit fixtures (default)
  print      print the GPU commands and exit; starts nothing
  panel      rebuild the frozen dev panel in memory and check it byte for byte
  base       guarded GPU: run only the unchanged base on the 24-row dev panel
  train      guarded GPU: 60-step LoRA SFT, writes the adapter at checkpoint-60
  eval       guarded GPU: base and adapter free-call comparison on the 24-row panel
  report     CPU: join the two summaries
  ledger     CPU: card-hour ledger and stop-loss decision
  a800       guarded GPU: A800 inference pre-screen on one panel row

GPU subcommands need FT_INKLING_EXECUTE=1. They use one H200 (or one A800 for `a800`) and write under FT_OUT,
default /tmp/ft-inkling-full-01. Nothing downloads: the pinned checkpoint and tokenizer must be cached first.
EOF
}

require_execute() {
  local expected_gpu="$1" gpu
  if [[ "${FT_INKLING_EXECUTE:-0}" != "1" ]]; then
    cat >&2 <<'EOF'
Refusing to start a GPU job: set FT_INKLING_EXECUTE=1 after the CPU preflight and the cache check.
This script never starts a GPU on its own. Print the commands with: bash run.sh print
EOF
    exit 64
  fi
  if [[ "$CUDA_VISIBLE_DEVICES" == *,* ]]; then
    echo "This plan is one card; CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES names more than one" >&2
    exit 64
  fi
  if ! command -v nvidia-smi >/dev/null 2>&1; then
    echo "nvidia-smi is not on PATH; the GPU contract cannot be checked" >&2
    exit 64
  fi
  gpu=$(nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-gpu=name --format=csv,noheader)
  if [[ "$gpu" == *$'\n'* || "$gpu" != *"$expected_gpu"* ]]; then
    echo "Expected one selected $expected_gpu; observed: $gpu" >&2
    exit 64
  fi
  if ! command -v timeout >/dev/null 2>&1; then
    echo "GNU timeout is required for the GPU task's wall-clock limit" >&2
    exit 64
  fi
  mkdir -p "$OUT" "$EXP/evidence"
}

ensure_panel() {
  if [[ ! -f "$PANEL" ]]; then
    python3 "$TOOLS/build_panel.py" --write >/dev/null
  fi
}

preflight_guard() {
  ensure_panel
  if ! python3 "$TOOLS/preflight.py" --check >/dev/null; then
    echo "preflight failed; no GPU job starts" >&2
    exit 1
  fi
}

seconds_between() {
  local start="$1" end="$2"
  echo $((end - start))
}

start_sampler() {
  local target="$1"
  nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-gpu=memory.used,memory.total --format=csv,noheader,nounits -l 1 > "$target" 2>/dev/null &
}

stop_sampler() {
  local pid="$1"
  if [[ -n "$pid" ]]; then
    kill "$pid" 2>/dev/null || true
    wait "$pid" 2>/dev/null || true
  fi
}

peak_from_samples() {
  local source="$1" target="$2"
  if [[ -s "$source" ]]; then
    awk -F',' 'BEGIN { max = 0 } { gsub(/ /, "", $1); if ($1 + 0 > max) max = $1 + 0 } END { printf "%.3f\n", max / 1024 }' "$source" > "$target"
  fi
}

cmd_selftest() {
  mkdir -p "$EXP/evidence"
  ensure_panel
  python3 "$TOOLS/preflight.py" --check --json-out "$EXP/evidence/cpu-preflight.json"
  python3 "$TOOLS/build_panel.py" --check > "$EXP/evidence/cpu-panel.json"
  python3 "$TOOLS/a800_gate.py" > "$EXP/evidence/cpu-a800-plan.json"
  PYTHONPATH="$ROOT/competition:$TOOLS${PYTHONPATH:+:$PYTHONPATH}" \
    python3 -m tool_tables.audit --data "$ROOT/competition/tool_tables/data" > "$EXP/evidence/cpu-audit.json"
  PYTHONPATH="$ROOT/competition:$TOOLS${PYTHONPATH:+:$PYTHONPATH}" \
    python3 -m unittest tool_tables.test_mock_tools tool_tables.test_compare -v > "$EXP/evidence/cpu-unittest.txt" 2>&1
  PYTHONPATH="$ROOT/competition:$TOOLS${PYTHONPATH:+:$PYTHONPATH}" \
    python3 -m unittest test_ledger -v > "$EXP/evidence/cpu-ledger-unittest.txt" 2>&1
  echo "CPU selftest passed; evidence is under $EXP/evidence"
}

cmd_print() {
  cat <<EOF
# CPU, no GPU
bash run.sh selftest

# Base-only 24-row dev screen, one H200 (guarded; use a new FT_OUT)
FT_INKLING_EXECUTE=1 CUDA_VISIBLE_DEVICES=0 bash run.sh base

# 60-step LoRA SFT, one H200 (guarded)
FT_INKLING_EXECUTE=1 CUDA_VISIBLE_DEVICES=0 bash run.sh train

# 24-row dev panel, base then adapter, free-call loop (guarded)
FT_INKLING_EXECUTE=1 CUDA_VISIBLE_DEVICES=0 bash run.sh eval

# CPU join and ledger
bash run.sh report
bash run.sh ledger

# A800 BF16 inference pre-screen, one row (guarded; A800 80GB class only)
FT_INKLING_EXECUTE=1 CUDA_VISIBLE_DEVICES=0 bash run.sh a800

# Equivalent raw commands
CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \\
  python3 scripts/training/sft.py competition/tool_tables/sft.yaml \\
  --max_steps=60 --output_dir=$TRAIN_DIR --report_to=none --enable_efficiency_metrics=true
PYTHONPATH=competition python3 competition/tool_tables/cuda_compare.py run \\
  --trace free --dataset $PANEL --limit 24 --local-files-only --save-trajectories \\
  --output $OUT/base.jsonl --summary $OUT/base.summary.json
PYTHONPATH=competition python3 competition/tool_tables/cuda_compare.py run \\
  --trace free --dataset $PANEL --limit 24 --local-files-only --save-trajectories \\
  --adapter $ADAPTER --output $OUT/adapter.jsonl --summary $OUT/adapter.summary.json
PYTHONPATH=competition python3 competition/tool_tables/cuda_compare.py report \\
  --base-summary $OUT/base.summary.json --adapter-summary $OUT/adapter.summary.json \\
  --output $OUT/comparison.json
EOF
}

cmd_panel() {
  ensure_panel
  python3 "$TOOLS/build_panel.py" --check
}

cmd_train() {
  require_execute H200
  preflight_guard
  if [[ -e "$TRAIN_DIR" ]]; then
    echo "training output $TRAIN_DIR already exists; remove it or set FT_TRAIN_DIR to a fresh directory" >&2
    exit 65
  fi
  mkdir -p "$OUT" "$TRAIN_DIR"
  local start end rc sampler
  start_sampler "$OUT/gpu-used.csv"
  sampler=$!
  start="$(date +%s)"
  set +e
  timeout --kill-after=20s 2700s python3 "$ROOT/scripts/training/sft.py" "$ROOT/competition/tool_tables/sft.yaml" \
    --max_steps=60 --output_dir="$TRAIN_DIR" --report_to=none --enable_efficiency_metrics=true
  rc=$?
  set -e
  end="$(date +%s)"
  stop_sampler "$sampler"
  peak_from_samples "$OUT/gpu-used.csv" "$OUT/peak-used-gib.txt"
  python3 "$TOOLS/peak_from_log.py" --log "$TRAIN_DIR/log/run.log" --output "$OUT/peak-allocated-gib.txt"
  seconds_between "$start" "$end" > "$OUT/train.seconds"
  if [[ "$rc" -ne 0 ]]; then
    echo "training exited $rc after $((end - start)) s; no adapter is scored" >&2
    exit "$rc"
  fi
  if [[ ! -f "$ADAPTER/adapter_config.json" ]]; then
    echo "the run finished without an adapter at $ADAPTER; no adapter is scored" >&2
    exit 66
  fi
  echo "training finished in $((end - start)) s; adapter is $ADAPTER"
}

run_eval_side() {
  local side="$1" adapter_args=()
  if [[ "$side" == "adapter" ]]; then
    adapter_args=(--adapter "$ADAPTER")
  fi
  local start end rc sampler
  start_sampler "$OUT/gpu-used-$side.csv"
  sampler=$!
  start="$(date +%s)"
  rc=0
  timeout --kill-after=20s 1800s python3 "$ROOT/competition/tool_tables/cuda_compare.py" run \
    --trace free --dataset "$PANEL" --limit 24 --local-files-only --save-trajectories \
    ${adapter_args[@]+"${adapter_args[@]}"} --output "$OUT/$side.jsonl" --summary "$OUT/$side.summary.json" || rc=$?
  end="$(date +%s)"
  stop_sampler "$sampler"
  peak_from_samples "$OUT/gpu-used-$side.csv" "$OUT/peak-used-gib-$side.txt"
  seconds_between "$start" "$end" > "$OUT/$side.seconds"
  if [[ "$rc" -ne 0 ]]; then
    echo "$side evaluation exited $rc; no comparison is produced" >&2
    return "$rc"
  fi
  echo "$side evaluation finished in $((end - start)) s"
}

cmd_eval() {
  require_execute H200
  preflight_guard
  if [[ ! -f "$ADAPTER/adapter_config.json" ]]; then
    echo "adapter $ADAPTER is missing; run the training step first" >&2
    exit 66
  fi
  run_eval_side base
  run_eval_side adapter
  cmd_report
}

cmd_base() {
  require_execute H200
  preflight_guard
  if [[ -e "$OUT/base.jsonl" || -e "$OUT/base.summary.json" || -e "$OUT/base.seconds" ]]; then
    echo "Set FT_OUT to a new directory for the base-only screen" >&2
    exit 64
  fi
  run_eval_side base
}

cmd_report() {
  python3 "$ROOT/competition/tool_tables/cuda_compare.py" report \
    --base-summary "$OUT/base.summary.json" \
    --adapter-summary "$OUT/adapter.summary.json" \
    --output "$OUT/comparison.json"
}

cmd_ledger() {
  local peak_args=()
  if [[ -s "$OUT/peak-used-gib.txt" ]]; then
    peak_args+=(--peak-used-gib "$(cat "$OUT/peak-used-gib.txt")")
  fi
  if [[ -s "$OUT/peak-allocated-gib.txt" ]]; then
    peak_args+=(--peak-allocated-gib "$(cat "$OUT/peak-allocated-gib.txt")")
  fi
  python3 "$TOOLS/ledger.py" \
    --train-seconds "$(cat "$OUT/train.seconds")" \
    --base-seconds "$(cat "$OUT/base.seconds")" \
    --adapter-seconds "$(cat "$OUT/adapter.seconds")" \
    ${peak_args[@]+"${peak_args[@]}"} \
    --base-summary "$OUT/base.summary.json" \
    --adapter-summary "$OUT/adapter.summary.json" \
    --report "$OUT/comparison.json" \
    --output "$OUT/ledger.json"
}

cmd_a800() {
  require_execute A800
  preflight_guard
  python3 "$TOOLS/a800_gate.py" --execute --output "$OUT/a800-gate.json"
}

case "${1:-selftest}" in
  selftest) cmd_selftest ;;
  print) cmd_print ;;
  panel) cmd_panel ;;
  base) cmd_base ;;
  train) cmd_train ;;
  eval) cmd_eval ;;
  report) cmd_report ;;
  ledger) cmd_ledger ;;
  a800) cmd_a800 ;;
  -h|--help|help) usage ;;
  *)
    usage >&2
    exit 64
    ;;
esac
