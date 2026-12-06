#!/usr/bin/env bash
# Generate the fixed corpus, train one checkpoint, and reproduce the three paired evaluations.
# Set OUT to a new output directory outside the checkout. --train-only and --dry-run are supported.
set -euo pipefail

cd "$(dirname "$0")/../.."
here=competition/glimmer_archive
python="${PYTHON:-python}"
out="${OUT:-/tmp/glimmer-archive-pipeline-$$}"
out=$("$python" -c 'from pathlib import Path; import sys; print(Path(sys.argv[1]).resolve())' "$out")
case "$out" in
  "$PWD"|"$PWD"/*) echo "Set OUT outside the checkout" >&2; exit 2 ;;
esac
dry=0
train_only=0
for option in "$@"; do
  case "$option" in
    --dry-run) dry=1 ;;
    --train-only) train_only=1 ;;
    *) echo "Unknown option: $option" >&2; exit 2 ;;
  esac
done
if [[ "$dry" == 0 && -e "$out" ]]; then
  echo "Set OUT to a new directory: $out" >&2
  exit 1
fi

run() {
  printf '%q ' "$@"
  printf '\n'
  [[ "$dry" == 1 ]] || "$@"
}

export GLIMMER_DATA_DIR="$out/data"
run bash "$here/bootstrap_data.sh" "$GLIMMER_DATA_DIR"
recipe="$out/recipe.yaml"
run "$python" "$here/bind_recipe.py" "$here/sft-glimmer-archive-60.yaml" "$GLIMMER_DATA_DIR/train.jsonl" "$recipe"
run env -u HF_TOKEN -u HUGGING_FACE_HUB_TOKEN -u HUGGINGFACEHUB_API_TOKEN \
  HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_DISABLE_TELEMETRY=1 \
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  "$python" scripts/training/sft.py "$recipe" --output_dir="$out/train" --report_to=none
if [[ "$train_only" == 1 ]]; then
  exit
fi
for seed in 42 43 44; do
  run bash "$here/eval_entry.sh" --output "$out/base-seed-$seed.jsonl" --seed "$seed"
  run bash "$here/eval_entry.sh" --output "$out/adapter-seed-$seed.jsonl" --seed "$seed" \
    --adapter "$out/train/checkpoint-60"
  run "$python" "$here/score.py" compare --gold "$GLIMMER_DATA_DIR/test.jsonl" \
    --base "$out/base-seed-$seed.jsonl" --adapter "$out/adapter-seed-$seed.jsonl" \
    --output "$out/comparison-seed-$seed.json"
done
