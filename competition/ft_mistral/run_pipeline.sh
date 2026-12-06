#!/usr/bin/env bash
# Train the 60-step cold-chain adapter, then score the base model and the adapter on the frozen test split.
# Run from anywhere: bash competition/ft_mistral/run_pipeline.sh [--out DIR] [--train-only] [--dry-run]
# One H100; retraining and evaluating the two arms. Outputs stay outside the repository tree.
set -euo pipefail

cd "$(dirname "$0")/../.."
here=competition/ft_mistral
python_bin=${PYTHON:-python}
out=${OUT:-/tmp/ft-mistral-pipeline}
dry=0
train_only=0
while [ $# -gt 0 ]; do
  case "$1" in
    --out) out=$2; shift ;;
    --dry-run) dry=1 ;;
    --train-only) train_only=1 ;;
    -h|--help) sed -n '2,/^[^#]/s/^# \{0,1\}//p' "$0"; exit 0 ;;
    *) echo "Unknown option: $1 (try --help)" >&2; exit 2 ;;
  esac
  shift
done

test -f "$here/recipe_60.yaml"
scratch=$(mktemp -d)
trap 'rm -r -- "$scratch"' EXIT
export FT_MISTRAL_DATA="$scratch/data"
ckpt="$out/checkpoints/checkpoint-60"
show() { printf '+ '; printf '%q ' "$@"; printf '\n'; }
run() { show "$@"; [ "$dry" -eq 1 ] || "$@"; }

run bash "$here/bootstrap_data.sh" "$FT_MISTRAL_DATA"
if [[ "$dry" -eq 0 ]]; then
  mkdir -p "$out/eval"
fi
run env -u HF_TOKEN -u HUGGING_FACE_HUB_TOKEN \
  HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_DISABLE_TELEMETRY=1 \
  PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}" \
  "$python_bin" scripts/training/sft.py "$here/recipe_60.yaml" \
  --dataset="$FT_MISTRAL_DATA/train.jsonl" --output_dir="$out/checkpoints"
if [ "$dry" -eq 0 ] && [ ! -f "$ckpt/adapter_config.json" ]; then
  echo "training did not save an adapter at $ckpt" >&2
  exit 1
fi
if [[ "$train_only" -eq 1 ]]; then exit 0; fi
template="$ckpt/chat_template.jinja"
run bash "$here/eval_entry.sh" --output "$out/eval/base.jsonl" --template-file "$template"
run bash "$here/eval_entry.sh" --output "$out/eval/adapter.jsonl" --adapter "$ckpt" --template-file "$template"
if [ "$dry" -eq 1 ]; then
  show "$python_bin" "$here/score.py" compare "$out/eval/base.jsonl" "$out/eval/adapter.jsonl"
  show "$python_bin" "$here/verify.py" --data-dir "$FT_MISTRAL_DATA" \
    --eval-data "$FT_MISTRAL_DATA/independent-test.jsonl" --no-manifest \
    --comparison "$out/eval/comparison.json" --out "$out/eval/verify.json"
  exit 0
fi
"$python_bin" "$here/score.py" compare "$out/eval/base.jsonl" "$out/eval/adapter.jsonl" > "$out/eval/comparison.json"
"$python_bin" "$here/verify.py" --data-dir "$FT_MISTRAL_DATA" \
  --eval-data "$FT_MISTRAL_DATA/independent-test.jsonl" --no-manifest \
  --comparison "$out/eval/comparison.json" --out "$out/eval/verify.json"
echo "comparison: $out/eval/comparison.json"
