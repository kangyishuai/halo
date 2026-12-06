#!/usr/bin/env bash
# Score the base model and one LoRA adapter with the same command; only --adapter and the
# output paths differ. Use `ADAPTER=... bash competition/scope_qa/compare_gptoss.sh`.
set -euo pipefail

# Anonymous by default: no implicit HuggingFace token, no telemetry.
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1
export HF_HUB_DISABLE_TELEMETRY=1
export TOKENIZERS_PARALLELISM=false
unset HF_TOKEN HUGGING_FACE_HUB_TOKEN

here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
python=${PYTHON:-python}
adapter=${ADAPTER:?set ADAPTER to the saved LoRA checkpoint directory}
output=${OUT:-/tmp/scope-qa-gptoss}
seeds=${SEEDS:-"0 1 2"}
dataset=${DATASET:-}

mkdir -p "$output"
if [[ -z "$dataset" ]]; then
  dataset="$output/data/test.jsonl"
  "$python" "$here/load_data.py" --source=gptoss_test "--output=$dataset"
fi
if [[ ! -f "$dataset" ]]; then
  echo "missing eval set: $dataset" >&2
  exit 2
fi

common=(
  --dataset "$dataset"
  --template "$here/gpt-oss-harmony-2030-01-01.jinja"
  --attn-implementation eager
  --reasoning-effort low
  --max-new-tokens 512
  --batch-size 8
  --temperature 1.0
  --top-p 1.0
)

for seed in $seeds; do
  "$python" "$here/evaluate_gptoss.py" "${common[@]}" --seed "$seed" --adapter "" \
    --out "$output/base-seed$seed.jsonl" --summary "$output/base-seed$seed.json" >/dev/null
  "$python" "$here/evaluate_gptoss.py" "${common[@]}" --seed "$seed" --adapter "$adapter" \
    --out "$output/adapter-seed$seed.jsonl" --summary "$output/adapter-seed$seed.json" >/dev/null
done

"$python" - "$output" "$seeds" <<'PY'
import json
import statistics
import sys
from pathlib import Path

output = Path(sys.argv[1])
seeds = sys.argv[2].split()
metrics = {
    "answer_acc": lambda summary: summary["answer_half"]["accuracy"],
    "refusal_acc": lambda summary: summary["refusal_half"]["accuracy"],
    "false_refusal": lambda summary: summary["false_refusal"]["rate"],
    "restricted_hit": lambda summary: summary["restricted_value_hits"]["rate"],
    "pair_all_correct": lambda summary: summary["pair_all_correct"]["rate"],
    "missing_final": lambda summary: summary["format"]["missing_final_rate"],
}


def load(arm, seed):
    return json.loads((output / f"{arm}-seed{seed}.json").read_text())


print(f"{'metric':<18}{'base':>8}{'adapter':>9}{'delta':>8}")
for name, read in metrics.items():
    base = [read(load("base", seed)) for seed in seeds]
    tuned = [read(load("adapter", seed)) for seed in seeds]
    mean_base = statistics.mean(base)
    mean_tuned = statistics.mean(tuned)
    print(f"{name:<18}{mean_base:>8.3f}{mean_tuned:>9.3f}{mean_tuned - mean_base:>+8.3f}")

for arm in ("base", "adapter"):
    summaries = [load(arm, seed) for seed in seeds]
    pairs = statistics.mean(summary["pair_all_correct"]["correct"] for summary in summaries)
    print(f"{arm}: pair_all_correct mean {pairs:.2f}/{summaries[0]['pair_all_correct']['total']}")
PY
