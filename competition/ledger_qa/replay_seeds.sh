#!/usr/bin/env bash
# Re-evaluate the saved Gemma adapter, with the original held-out decode protocol.
set -euo pipefail

mode=${1:?choose plan or run}
adapter=$(cd "${2:?give the released model or existing checkpoint-60 directory}" && pwd -P)
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)
root=$(cd "$here/../.." && pwd -P)
python=${PYTHON_BIN:-python3}
seeds=(42 43 44)
scratch=$(mktemp -d)
trap 'rm -r -- "$scratch"' EXIT
PYTHON_BIN="$python" bash "$here/bootstrap_data.sh" "$scratch" >&2
fixture="$scratch/test.jsonl"

"$python" - "$fixture" "$adapter" <<'PY'
from hashlib import file_digest
from pathlib import Path
import sys

fixture, adapter = map(Path, sys.argv[1:])
expected = {
    fixture: "a4ff235885d6e6dc01bb879fec69f1cc374a2052a61bf4a06131103c24ed8783",
    adapter / "adapter_config.json": "1f2f925a2e61ec93f79be174e81ba9b43f3748adaf82a97360c6a1a010396ff9",
    adapter / "adapter_model.safetensors": "9832849f4cc48c35d70823a4f514ce41b5f92dc785dcfafa01e69b6a4d281706",
}
for file, digest in expected.items():
    with file.open("rb") as stream:
        if file_digest(stream, "sha256").hexdigest() != digest:
            raise SystemExit(f"Unexpected digest for {file.name}")
if len(fixture.read_bytes().splitlines()) != 192:
    raise SystemExit("Expected the original 192-question holdout")
PY

dry=()
case "$mode" in
  plan) dry=(--dry-run) ;;
  run)
    gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader)
    [[ "$gpu" != *$'\n'* && ( "$gpu" == "NVIDIA H100" || "$gpu" == "NVIDIA H100 "* ) ]] || {
      echo "Expected one H100 to match the original comparison" >&2
      exit 2
    }
    ;;
  *) echo "Expected plan or run" >&2; exit 2 ;;
esac

output=$("$python" -c 'from pathlib import Path; import sys; print(Path(sys.argv[1]).resolve())' "${3:?give a fresh output directory}")
case "$output/" in "$root/"*) echo "Write results outside the checkout" >&2; exit 2 ;; esac
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_DISABLE_TELEMETRY=1 PYTHON_BIN="$python"
unset HF_TOKEN HUGGINGFACEHUB_API_TOKEN HUGGING_FACE_HUB_TOKEN

if [[ "$mode" == "run" ]]; then
  mkdir "$output"
  printf '%s\n' "$gpu" > "$output/hardware.txt"
fi
for seed in "${seeds[@]}"; do
  run="$output/seed-$seed"
  if [[ "$mode" == "run" ]]; then mkdir "$run"; fi
  for arm in base adapter; do
    command=(bash "$here/eval.sh" --adapter "$adapter" --arm "$arm" --seed "$seed"
      --dataset "$fixture" --output-dir "$run/$arm" --batch-size 8 --max-new-tokens 64)
    if [[ "$mode" == "plan" ]]; then
      "${command[@]}" "${dry[@]}"
    else
      timeout --kill-after=15s "${GEMMA_ARM_SECONDS:-420}" "${command[@]}" 2>&1 | tee "$run/$arm.log"
    fi
  done
  if [[ "$mode" == "run" ]]; then
    "$python" "$here/report.py" --base "$run/base/report.json" --adapter "$run/adapter/report.json" \
      --out "$run/comparison.json" | tee "$run/report.txt"
  fi
done
