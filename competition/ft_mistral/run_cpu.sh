#!/usr/bin/env bash
# Regenerate the frozen splits, audit them, run the CPU fixtures and lint the artifact.
# Run from anywhere as: bash competition/ft_mistral/run_cpu.sh
# Set RUFF to a ruff binary when ruff is not on PATH.
set -euo pipefail

cd "$(dirname "$0")/../.."
here=competition/ft_mistral
out="$here/evidence"
mkdir -p "$out"
scratch=$(mktemp -d)
trap 'rm -r -- "$scratch"' EXIT
data="$scratch/data"

PYTHON=python3 bash "$here/bootstrap_data.sh" "$data" | tee "$out/generate.log"
python3 "$here/audit.py" "$data" --require-pairs --require-negatives \
  --max-shortcut-accuracy 0.6 > "$out/audit.json"
python3 "$here/test_cpu.py" -v > "$out/test.log" 2>&1
if ! python3 "$here/verify.py" --data-dir "$data" --eval-data "$data/independent-test.jsonl" \
    --out "$out/verify.json" > "$out/verify.log" 2>&1; then
  cat "$out/verify.log" >&2
  exit 1
fi
mkdir -p "${TMPDIR:-/tmp}/ft-mistral-pycache"
PYTHONPYCACHEPREFIX="${TMPDIR:-/tmp}/ft-mistral-pycache" python3 -m compileall -q "$here" > "$out/compile.log" 2>&1

ruff_bin="${RUFF:-ruff}"
{
  "$ruff_bin" --version
  "$ruff_bin" check "$here"
  "$ruff_bin" format --check "$here"
} > "$out/lint.log" 2>&1

python3 - "$out/audit.json" <<'PY'
import json
import sys

report = json.load(open(sys.argv[1], encoding="utf-8"))
verify = json.load(open("competition/ft_mistral/evidence/verify.json", encoding="utf-8"))
lines = [f"audit ok={report['ok']}", f"verify ok={verify['ok']} problems={len(verify['problems'])}"]
for split, summary in sorted(report["splits"].items()):
    lines.append(
        f"{split}: rows={summary['rows']} pairs={summary['pairs']} oracle={summary['oracle_accuracy']:.3f} "
        f"shortcut={summary['max_shortcut_accuracy']:.3f} errors={summary['error_count']} "
        f"pair_errors={summary['pair_error_count']} sha256={summary['sha256']}"
    )
cross = report["cross_split"]
lines.append(
    f"cross: tables={len(cross['table_name_overlap'])} fields={len(cross['field_name_overlap'])} "
    f"bodies={cross['shared_bodies']} prompts={cross['shared_prompts']} "
    f"near_duplicates={cross['near_duplicate_pairs']} max_jaccard={cross['max_13gram_jaccard']}"
)
open("competition/ft_mistral/evidence/summary.txt", "w", encoding="utf-8").write("\n".join(lines) + "\n")
sys.stdout.write("\n".join(lines) + "\n")
PY
