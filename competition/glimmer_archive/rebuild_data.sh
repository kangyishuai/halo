#!/usr/bin/env bash
# Regenerate and verify the committed split digests without writing into the repository.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd -P)
scratch=$(mktemp -d)
trap 'rm -r -- "$scratch"' EXIT
data=${1:-"$scratch/data"}
bash "$here/bootstrap_data.sh" "$data"
"${PYTHON:-python}" "$here/generate.py" --out-dir "$data" --check
