#!/usr/bin/env bash
# Run the archive's CPU contracts in a new scratch directory.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd -P)
scratch=$(mktemp -d)
trap 'rm -r -- "$scratch"' EXIT
export GLIMMER_DATA_DIR="$scratch/data"
export PYTHONDONTWRITEBYTECODE=1
bash "$here/rebuild_data.sh" "$GLIMMER_DATA_DIR"
"${PYTHON:-python}" "$here/test_glimmer_archive.py" -v
