#!/usr/bin/env bash
# Recreate the fixed corpus outside Git, then reject any change to its published split commitments.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd -P)
verify=0
if [[ "${1:-}" == --verify ]]; then
  verify=1
  shift
fi
destination=${1:?provide a data directory}
python="${PYTHON:-python}"
if [[ "$verify" == 0 ]]; then
  if [[ -e "$destination" ]]; then
    echo "Data destination already exists: $destination" >&2
    exit 1
  fi
  "$python" "$here/generate.py" --out-dir "$destination" >&2
fi
"$python" - "$destination" <<'PY'
from hashlib import sha256
from pathlib import Path
import sys

data = Path(sys.argv[1])
expected = {
    "train.jsonl": "f58589678350fa02a36c2ee2e69d0e271370e6eeda5176496a96937e8417197b",
    "dev.jsonl": "a391f31202b8c3116e9e52b170f108092f8124b74a70e733f2afe65e62a271c4",
    "test.jsonl": "48b9d81d36b2abdc6ed0bcfbef0a8ee8a76954f065af6845fe99dac883944d72",
}
for name, digest in expected.items():
    if sha256((data / name).read_bytes()).hexdigest() != digest:
        raise SystemExit(f"Unexpected corpus digest for {name}")
PY
