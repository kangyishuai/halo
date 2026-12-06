#!/usr/bin/env bash
set -euo pipefail

here=$(cd "$(dirname "$0")" && pwd)
python_bin=${PYTHON_BIN:-python}
"$python_bin" "$here/dataset.py" "$1"
"$python_bin" - "$1" "$here/PROVENANCE.json" <<'PY'
from hashlib import sha256
import json
from pathlib import Path
import sys

root = Path(sys.argv[1])
datasets = json.loads(Path(sys.argv[2]).read_text())['datasets']
for split, pinned in datasets.items():
    raw = (root / f'{split}.jsonl').read_bytes()
    if len(raw.splitlines()) != pinned['rows'] or sha256(raw).hexdigest() != pinned['sha256']:
        raise SystemExit(f'Unexpected data in the {split} split')
PY
