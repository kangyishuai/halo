#!/usr/bin/env bash
set -euo pipefail

here=$(cd "$(dirname "$0")" && pwd)
dest=$1
python_bin=${PYTHON:-python}
"$python_bin" "$here/coldchain.py" --out "$dest"
"$python_bin" "$here/independent_splits.py" --legacy-dir "$dest" --out "$dest/independent"
"$python_bin" - "$dest" <<'PY'
from hashlib import sha256
from pathlib import Path
import sys

root = Path(sys.argv[1])
expected = {
    'train.jsonl': '4d635eded6dd2b1b2bf7f95f0af85014ceb43e25c5cc69cdd81584b4e087b64b',
    'independent/dev.jsonl': '6bd067a3a9152b9fddab5c25df8b836d65a987ac6c5d0fcb911e89f0fc09ff8c',
    'independent/test.jsonl': '57992a3e6ae4aabea5b0bfdc2614d1bc29bbe90b71751db617be7fa324682915',
}
for name, digest in expected.items():
    if sha256((root / name).read_bytes()).hexdigest() != digest:
        raise SystemExit(f'Unexpected data digest for {name}')
(root / 'independent/test.jsonl').rename(root / 'independent-test.jsonl')
PY
