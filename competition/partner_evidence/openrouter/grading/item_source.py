"""Locate the frozen auxiliary fixture without bundling it with the code."""

import json
from pathlib import Path

from .canonical import sha256_file

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
ITEMS_PATH = DATA_DIR / "items.jsonl"


def verified_items_path(path: Path) -> Path:
    if not path.is_file():
        raise SystemExit("Use --items with the frozen OpenRouter items.jsonl from the data package.")
    provenance = json.loads((DATA_DIR / "items.provenance.json").read_text())
    if sha256_file(path) != provenance["items_sha256"]:
        raise SystemExit("The OpenRouter items.jsonl SHA-256 does not match the frozen inputs.")
    return path
