"""Shared paths and digests for the frozen FT-INKLING-FULL-01 plan.

The kit digest covers every regular file under ``competition/tool_tables`` except Python caches, hashed in sorted
relative-path order as ``path NUL file-sha256-bytes LF``. A change to a kit file, a config or a frozen data row
changes the digest and stops the preflight before any GPU work.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
TOOL_TABLES = ROOT / "competition" / "tool_tables"
EXPERIMENT = ROOT / "competition" / "ft-inkling-full-01"
DATA = EXPERIMENT / "data"
PREREG = EXPERIMENT / "preregister.json"
PANEL = DATA / "dev-panel.jsonl"
EVIDENCE = EXPERIMENT / "evidence"
EXCLUDED_SUFFIXES = (".pyc", ".pyo")
EXCLUDED_NAMES = (".DS_Store",)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def canonical_line(row: Mapping[str, Any]) -> str:
    return json.dumps(dict(row), sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def kit_files() -> list[Path]:
    files = []
    for path in TOOL_TABLES.rglob("*"):
        if not path.is_file():
            continue
        if "__pycache__" in path.parts or path.name in EXCLUDED_NAMES or path.suffix in EXCLUDED_SUFFIXES:
            continue
        files.append(path)
    return sorted(files, key=lambda path: path.relative_to(TOOL_TABLES).as_posix())


def kit_digest() -> str:
    digest = hashlib.sha256()
    for path in kit_files():
        relative = path.relative_to(TOOL_TABLES).as_posix()
        digest.update(relative.encode("utf-8"))
        digest.update(b"\0")
        digest.update(bytes.fromhex(sha256_file(path)))
        digest.update(b"\n")
    return digest.hexdigest()


def data_digests() -> dict[str, str]:
    """The SHA-256 of every file the frozen data manifest names, keyed by its manifest path."""
    manifest = json.loads((TOOL_TABLES / "data" / "manifest.json").read_text(encoding="utf-8"))
    files = manifest.get("files")
    if not isinstance(files, Mapping):
        raise ValueError("the data manifest carries no files mapping")
    return {
        str(relative): sha256_file(TOOL_TABLES / "data" / str(relative))
        for relative in sorted(files)
    }


def load_prereg() -> dict[str, Any]:
    return json.loads(PREREG.read_text(encoding="utf-8"))


def require(condition: bool, message: str, errors: list[str]) -> None:
    if not condition:
        errors.append(message)


def compare_sequence(actual: Sequence[Any], expected: Sequence[Any], label: str, errors: list[str]) -> None:
    require(list(actual) == list(expected), f"{label}: {list(actual)!r} != {list(expected)!r}", errors)
