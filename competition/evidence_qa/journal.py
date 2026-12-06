"""Append-only progress journal for a base/adapter evidence-QA evaluation.

It pins the split bytes and row order, the model revision, the adapter bytes, the decoding
settings and the chat template. A batch file is written once and never rewritten, so a
resume extends only a contiguous, identity-matching prefix.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any, NamedTuple

SCHEMA = 1
ARMS = ("base", "adapter")
BATCH_NAME = re.compile(r"^batch-(\d{6})-(\d{6})\.jsonl$")
TEMPLATE_PATH = "identity.template.chat_template_sha256"


class JournalError(RuntimeError):
    """A resume request cannot be met without mixing or overwriting raw predictions."""


class ArmProgress(NamedTuple):
    """The verified rows of one arm and whether its complete marker is present."""

    rows: list[dict]
    complete: bool


def canonical_json(value: Any) -> str:
    """Serialize a value the same way on every run."""
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def digest_value(value: Any) -> str:
    """Return the SHA-256 of a value's canonical JSON."""
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def sha256_file(path: Path) -> str:
    """Return the lowercase SHA-256 of a file's bytes."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def adapter_digest(adapter_dir: Path) -> dict:
    """Pin every regular file under the adapter directory by relative path and SHA-256."""
    adapter_dir = adapter_dir.resolve()
    files = {}
    for path in sorted(adapter_dir.rglob("*")):
        if path.is_file() and "__pycache__" not in path.parts:
            files[path.relative_to(adapter_dir).as_posix()] = sha256_file(path)
    if not files:
        raise JournalError(f"{adapter_dir} holds no files to pin; pass the saved PEFT adapter directory")
    return {"sha256": digest_value(files), "files": files}


def template_digest(tokenizer: Any) -> str:
    """Pin the tokenizer's chat template, which decides the rendered prompt."""
    template = getattr(tokenizer, "chat_template", None)
    if template is None:
        raise JournalError(
            "the tokenizer has no chat_template, so the journal cannot pin the prompt template; "
            "refusing to start a resumable evaluation"
        )
    return digest_value(template)


def row_order_digest(row_ids: Iterable[str]) -> str:
    """Pin the exact sample order of the scored rows."""
    return digest_value(list(row_ids))


def first_difference(
    left: Any,
    right: Any,
    path: str = "identity",
    ignore: Sequence[str] = (),
) -> str | None:
    """Return the dotted path of the first value that differs, or None."""
    if path in ignore:
        return None
    if isinstance(left, Mapping) and isinstance(right, Mapping):
        for key in sorted(set(left) | set(right)):
            child = f"{path}.{key}"
            if key not in left or key not in right:
                return child
            difference = first_difference(left[key], right[key], child, ignore)
            if difference:
                return difference
        return None
    if isinstance(left, list) and isinstance(right, list):
        if len(left) != len(right):
            return f"{path} (length {len(left)} != {len(right)})"
        for index, (left_value, right_value) in enumerate(zip(left, right, strict=True)):
            difference = first_difference(left_value, right_value, f"{path}[{index}]", ignore)
            if difference:
                return difference
        return None
    return None if left == right else path


def read_json(path: Path) -> Any:
    """Read a JSON file, naming it when the bytes are not JSON."""
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise JournalError(f"{path} is not JSON ({error.msg}); the journal is corrupt") from error


def read_jsonl(path: Path) -> list[dict]:
    """Read a JSONL file, naming the line that is not JSON."""
    rows = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError as error:
            raise JournalError(f"{path}:{number} is not JSON ({error.msg}); the batch is corrupt") from error
    return rows


def _write_text_once(path: Path, text: str) -> None:
    """Create a text file, or accept it only when its bytes already match."""
    if path.exists():
        if path.read_text(encoding="utf-8") != text:
            raise JournalError(f"refusing to overwrite {path}; a resume never rewrites raw predictions")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        handle.write(text)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def write_json_once(path: Path, value: Any) -> None:
    """Write deterministic JSON once, or verify that the existing file matches."""
    _write_text_once(path, json.dumps(value, indent=2, sort_keys=True) + "\n")


def write_jsonl_once(path: Path, rows: Sequence[Mapping]) -> None:
    """Write deterministic JSONL once, or verify that the existing file matches."""
    text = "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows)
    _write_text_once(path, text)


class EvaluationJournal:
    """The identity file and immutable per-arm batches under one output directory."""

    def __init__(self, root: Path):
        self.root = Path(root)
        self._identity: dict | None = None
        self._identity_sha256: str | None = None

    @property
    def identity_path(self) -> Path:
        """The one file that names the evaluation this journal belongs to."""
        return self.root / "identity.json"

    @property
    def exists(self) -> bool:
        """Whether this output directory already holds a journal."""
        return self.identity_path.is_file()

    @property
    def has_payload(self) -> bool:
        """Whether the resume directory holds files other than an unfinished identity write."""
        unfinished_identity = self.root / ".identity.json.tmp"
        return self.root.is_dir() and any(
            path.is_file() and path != unfinished_identity for path in self.root.rglob("*")
        )

    @property
    def identity(self) -> dict:
        """The pinned identity of the open journal."""
        if self._identity is None:
            raise JournalError(f"the journal at {self.root} is not open")
        return self._identity

    @property
    def identity_sha256(self) -> str:
        """The digest of the pinned identity."""
        if self._identity_sha256 is None:
            raise JournalError(f"the journal at {self.root} is not open")
        return self._identity_sha256

    @property
    def row_ids(self) -> list[str]:
        """The exact sample order the journal pins."""
        return list(self.identity["data"]["row_ids"])

    def open(self, identity: Mapping, *, resume: bool) -> None:
        """Create a journal, or verify an existing one before any model loads."""
        if self.exists:
            if not resume:
                raise JournalError(
                    f"a resume journal already exists at {self.root}; pass --resume to continue it, "
                    "or choose a fresh --output"
                )
            self.verify_identity(identity)
            return
        if resume:
            if self.has_payload:
                raise JournalError(
                    f"{self.root} holds files but no identity.json; the journal is incomplete. "
                    "Start a fresh --output; raw predictions are never adopted without their identity"
                )
            raise JournalError(
                f"no resume journal at {self.root}; the previous run saved no batches. "
                "Start a fresh --output with --save-every"
            )
        if self.has_payload:
            raise JournalError(
                f"{self.root} holds files but no identity.json; the journal is incomplete. "
                "Start a fresh --output; raw predictions are never adopted without their identity"
            )
        self._identity = dict(identity)
        self._identity_sha256 = digest_value(identity)
        write_json_once(self.identity_path, {**identity, "identity_sha256": self._identity_sha256})

    def verify_identity(self, identity: Mapping, *, ignore: Sequence[str] = ()) -> None:
        """Refuse a journal pinned to another data, model, adapter, decode or template."""
        payload = read_json(self.identity_path)
        stored_sha256 = payload.pop("identity_sha256", None)
        if payload.get("schema") != SCHEMA:
            raise JournalError(f"the journal at {self.root} has schema {payload.get('schema')!r}, not {SCHEMA}")
        if digest_value(payload) != stored_sha256:
            raise JournalError(f"the journal at {self.root} is corrupt: its identity digest does not match its bytes")
        difference = first_difference(identity, payload, ignore=ignore)
        if difference is not None:
            raise JournalError(
                f"the resume journal at {self.root} pins a different evaluation: {difference} changed. "
                "Start a fresh --output; raw predictions are never overwritten"
            )
        self._identity = payload
        self._identity_sha256 = stored_sha256

    def load_arm(self, arm: str, row_ids: Sequence[str]) -> ArmProgress:
        """Read and verify one arm's contiguous batches and complete marker."""
        if arm not in ARMS:
            raise JournalError(f"{arm!r} is not one of {ARMS}")
        if list(row_ids) != self.row_ids:
            raise JournalError("the requested rows do not match the journal's sample order")
        arm_dir = self.root / arm
        rows: list[dict] = []
        if arm_dir.is_dir():
            for path in sorted(arm_dir.iterdir()):
                if not path.name.startswith("batch-"):
                    continue
                match = BATCH_NAME.fullmatch(path.name)
                if match is None:
                    raise JournalError(f"{path} is not a batch file name; the journal is corrupt")
                start, end = int(match.group(1)), int(match.group(2))
                if start != len(rows):
                    raise JournalError(
                        f"batch {path.name} starts at row {start} but the journal has a contiguous prefix of "
                        f"{len(rows)}; a batch is missing or overlapping. Start a fresh --output"
                    )
                if end <= start or end > len(self.row_ids):
                    raise JournalError(f"batch {path.name} covers rows {start}..{end} outside 0..{len(self.row_ids)}")
                batch = read_jsonl(path)
                if len(batch) != end - start:
                    raise JournalError(
                        f"batch {path.name} declares {end - start} rows but holds {len(batch)}; "
                        "it is truncated or corrupt. Start a fresh --output"
                    )
                for offset, row in enumerate(batch):
                    expected = self.row_ids[start + offset]
                    if row.get("id") != expected:
                        raise JournalError(
                            f"batch {path.name} row {offset} holds id {row.get('id')!r}, expected {expected!r}; "
                            "the sample order changed"
                        )
                    if row.get("arm") != arm:
                        raise JournalError(
                            f"batch {path.name} holds arm {row.get('arm')!r}, not {arm!r}; "
                            "refusing to mix the base and adapter arms"
                        )
                    if not isinstance(row.get("prompt_sha256"), str) or not row["prompt_sha256"]:
                        raise JournalError(f"batch {path.name} row {offset} has no encoded-prompt digest")
                rows.extend(batch)
        return ArmProgress(rows, self._verify_complete(arm, rows))

    def _batch_end(self, arm: str) -> int:
        """The end of the contiguous batch-name chain, without reading batch rows."""
        end = 0
        arm_dir = self.root / arm
        if not arm_dir.is_dir():
            return end
        for path in sorted(arm_dir.iterdir()):
            if not path.name.startswith("batch-"):
                continue
            match = BATCH_NAME.fullmatch(path.name)
            if match is None:
                raise JournalError(f"{path} is not a batch file name; the journal is corrupt")
            start, next_end = int(match.group(1)), int(match.group(2))
            if start != end:
                raise JournalError(
                    f"batch {path.name} starts at row {start} but the batch names end at {end}; "
                    "a batch is missing or overlapping"
                )
            end = next_end
        return end

    def write_batch(self, arm: str, start: int, rows: Sequence[Mapping]) -> None:
        """Write one immutable batch; an identical existing batch is accepted, a different one is refused."""
        if arm not in ARMS:
            raise JournalError(f"{arm!r} is not one of {ARMS}")
        if not rows:
            raise JournalError("an empty batch cannot be written")
        end = start + len(rows)
        if start < 0 or end > len(self.row_ids):
            raise JournalError(f"batch rows {start}..{end} are outside 0..{len(self.row_ids)}")
        for offset, row in enumerate(rows):
            expected = self.row_ids[start + offset]
            if row.get("id") != expected:
                raise JournalError(f"batch row {offset} holds id {row.get('id')!r}, expected {expected!r}")
            if row.get("arm") != arm:
                raise JournalError(f"batch row {offset} holds arm {row.get('arm')!r}, not {arm!r}")
        path = self.root / arm / f"batch-{start:06d}-{end:06d}.jsonl"
        if not path.exists():
            journal_end = self._batch_end(arm)
            if start != journal_end:
                raise JournalError(
                    f"batch rows {start}..{end} do not extend the journal, which ends at {journal_end}; "
                    "a gap or overlap would make the next resume ambiguous"
                )
        write_jsonl_once(path, rows)

    def mark_complete(self, arm: str, predictions: Sequence[Mapping]) -> None:
        """Record that every row was journaled and its final prediction file was written."""
        if len(predictions) != len(self.row_ids):
            raise JournalError(f"the {arm} complete marker needs {len(self.row_ids)} rows, not {len(predictions)}")
        journal_end = self._batch_end(arm)
        if journal_end != len(self.row_ids):
            raise JournalError(
                f"the {arm} batches end at row {journal_end}, not {len(self.row_ids)}; "
                "refusing a complete marker without every batch"
            )
        write_json_once(
            self.root / arm / "complete.json",
            {
                "schema": SCHEMA,
                "arm": arm,
                "identity_sha256": self.identity_sha256,
                "rows": len(predictions),
                "predictions_sha256": digest_value(list(predictions)),
            },
        )

    def _verify_complete(self, arm: str, rows: Sequence[Mapping]) -> bool:
        path = self.root / arm / "complete.json"
        if not path.is_file():
            return False
        payload = read_json(path)
        if payload.get("schema") != SCHEMA:
            raise JournalError(f"{path} has schema {payload.get('schema')!r}, not {SCHEMA}")
        if payload.get("identity_sha256") != self.identity_sha256:
            raise JournalError(f"{path} belongs to another identity; refusing to resume")
        if payload.get("arm") != arm:
            raise JournalError(f"{path} names arm {payload.get('arm')!r}, not {arm!r}")
        if payload.get("rows") != len(self.row_ids):
            raise JournalError(f"{path} covers {payload.get('rows')!r} rows, not {len(self.row_ids)}")
        if len(rows) != len(self.row_ids):
            raise JournalError(f"{path} is complete but only {len(rows)} of {len(self.row_ids)} batches are present")
        if payload.get("predictions_sha256") != digest_value(list(rows)):
            raise JournalError(f"{path} does not match the batch predictions; refusing to resume")
        return True
