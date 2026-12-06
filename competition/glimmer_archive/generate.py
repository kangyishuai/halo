"""Generate the deterministic archive splits, audit them and write the public contract.

Run from the repository root:

    python competition/glimmer_archive/generate.py --out-dir competition/glimmer_archive/data

The generator fails closed: it audits every label and pair, checks split isolation and shortcut
ceilings, and only then writes the files. ``--check`` compares a fresh generation byte for byte with
an existing directory.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path

import audit
import corpus
import score
from protocol import (
    ANSWER_FORMAT,
    MODEL,
    REFUSAL,
    REVISION,
    SYSTEM_PROMPT,
    TEMPLATE_PATH,
    format_target,
    template_sha256,
)

SPLIT_NAMES = ("train", "dev", "test")
SPLIT_OFFSETS = {"train": 0, "dev": 1, "test": 2}
FIXTURE_NAMES = (
    "oracle",
    "always_insufficient",
    "cite_all_zero",
    "first_document_zero",
    "malformed",
    "thinking_only",
    "final_without_marker",
)


def sha256_bytes(data: bytes) -> str:
    """Return the lowercase SHA-256 of bytes."""
    return hashlib.sha256(data).hexdigest()


def render_jsonl(rows: Sequence[dict]) -> bytes:
    """Render rows in canonical JSONL form."""
    return "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows).encode("utf-8")


def render_json(value: Mapping) -> bytes:
    """Render a JSON artifact in canonical form."""
    return (json.dumps(value, indent=2, sort_keys=True) + "\n").encode("utf-8")


def _wire(answer: str) -> str:
    """Wrap a two-line answer in the template's final-answer segment."""
    return f" to=user<|message|>{answer}<|eot|>"


def _thinking_only(answer: str) -> str:
    """Put the answer only in the reasoning segment and leave the final segment empty."""
    return f" to=self<|message|>{answer}<|eom|><|start|>assistant to=user<|message|><|eot|>"


def build_fixtures(rows: Sequence[dict]) -> dict[str, bytes]:
    """Build the fixed prediction fixtures for the test split."""
    fixtures: dict[str, list[dict]] = {name: [] for name in FIXTURE_NAMES}
    for row in rows:
        row_id = row["id"]
        target = format_target(row["label"])
        ids = [document["id"] for document in row["documents"]]
        fixtures["oracle"].append(
            {
                "id": row_id,
                "completion": (
                    f" to=self<|message|>evidence<|eom|><|start|>assistant to=user<|message|>{target}<|eot|>"
                ),
            }
        )
        fixtures["always_insufficient"].append({"id": row_id, "completion": _wire(f"CITE: NONE\nANSWER: {REFUSAL}")})
        fixtures["cite_all_zero"].append({"id": row_id, "completion": _wire(f"CITE: {', '.join(ids)}\nANSWER: 0")})
        fixtures["first_document_zero"].append({"id": row_id, "completion": _wire(f"CITE: {ids[0]}\nANSWER: 0")})
        fixtures["malformed"].append({"id": row_id, "completion": _wire("The archive is ambiguous.")})
        fixtures["thinking_only"].append({"id": row_id, "completion": _thinking_only(target)})
        fixtures["final_without_marker"].append({"id": row_id, "completion": _wire(target)})
    return {name: render_jsonl(rows) for name, rows in fixtures.items()}


def split_stats(rows: Sequence[dict], rendered: bytes) -> dict:
    """Summarize one split for the contract."""
    answerable = sum(row["label"]["status"] == "answerable" for row in rows)
    return {
        "rows": len(rows),
        "pairs": len({row["pair_id"] for row in rows}),
        "answerable": answerable,
        "insufficient": len(rows) - answerable,
        "answerable_rate": answerable / len(rows) if rows else None,
        "families": sorted({row["family"] for row in rows}),
        "sha256": sha256_bytes(rendered),
    }


def build_contract(
    rows_by_split: Mapping[str, Sequence[dict]],
    splits: Mapping[str, bytes],
    fixtures: Mapping[str, bytes],
    audit_bytes: bytes,
    baselines_bytes: bytes,
    seed: int,
) -> dict:
    """Build the public data contract."""
    return {
        "schema_version": 1,
        "name": "halo-glimmer-archive",
        "version": "1.0.0",
        "license": "Apache-2.0",
        "synthetic": True,
        "personal_data": False,
        "seed": seed,
        "split_seeds": {split: seed + SPLIT_OFFSETS[split] for split in SPLIT_NAMES},
        "families": {split: list(corpus.SPLIT_FAMILIES[split]) for split in SPLIT_NAMES},
        "splits": {split: split_stats(rows_by_split[split], splits[split]) for split in SPLIT_NAMES},
        "sft": {
            "format": "Halo SFT chat JSONL",
            "conversation_field": "messages",
            "train_on_completions_only": True,
            "assistant_message_template": "<|start|>assistant",
            "chat_template": TEMPLATE_PATH,
            "force_chat_template": True,
            "reasoning_field": "reasoning_content",
            "train_file": "train.jsonl",
            "dev_file": "dev.jsonl",
            "test_file": "test.jsonl",
            "max_length": 2048,
            "note": "fit train.jsonl only; dev selects checkpoints and test is scored once",
        },
        "answer_contract": {
            "citations": "CITE: <comma-separated document ids, or NONE>",
            "value": "ANSWER: <integer or YYYY-MM-DD, or INSUFFICIENT>",
            "insufficient_requires": "CITE: NONE",
            "citations_are_sets": True,
            "system_prompt": SYSTEM_PROMPT,
            "answer_format": ANSWER_FORMAT,
        },
        "isolation": {
            "rule": (
                "each document family appears in exactly one split; document ids, bodies, questions and "
                "entity/item/unit pools are disjoint across splits"
            ),
            "families": {family: split for split, families in corpus.SPLIT_FAMILIES.items() for family in families},
        },
        "model": {"hub_id": MODEL, "revision": REVISION},
        "template": {"path": TEMPLATE_PATH, "sha256": template_sha256()},
        "fixtures": {name: sha256_bytes(data) for name, data in fixtures.items()},
        "audit": {"sha256": sha256_bytes(audit_bytes), "ok": True},
        "baselines": {"sha256": sha256_bytes(baselines_bytes)},
        "generator": "competition/glimmer_archive/generate.py",
        "auditor": "competition/glimmer_archive/audit.py",
        "scorer": "competition/glimmer_archive/score.py",
        "evaluator": "competition/glimmer_archive/evaluate.py",
        "python": "3.12",
    }


def _write(path: Path, data: bytes) -> None:
    """Write bytes, creating the parent directory."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


def _compare(path: Path, data: bytes) -> bool:
    """Whether a path holds exactly the given bytes."""
    return path.exists() and path.read_bytes() == data


def parse_args() -> argparse.Namespace:
    """Parse the generator CLI."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--train", type=int, default=480)
    parser.add_argument("--dev", type=int, default=96)
    parser.add_argument("--test", type=int, default=192)
    parser.add_argument("--seed", type=int, default=corpus.DEFAULT_SEED)
    parser.add_argument("--check", action="store_true", help="compare with an existing output directory")
    return parser.parse_args()


def main() -> None:
    """Generate, audit and write the corpus, or verify an existing one."""
    args = parse_args()
    counts = {"train": args.train, "dev": args.dev, "test": args.test}
    for split, count in counts.items():
        if count < 2 or count % 2:
            raise SystemExit(f"--{split} must be an even number of rows")
    rows_by_split = {
        split: corpus.build_rows(split, count, seed=args.seed + SPLIT_OFFSETS[split])
        for split, count in counts.items()
    }
    audit_report = audit.audit_corpus(rows_by_split)
    if not audit_report["ok"]:
        sys.stderr.write(json.dumps(audit_report, indent=2, sort_keys=True) + "\n")
        raise SystemExit("audit failed; no dataset written")
    audit_bytes = render_json(audit_report)
    baselines = {
        "seed": args.seed,
        "splits": {split: score.baselines(rows_by_split[split]) for split in SPLIT_NAMES},
    }
    baselines_bytes = render_json(baselines)
    splits = {split: render_jsonl(rows_by_split[split]) for split in SPLIT_NAMES}
    fixtures = build_fixtures(rows_by_split["test"])
    contract = build_contract(rows_by_split, splits, fixtures, audit_bytes, baselines_bytes, args.seed)
    contract_bytes = render_json(contract)
    outputs = {
        "train.jsonl": splits["train"],
        "dev.jsonl": splits["dev"],
        "test.jsonl": splits["test"],
        "audit.json": audit_bytes,
        "baselines.json": baselines_bytes,
        "contract.json": contract_bytes,
    }
    outputs.update({f"fixtures/{name}.jsonl": data for name, data in fixtures.items()})
    if args.check:
        stale = [name for name, data in outputs.items() if not _compare(args.out_dir / name, data)]
        if stale:
            sys.stderr.write("stale files: " + ", ".join(stale) + "\n")
            raise SystemExit(1)
        sys.stdout.write("ok: generated files match\n")
        return
    for name, data in outputs.items():
        _write(args.out_dir / name, data)
    metrics = audit_report["baselines"]["always_insufficient"]
    sys.stdout.write(
        json.dumps(
            {
                "rows": {split: len(rows_by_split[split]) for split in SPLIT_NAMES},
                "audit_ok": audit_report["ok"],
                "answerable_rate": audit_report["splits"]["test"]["answerable_rate"],
                "always_insufficient_joint": metrics["joint_exact"],
                "test_sha256": contract["splits"]["test"]["sha256"],
            },
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
