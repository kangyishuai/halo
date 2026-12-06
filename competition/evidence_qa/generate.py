"""Generate the deterministic train/dev/test evidence-QA splits and their contract.

Run from the repository root:

    python competition/evidence_qa/generate.py --out-dir /tmp/evidence_qa

The generator fails closed: a label, prompt, counterfactual, isolation or baseline
check that does not hold stops it before it writes a dataset. ``--check`` compares a
fresh generation byte for byte with an existing output directory.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import corpus
import score


def sha256(data: bytes) -> str:
    """Return the lowercase SHA-256 of bytes."""
    return hashlib.sha256(data).hexdigest()


def render_jsonl(rows: list[dict]) -> bytes:
    """Render rows in canonical JSONL form."""
    return "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows).encode("utf-8")


def render_json(value: dict) -> bytes:
    """Render a JSON artifact in canonical form."""
    return (json.dumps(value, indent=2, sort_keys=True) + "\n").encode("utf-8")


def split_stats(rows: list[dict]) -> dict:
    """Summarize one split for the contract."""
    statuses = Counter(row["label"]["status"] for row in rows)
    return {
        "rows": len(rows),
        "pairs": len(rows) // 2,
        "answerable": statuses.get("answer", 0),
        "insufficient": statuses.get("insufficient", 0),
        "families": sorted({row["family"] for row in rows}),
        "sha256": sha256(render_jsonl(rows)),
    }


def build_contract(
    rows_by_split: dict[str, list[dict]],
    seed: int,
    audit_bytes: bytes,
    baselines_bytes: bytes,
) -> dict:
    """Build the minimal public data contract for the generated corpus."""
    return {
        "schema_version": 1,
        "name": "halo-evidence-qa",
        "version": "1.0.0",
        "license": "Apache-2.0",
        "synthetic": True,
        "personal_data": False,
        "seed": seed,
        "split_seeds": {split: corpus.split_seed(split, seed) for split in corpus.SPLIT_FAMILIES},
        "families": {split: list(families) for split, families in corpus.SPLIT_FAMILIES.items()},
        "splits": {split: split_stats(rows) for split, rows in rows_by_split.items()},
        "sft": {
            "format": "Halo SFT chat JSONL",
            "conversation_field": "messages",
            "train_on_completions_only": True,
            "assistant_message_template": "<|im_start|>assistant\n",
            "train_file": "train.jsonl",
            "dev_file": "dev.jsonl",
            "test_file": "test.jsonl",
            "note": "fit train.jsonl only; dev selects checkpoints and test is scored once",
        },
        "answer_contract": {
            "citations": "CITE: <comma-separated record ids, or NONE>",
            "value": "ANSWER: <integer, or INSUFFICIENT>",
            "insufficient_requires": "CITE: NONE",
            "citations_are_sets": True,
        },
        "isolation": {
            "rule": "each record-structure family appears in exactly one split",
            "families": {family: split for split, families in corpus.SPLIT_FAMILIES.items() for family in families},
            "record_id_prefixes": {family.name: family.prefix for family in corpus.FAMILIES},
        },
        "audit": {"sha256": sha256(audit_bytes), "ok": True},
        "baselines": {"sha256": sha256(baselines_bytes)},
        "generator": "competition/evidence_qa/generate.py",
        "auditor": "competition/evidence_qa/audit.py",
        "scorer": "competition/evidence_qa/score.py",
        "python": "3.12",
    }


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
        families = len(corpus.SPLIT_FAMILIES[split])
        if count < 2 * families or count % (2 * families):
            raise SystemExit(f"--{split} must be a positive multiple of {2 * families}")

    rows_by_split = {split: corpus.generate_split(split, count, args.seed) for split, count in counts.items()}
    audit = corpus.audit_rows(rows_by_split)
    baselines = score.gaming_check(rows_by_split["test"])
    audit_bytes = render_json(audit)
    baselines_bytes = render_json(baselines)
    contract = build_contract(rows_by_split, args.seed, audit_bytes, baselines_bytes)
    contract_bytes = render_json(contract)
    oracle = [
        {"id": row["id"], "response": corpus.target_from_label(corpus.label_from_dict(row["label"]))}
        for row in rows_by_split["test"]
    ]
    files = {
        "train.jsonl": render_jsonl(rows_by_split["train"]),
        "dev.jsonl": render_jsonl(rows_by_split["dev"]),
        "test.jsonl": render_jsonl(rows_by_split["test"]),
        "test.oracle.jsonl": render_jsonl(oracle),
        "audit.json": audit_bytes,
        "baselines.json": baselines_bytes,
        "contract.json": contract_bytes,
    }
    failures = []
    if not audit["ok"]:
        failures.extend(audit["errors"][:20])
    if not baselines["pass"]:
        failures.extend(name for name, ok in baselines["checks"].items() if not ok)
    if failures:
        raise SystemExit("generation failed closed: " + "; ".join(failures))

    if args.check:
        mismatches = []
        for name, expected in files.items():
            path = args.out_dir / name
            if not path.is_file():
                mismatches.append(f"missing {name}")
            elif path.read_bytes() != expected:
                mismatches.append(f"differs {name}")
        if mismatches:
            raise SystemExit("output is not reproducible: " + "; ".join(mismatches))
        sys.stdout.write(
            json.dumps({"check": True, "out_dir": str(args.out_dir), "files": len(files)}, sort_keys=True) + "\n"
        )
        return

    args.out_dir.mkdir(parents=True, exist_ok=True)
    for name, data in files.items():
        (args.out_dir / name).write_bytes(data)
    summary = {
        "out_dir": str(args.out_dir),
        "seed": args.seed,
        "rows": {split: len(rows) for split, rows in rows_by_split.items()},
        "audit_checks": len(audit["checks"]),
        "audit_ok": audit["ok"],
        "gaming_check": baselines["pass"],
        "baseline_joint_exact": {name: metrics["joint_exact"] for name, metrics in baselines["scores"].items()},
    }
    sys.stdout.write(json.dumps(summary, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
