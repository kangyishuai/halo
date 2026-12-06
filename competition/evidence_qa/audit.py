"""Audit an existing evidence-QA directory with the deterministic corpus rules.

This entry reads the published JSONL rows and the contract; it never regenerates the
data. It recomputes every label, checks every counterfactual edit, verifies the
family split, and compares the split hashes with the contract.

    python competition/evidence_qa/audit.py --data-dir /tmp/evidence_qa
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import corpus


def sha256(data: bytes) -> str:
    """Return the lowercase SHA-256 of bytes."""
    return hashlib.sha256(data).hexdigest()


def load_jsonl(path: Path) -> list[dict]:
    """Read JSONL rows."""
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def contract_errors(data_dir: Path, rows_by_split: dict[str, list[dict]], audit: dict) -> list[str]:
    """Check the stored contract against the rows and the recomputed audit."""
    path = data_dir / "contract.json"
    if not path.is_file():
        return ["contract.json is missing"]
    contract = json.loads(path.read_text(encoding="utf-8"))
    errors = []
    for split, rows in rows_by_split.items():
        expected = contract.get("splits", {}).get(split, {})
        if expected.get("rows") != len(rows):
            errors.append(f"{split} row count differs from contract")
        if expected.get("sha256") != sha256((data_dir / f"{split}.jsonl").read_bytes()):
            errors.append(f"{split} file hash differs from contract")
        if expected.get("families") != sorted({row["family"] for row in rows}):
            errors.append(f"{split} family list differs from contract")
    expected_audit = contract.get("audit", {}).get("sha256")
    recomputed = sha256((json.dumps(audit, indent=2, sort_keys=True) + "\n").encode("utf-8"))
    if expected_audit != recomputed:
        errors.append("audit hash differs from contract")
    return errors


def main() -> None:
    """Load, audit and report; exit non-zero on any failed check."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    rows_by_split = {split: load_jsonl(args.data_dir / f"{split}.jsonl") for split in corpus.SPLIT_FAMILIES}
    audit = corpus.audit_rows(rows_by_split)
    errors = list(audit["errors"]) + contract_errors(args.data_dir, rows_by_split, audit)
    report = {
        "ok": not errors,
        "errors": errors,
        "contract_errors": errors[len(audit["errors"]) :],
        "audit": audit,
    }
    text = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if args.output:
        args.output.write_text(text, encoding="utf-8")
    else:
        sys.stdout.write(text)
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
