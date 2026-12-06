"""Build disjoint development and test scenes for the cold-chain task."""

import argparse
import json
import re
import sys
from hashlib import sha256
from itertools import combinations
from pathlib import Path

import coldchain

DATA = Path(__file__).resolve().parent / "data"
TABLE_LINE = re.compile(r"^(\d{4}-\d{2}-\d{2}) \| (-?\d+)$")
SPLITS = {"dev": 24, "test": 96}


def read_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def scenario(row):
    """Identify a table scene independently of names, selection, question and table order."""
    user = next(message["content"] for message in row["messages"] if message["role"] == "user")
    tables = []
    cells = []
    for line in [*user.splitlines(), ""]:
        if match := TABLE_LINE.fullmatch(line):
            cells.append(match.groups())
        elif cells:
            tables.append(tuple(sorted(cells)))
            cells = []
    if len(tables) < 3:
        raise ValueError(f"Cannot identify table scene for {row['id']}")
    return tuple(sorted(tables))


def build_rows(split, pairs):
    # Domain-separated seeds avoid the overlapping seed-plus-offset ranges of adjacent integer seeds.
    seed = int.from_bytes(sha256(f"halo-ft-mistral-independent-v2/2026-12-04/{split}".encode()).digest()[:8], "big")
    rows = coldchain.build_split(split, pairs, seed=seed)
    for row in rows:
        row["id"] = f"v2-{row['id']}"
        row["pair_id"] = f"v2-{row['pair_id']}"
    if len(rows) != pairs * 2 or len({scenario(row) for row in rows}) != pairs:
        raise ValueError(f"Expected {pairs} distinct pairs in {split}")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--legacy-dir", type=Path, default=DATA)
    parser.add_argument(
        "--reference", action="append", type=Path, default=[], help="Additional scene files to exclude"
    )
    args = parser.parse_args()
    legacy = [args.legacy_dir / f"{role}.jsonl" for role in ("train", "dev", "test")]
    protected = {scenario(row) for path in [*legacy, *args.reference] for row in read_rows(path)}
    panels = {split: build_rows(split, count) for split, count in SPLITS.items()}
    keys = {split: {scenario(row) for row in rows} for split, rows in panels.items()}
    for split, scenes in keys.items():
        if scenes & protected:
            raise ValueError(f"New {split} scenarios overlap existing data")
    for left, right in combinations(keys.values(), 2):
        if left & right:
            raise ValueError("New development and test scenarios overlap")

    args.out.mkdir()
    report = {}
    for split, rows in panels.items():
        path = args.out / f"{split}.jsonl"
        coldchain.write_rows(path, rows)
        report[split] = {
            "rows": len(rows),
            "scenarios": len(keys[split]),
            "sha256": sha256(path.read_bytes()).hexdigest(),
        }
    sys.stdout.write(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
