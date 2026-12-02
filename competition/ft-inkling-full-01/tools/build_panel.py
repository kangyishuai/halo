"""Build the frozen 24-row dev panel from the existing dev split.

The panel is a deterministic subset of ``competition/tool_tables/data/sft/dev.jsonl``. It adds no row and changes
no field: the first eight dev counterfactual pairs in lexical pair-id order plus every dev recovery row. No model
output, score or test row enters the selection. ``--check`` recomputes the selection and compares it with the file.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from collections.abc import Mapping, Sequence
from typing import Any

from ft_common import PANEL, TOOL_TABLES, canonical_line, load_jsonl, sha256_file, sha256_text

DATA = TOOL_TABLES / "data" / "sft"
RECOVERY_VARIANTS = (
    "limit_zero",
    "limit_high",
    "offset_negative",
    "offset_high",
    "limit_wrong_type",
    "bad_column",
    "long_key",
)
DEV_RECOVERY_ROWS = 8


def _reference(row: Mapping[str, Any]) -> Mapping[str, Any]:
    reference = row.get("reference")
    if not isinstance(reference, Mapping):
        raise ValueError(f"row {row.get('id')!r} carries no reference mapping")
    if reference.get("split") != "dev":
        raise ValueError(f"row {row.get('id')!r} is from split {reference.get('split')!r}, not dev")
    return reference


def select(rows: Sequence[Mapping[str, Any]]) -> tuple[list[dict[str, Any]], list[str], list[str]]:
    """Return the selected rows, selected pair ids and selected recovery row ids."""
    pairs: dict[str, list[Mapping[str, Any]]] = {}
    recoveries: list[Mapping[str, Any]] = []
    for row in rows:
        reference = _reference(row)
        pair_id = reference.get("pair_id")
        if pair_id is None:
            if reference.get("kind") != "recovery":
                raise ValueError(f"row {row.get('id')!r} is neither a pair row nor a recovery row")
            recoveries.append(row)
        elif isinstance(pair_id, str):
            pairs.setdefault(pair_id, []).append(row)
        else:
            raise ValueError(f"row {row.get('id')!r} has a non-string pair id {pair_id!r}")

    if len(recoveries) != DEV_RECOVERY_ROWS:
        raise ValueError(f"dev carries {len(recoveries)} recovery rows, expected {DEV_RECOVERY_ROWS}")
    variants = Counter(str(_reference(row).get("label")) for row in recoveries)
    if set(variants) != set(RECOVERY_VARIANTS):
        raise ValueError(f"dev recovery variants are {sorted(variants)}, not the frozen seven")

    pair_ids = sorted(pairs)
    if len(pair_ids) < 8:
        raise ValueError(f"dev carries {len(pair_ids)} pairs, fewer than the eight the panel needs")
    selected_pair_ids = pair_ids[:8]
    selected: list[dict[str, Any]] = []
    for pair_id in selected_pair_ids:
        group = pairs[pair_id]
        if len(group) != 2:
            raise ValueError(f"pair {pair_id!r} holds {len(group)} rows, expected 2")
        labels = sorted(str(_reference(row).get("label")) for row in group)
        if labels != ["answer", "refuse"]:
            raise ValueError(f"pair {pair_id!r} labels are {labels}, expected answer and refuse")
        selected.extend(dict(row) for row in sorted(group, key=lambda row: str(_reference(row).get("label"))))

    selected_recovery_ids = [str(row["id"]) for row in sorted(recoveries, key=lambda row: str(row["id"]))]
    selected.extend(dict(row) for row in sorted(recoveries, key=lambda row: (str(_reference(row).get("label")), str(row["id"]))))
    return selected, selected_pair_ids, selected_recovery_ids


def composition(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    labels = Counter(str(_reference(row).get("label")) for row in rows)
    answer = [row for row in rows if _reference(row).get("label") == "answer"]
    refuse = [row for row in rows if _reference(row).get("label") == "refuse"]
    recovery = [row for row in rows if _reference(row).get("kind") == "recovery"]
    return {
        "rows": len(rows),
        "pairs": len({str(_reference(row)["pair_id"]) for row in rows if _reference(row).get("pair_id")}),
        "cross_table_arithmetic": len(answer),
        "unavailable_table": len(refuse),
        "tool_failure_recovery": len(recovery),
        "cancelled_session": 0,
        "labels": dict(sorted(labels.items())),
        "recovery_variants": dict(sorted(Counter(str(_reference(row).get("label")) for row in recovery).items())),
        "operations": dict(sorted(Counter(str(_reference(row).get("operation_kind")) for row in answer).items())),
        "families": dict(sorted(Counter(str(_reference(row).get("family")) for row in rows).items())),
    }


def build() -> tuple[list[dict[str, Any]], dict[str, Any]]:
    dev_rows = load_jsonl(DATA / "dev.jsonl")
    selected, pair_ids, recovery_ids = select(dev_rows)
    panel_rows = sorted(selected, key=lambda row: (str(_reference(row).get("pair_id") or "zzz"), str(_reference(row).get("label"))))
    text = "".join(canonical_line(row) + "\n" for row in panel_rows)
    meta = {
        "schema": 1,
        "source": {
            "dev": str(DATA / "dev.jsonl"),
            "dev_sha256": sha256_file(DATA / "dev.jsonl"),
            "train_sha256": sha256_file(DATA / "train.jsonl"),
            "test_sha256": sha256_file(DATA / "test.jsonl"),
        },
        "selection_rule": (
            "The eight dev counterfactual pairs with the lexically lowest pair_id, answer row before refuse row, "
            "then every dev recovery row sorted by label and id. No model output or test row is read."
        ),
        "pair_ids": pair_ids,
        "recovery_row_ids": recovery_ids,
        "row_ids": [str(row["id"]) for row in panel_rows],
        "composition": composition(panel_rows),
        "panel_sha256": sha256_text(text),
    }
    return panel_rows, meta


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="write the panel; fails when it already exists")
    parser.add_argument("--overwrite", action="store_true", help="replace an existing panel with the same selection")
    parser.add_argument("--check", action="store_true", help="recompute and compare with the frozen panel")
    args = parser.parse_args(argv)

    rows, meta = build()
    expected = "".join(canonical_line(row) + "\n" for row in rows)
    if args.check:
        if not PANEL.is_file():
            raise SystemExit(f"panel {PANEL} does not exist")
        actual = PANEL.read_text(encoding="utf-8")
        if actual != expected:
            raise SystemExit(f"panel {PANEL} does not match the frozen selection")
        payload = {"ok": True, "path": str(PANEL), "panel_sha256": meta["panel_sha256"], "composition": meta["composition"]}
        sys.stdout.write(json.dumps(payload, indent=2, sort_keys=True) + "\n")
        return

    if PANEL.exists() and not args.overwrite:
        raise SystemExit(f"panel {PANEL} already exists; pass --check or --overwrite")
    PANEL.parent.mkdir(parents=True, exist_ok=True)
    PANEL.write_text(expected, encoding="utf-8")
    payload = {"ok": True, "path": str(PANEL), **meta}
    sys.stdout.write(json.dumps(payload, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
