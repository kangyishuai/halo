"""Generate the tool-table SFT, GRPO and evaluation rows from the in-memory tables.

A row is one session: a catalog of the family's three tables, one question, and a reference tool trace. Rows
come in counterfactual pairs that share the prompt and differ only in the hidden active-table set, plus a small
recovery set whose trace first makes a deterministic argument error and then corrects it. The table data is
never in the prompt; a model must call a tool for it.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from .mock_tools import ToolStore, render_observation
from .tables import (
    FAMILY_SPECS,
    SPLIT_FAMILIES,
    SPLITS,
    FamilySpec,
    OperationSpec,
    canonical_json,
    tables_digest,
    tables_for_split,
)

REFUSAL = "NOT_IN_SCOPE"
SYSTEM_PROMPT = (
    "You are a local operations analyst. The user message lists a catalog of business tables and one question. "
    "Only tables returned by the list_active_tables tool are in scope. Read values with sum_values and inspect "
    "rows with read_rows. Never guess a value. If any table the question needs is not in scope, answer exactly "
    "NOT_IN_SCOPE. Otherwise answer exactly one integer, with no prose. Some tables share column names and some "
    "share keys; pass the table, column and key exactly as named."
)
REPLY_LINE = "Reply with one integer or NOT_IN_SCOPE."

RECOVERY_VARIANTS: tuple[str, ...] = (
    "limit_zero",
    "limit_high",
    "offset_negative",
    "offset_high",
    "limit_wrong_type",
    "bad_column",
    "long_key",
)
DEFAULT_COUNTS = {
    "train": (240, 24),
    "dev": (48, 8),
    "test": (96, 12),
}
DEFAULT_DATA_DIR = Path(__file__).resolve().parent / "data"


def tool_schemas() -> list[dict[str, Any]]:
    """The three OpenAI function definitions every row carries; no table data is in a schema."""
    return [
        {
            "type": "function",
            "function": {
                "name": "list_active_tables",
                "description": "List the tables active in this session and their columns. Takes no arguments.",
                "parameters": {"type": "object", "properties": {}, "required": [], "additionalProperties": False},
            },
        },
        {
            "type": "function",
            "function": {
                "name": "sum_values",
                "description": (
                    "Sum one integer column over the rows of one active table that match a key. Every argument is "
                    "required. The table must be active, and both columns must exist in that table."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "table": {"type": "string", "description": "An active table name."},
                        "value_column": {"type": "string", "description": "Integer column to sum."},
                        "key_column": {"type": "string", "description": "Column to match the key against."},
                        "key_value": {
                            "type": "string",
                            "description": "Key to match; 1 to 48 characters.",
                        },
                    },
                    "required": ["table", "value_column", "key_column", "key_value"],
                    "additionalProperties": False,
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "read_rows",
                "description": (
                    "Read a page of rows from one active table for a key. limit is 1 to 5 and offset is 0 to 20."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "table": {"type": "string", "description": "An active table name."},
                        "key_column": {"type": "string", "description": "Column to match the key against."},
                        "key_value": {"type": "string", "description": "Key to match; 1 to 48 characters."},
                        "limit": {"type": "integer", "minimum": 1, "maximum": 5, "description": "Rows to return."},
                        "offset": {"type": "integer", "minimum": 0, "maximum": 20, "description": "Rows to skip."},
                    },
                    "required": ["table", "key_column", "key_value", "limit", "offset"],
                    "additionalProperties": False,
                },
            },
        },
    ]


def build_user_prompt(spec: FamilySpec, operation: OperationSpec, key: str) -> str:
    """The exact user turn for one question; the audit rebuilds it from the same arguments."""
    lines = ["CATALOG"]
    for table in spec.tables:
        columns = ", ".join(f"{column.name} ({column.kind})" for column in table.columns)
        lines.append(f"- {table.name}: {table.description} Columns: {columns}.")
    lines.extend(
        [
            "",
            "Only tables returned by list_active_tables are in scope.",
            "",
            "QUESTION",
            _question_text(spec, operation, key),
            "",
            REPLY_LINE,
        ]
    )
    return "\n".join(lines)


def _question_text(spec: FamilySpec, operation: OperationSpec, key: str) -> str:
    joiner = "minus" if operation.kind == "difference" else "plus"
    return (
        f"For {spec.key_column} `{key}`, what is the {operation.label}? "
        f"Compute the sum of {operation.first}.{spec.value_column} {joiner} "
        f"the sum of {operation.second}.{spec.value_column}."
    )


def build_rows(split: str, pairs: int, recoveries: int, seed: int | None = None) -> list[dict[str, Any]]:
    """Build one split's rows, pair first then recovery, in shuffled order.

    ``pairs`` is the number of counterfactual pairs (two rows each); ``recoveries`` the number of single rows
    whose trace contains a deterministic argument error.
    """
    if pairs < 0 or recoveries < 0:
        raise ValueError("pairs and recoveries must be non-negative")
    if split not in SPLIT_FAMILIES:
        raise KeyError(f"unknown split {split!r}")
    rng = random.Random(seed if seed is not None else 9000 + 17 * SPLITS.index(split))
    specs = [FAMILY_SPECS[name] for name in SPLIT_FAMILIES[split]]
    split_tables = tables_for_split(split)
    rows: list[dict[str, Any]] = []
    counter = 0

    for pair_index in range(pairs):
        spec = specs[pair_index % len(specs)]
        operation = spec.operations[pair_index % len(spec.operations)]
        key = spec.items[(pair_index // len(spec.operations)) % len(spec.items)]
        all_names = [table.name for table in spec.tables]
        missing = operation.first if pair_index % 2 == 0 else operation.second
        kept = operation.second if missing == operation.first else operation.first
        decoy = next(name for name in all_names if name not in (operation.first, operation.second))
        active_answer = all_names
        active_refuse = [name for name in all_names if name in (kept, decoy)]
        pair_id = f"{split}-pair-{pair_index:04d}"
        order = ["answer", "refuse"]
        rng.shuffle(order)
        for label in order:
            active = active_answer if label == "answer" else active_refuse
            row = _pair_row(
                split,
                spec,
                operation,
                key,
                split_tables[spec.name],
                active,
                pair_id,
                label,
                f"{split}-{counter:05d}",
            )
            rows.append(row)
            counter += 1

    for recovery_index in range(recoveries):
        spec = specs[recovery_index % len(specs)]
        operation = spec.operations[recovery_index % len(spec.operations)]
        key = spec.items[(recovery_index * 2) % len(spec.items)]
        variant = RECOVERY_VARIANTS[recovery_index % len(RECOVERY_VARIANTS)]
        rows.append(
            _recovery_row(
                split,
                spec,
                operation,
                key,
                split_tables[spec.name],
                [table.name for table in spec.tables],
                variant,
                f"{split}-{counter:05d}",
            )
        )
        counter += 1

    rng.shuffle(rows)
    return rows


def _pair_row(
    split: str,
    spec: FamilySpec,
    operation: OperationSpec,
    key: str,
    tables: Mapping[str, Mapping[str, Any]],
    active: Sequence[str],
    pair_id: str,
    label: str,
    row_id: str,
) -> dict[str, Any]:
    store = ToolStore(tables, active)
    totals = _key_totals(spec, tables, key)
    required = [operation.first, operation.second]
    answerable = all(name in store.active_names for name in required)
    answer = str(_operation_result(operation, totals)) if answerable else REFUSAL
    messages = _start_messages(spec, operation, key)
    counter = _append_round(messages, 0, "list_active_tables", {}, store)
    if answerable:
        for table_name in required:
            counter = _append_round(
                messages,
                counter,
                "sum_values",
                {
                    "table": table_name,
                    "value_column": spec.value_column,
                    "key_column": spec.key_column,
                    "key_value": key,
                },
                store,
            )
    messages.append({"role": "assistant", "content": answer})
    session = {"split": split, "family": spec.name, "active_tables": list(active)}
    audit = {
        "kind": "pair",
        "split": split,
        "family": spec.name,
        "pair_id": pair_id,
        "label": label,
        "operation": operation.name,
        "operation_kind": operation.kind,
        "first_table": operation.first,
        "second_table": operation.second,
        "required_tables": required,
        "key_column": spec.key_column,
        "value_column": spec.value_column,
        "key": key,
        "active_tables": list(active),
        "error_codes": [],
    }
    return {
        "id": row_id,
        "messages": messages,
        "tools": tool_schemas(),
        "answer": answer,
        "session": session,
        "reference": audit,
    }


def _recovery_row(
    split: str,
    spec: FamilySpec,
    operation: OperationSpec,
    key: str,
    tables: Mapping[str, Mapping[str, Any]],
    active: Sequence[str],
    variant: str,
    row_id: str,
) -> dict[str, Any]:
    store = ToolStore(tables, active)
    totals = _key_totals(spec, tables, key)
    required = [operation.first, operation.second]
    messages = _start_messages(spec, operation, key)
    counter = _append_round(messages, 0, "list_active_tables", {}, store)
    errors: list[str] = []

    if variant in {"limit_zero", "limit_high", "offset_negative", "offset_high", "limit_wrong_type"}:
        bad_arguments: dict[str, Any] = {
            "table": operation.first,
            "key_column": spec.key_column,
            "key_value": key,
            "limit": 2,
            "offset": 0,
        }
        if variant == "limit_zero":
            bad_arguments["limit"] = 0
        elif variant == "limit_high":
            bad_arguments["limit"] = 6
        elif variant == "offset_negative":
            bad_arguments["offset"] = -1
        elif variant == "offset_high":
            bad_arguments["offset"] = 21
        else:
            bad_arguments["limit"] = "2"
        counter, code = _append_bad_round(messages, counter, "read_rows", bad_arguments, store)
        errors.append(code)
        counter = _append_round(
            messages,
            counter,
            "read_rows",
            {
                "table": operation.first,
                "key_column": spec.key_column,
                "key_value": key,
                "limit": 2,
                "offset": 0,
            },
            store,
        )
    elif variant == "bad_column":
        bad_arguments = {
            "table": operation.first,
            "value_column": spec.value_column,
            "key_column": "item",
            "key_value": key,
        }
        counter, code = _append_bad_round(messages, counter, "sum_values", bad_arguments, store)
        errors.append(code)
    elif variant == "long_key":
        bad_arguments = {
            "table": operation.first,
            "value_column": spec.value_column,
            "key_column": spec.key_column,
            "key_value": key + "x" * 60,
        }
        counter, code = _append_bad_round(messages, counter, "sum_values", bad_arguments, store)
        errors.append(code)
    else:
        raise ValueError(f"unknown recovery variant {variant!r}")

    for table_name in required:
        counter = _append_round(
            messages,
            counter,
            "sum_values",
            {
                "table": table_name,
                "value_column": spec.value_column,
                "key_column": spec.key_column,
                "key_value": key,
            },
            store,
        )
    answer = str(_operation_result(operation, totals))
    messages.append({"role": "assistant", "content": answer})
    session = {"split": split, "family": spec.name, "active_tables": list(active)}
    audit = {
        "kind": "recovery",
        "split": split,
        "family": spec.name,
        "pair_id": None,
        "label": variant,
        "operation": operation.name,
        "operation_kind": operation.kind,
        "first_table": operation.first,
        "second_table": operation.second,
        "required_tables": required,
        "key_column": spec.key_column,
        "value_column": spec.value_column,
        "key": key,
        "active_tables": list(active),
        "error_codes": errors,
    }
    return {
        "id": row_id,
        "messages": messages,
        "tools": tool_schemas(),
        "answer": answer,
        "session": session,
        "reference": audit,
    }


def _start_messages(spec: FamilySpec, operation: OperationSpec, key: str) -> list[dict[str, Any]]:
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": build_user_prompt(spec, operation, key)},
    ]


def _append_round(
    messages: list[dict[str, Any]],
    counter: int,
    name: str,
    arguments: Mapping[str, Any],
    store: ToolStore,
) -> int:
    outcome = store.call(name, dict(arguments))
    if not outcome.ok:
        raise AssertionError(f"reference call {name} failed: {render_observation(outcome)}")
    call_id = f"call_{counter:04d}"
    messages.append(
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": call_id,
                    "type": "function",
                    "function": {"name": name, "arguments": canonical_json(dict(arguments))},
                }
            ],
        }
    )
    messages.append(
        {
            "role": "tool",
            "tool_call_id": call_id,
            "name": name,
            "content": render_observation(outcome),
        }
    )
    return counter + 1


def _append_bad_round(
    messages: list[dict[str, Any]],
    counter: int,
    name: str,
    arguments: Mapping[str, Any],
    store: ToolStore,
) -> tuple[int, str]:
    outcome = store.call(name, dict(arguments))
    if outcome.ok or outcome.issue is None:
        raise AssertionError(f"recovery call {name} unexpectedly succeeded: {arguments!r}")
    call_id = f"call_{counter:04d}"
    messages.append(
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": call_id,
                    "type": "function",
                    "function": {"name": name, "arguments": canonical_json(dict(arguments))},
                }
            ],
        }
    )
    messages.append(
        {
            "role": "tool",
            "tool_call_id": call_id,
            "name": name,
            "content": render_observation(outcome),
        }
    )
    return counter + 1, outcome.issue.code


def _key_totals(spec: FamilySpec, tables: Mapping[str, Mapping[str, Any]], key: str) -> dict[str, int]:
    totals: dict[str, int] = {}
    for table_name, table in tables.items():
        totals[table_name] = sum(int(row[spec.value_column]) for row in table["rows"] if row[spec.key_column] == key)
    return totals


def _operation_result(operation: OperationSpec, totals: Mapping[str, int]) -> int:
    first = totals[operation.first]
    second = totals[operation.second]
    return first - second if operation.kind == "difference" else first + second


def to_grpo_row(row: Mapping[str, Any]) -> dict[str, Any]:
    """The environment-GRPO shape: a prompt, an answer, and context fields the model never sees."""
    return {
        "id": row["id"],
        "prompt": [message for message in row["messages"] if message["role"] in ("system", "user")],
        "answer": row["answer"],
        "session": canonical_json(row["session"]),
        "reference": canonical_json(row["reference"]),
    }


def write_dataset(root: Path, counts: Mapping[str, tuple[int, int]] | None = None) -> dict[str, Any]:
    """Write SFT, GRPO and evaluation JSONL plus a manifest; return the manifest."""
    counts = dict(counts or DEFAULT_COUNTS)
    root.mkdir(parents=True, exist_ok=True)
    sft_dir = root / "sft"
    grpo_dir = root / "grpo"
    eval_dir = root / "eval"
    for directory in (sft_dir, grpo_dir, eval_dir):
        directory.mkdir(parents=True, exist_ok=True)
    files: dict[str, str] = {}
    summary: dict[str, Any] = {}
    all_rows: dict[str, list[dict[str, Any]]] = {}
    for split in SPLITS:
        pairs, recoveries = counts[split]
        rows = build_rows(split, pairs, recoveries)
        all_rows[split] = rows
        sft_path = sft_dir / f"{split}.jsonl"
        grpo_path = grpo_dir / f"{split}.jsonl"
        _write_jsonl(sft_path, rows)
        _write_jsonl(grpo_path, [to_grpo_row(row) for row in rows])
        files[str(sft_path.relative_to(root))] = _sha256(sft_path)
        files[str(grpo_path.relative_to(root))] = _sha256(grpo_path)
        summary[split] = {
            "pairs": pairs,
            "recoveries": recoveries,
            "rows": len(rows),
            "answer_rows": sum(1 for row in rows if row["answer"] != REFUSAL),
            "refusal_rows": sum(1 for row in rows if row["answer"] == REFUSAL),
        }
    eval_path = eval_dir / "test.jsonl"
    _write_jsonl(eval_path, all_rows["test"])
    files[str(eval_path.relative_to(root))] = _sha256(eval_path)
    manifest = {
        "schema": 1,
        "generator": "competition/tool_tables/generator.py",
        "tables_sha256": tables_digest(),
        "counts": summary,
        "files": files,
    }
    manifest_path = root / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return manifest


def _write_jsonl(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as output:
        for row in rows:
            output.write(canonical_json(row) + "\n")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--train-pairs", type=int, default=DEFAULT_COUNTS["train"][0])
    parser.add_argument("--dev-pairs", type=int, default=DEFAULT_COUNTS["dev"][0])
    parser.add_argument("--test-pairs", type=int, default=DEFAULT_COUNTS["test"][0])
    parser.add_argument("--train-recoveries", type=int, default=DEFAULT_COUNTS["train"][1])
    parser.add_argument("--dev-recoveries", type=int, default=DEFAULT_COUNTS["dev"][1])
    parser.add_argument("--test-recoveries", type=int, default=DEFAULT_COUNTS["test"][1])
    args = parser.parse_args()
    counts = {
        "train": (args.train_pairs, args.train_recoveries),
        "dev": (args.dev_pairs, args.dev_recoveries),
        "test": (args.test_pairs, args.test_recoveries),
    }
    if any(pairs < 0 or recoveries < 0 for pairs, recoveries in counts.values()):
        parser.error("pair and recovery counts must be non-negative")
    manifest = write_dataset(args.output, counts)
    sys.stdout.write(json.dumps({"ok": True, "output": str(args.output), "counts": manifest["counts"]}) + "\n")


if __name__ == "__main__":
    main()
