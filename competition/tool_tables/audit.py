"""Machine audit for the tool-table corpus.

The audit does not trust a row's answer. It rebuilds the prompt from the row's scenario, replays every reference
tool call against the same in-memory tables the model would query, checks each observation byte for byte, and
recomputes the final answer from the successful calls. It then gates the counterfactual pairs as pairs and checks
that the table families, columns and values stay isolated across train, dev and test.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from .generator import RECOVERY_VARIANTS, REFUSAL, SYSTEM_PROMPT, build_user_prompt, tool_schemas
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

DEFAULT_DATA_DIR = Path(__file__).resolve().parent / "data"
TOOL_SOURCE = Path(__file__).resolve().parent / "mock_tools.py"
ALLOWED_TOOL_IMPORTS = {"__future__", "collections", "dataclasses", "json", "typing"}
FORBIDDEN_CALLS = {"open", "exec", "eval", "compile", "__import__", "input"}


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def audit_rows(
    rows: Sequence[Mapping[str, Any]],
    split: str,
    tables: Mapping[str, Mapping[str, Mapping[str, Any]]],
    require_pairs: bool = True,
    enforce_shortcut_gates: bool = True,
) -> dict[str, Any]:
    """Audit one split's rows and return ``{"errors": [...], "stats": {...}}``."""
    errors: list[str] = []
    stats: dict[str, Any] = {
        "rows": len(rows),
        "answers": Counter(),
        "labels": Counter(),
        "operations": Counter(),
        "error_codes": Counter(),
        "pair_orders": Counter(),
        "value_conflicts": 0,
        "column_collisions": 0,
        "naive_first_table": 0,
        "decoy_second_table": 0,
        "constant_refusal": 0,
    }
    schemas = tool_schemas()
    seen_ids: set[str] = set()
    pair_rows: dict[str, list[tuple[Mapping[str, Any], dict[str, Any]]]] = defaultdict(list)
    for index, row in enumerate(rows):
        row_id = str(row.get("id", f"{split}-{index}"))
        if row_id in seen_ids:
            errors.append(f"{row_id}: duplicate id")
        seen_ids.add(row_id)
        session = row.get("session")
        if not isinstance(session, dict) or session.get("split") != split:
            errors.append(f"{row_id}: session split is not {split!r}")
        if row.get("tools") != schemas:
            errors.append(f"{row_id}: tool declarations differ from the frozen schemas")
        try:
            parsed = _audit_one(row, split, tables)
        except (KeyError, TypeError, ValueError) as error:
            errors.append(f"{row_id}: malformed row: {error}")
            continue
        errors.extend(f"{row_id}: {message}" for message in parsed["errors"])
        stats["answers"][parsed["answer"]] += 1
        stats["labels"][parsed["label"]] += 1
        stats["operations"][parsed["operation"]] += 1
        stats["error_codes"].update(parsed["error_codes"])
        if parsed["kind"] == "pair":
            pair_rows[parsed["pair_id"]].append((row, parsed))
        if parsed["answer"] == REFUSAL:
            stats["constant_refusal"] += 1
        if parsed["kind"] == "pair" and parsed["label"] == "answer":
            stats["naive_first_table"] += int(str(parsed["naive_first"]) == parsed["answer"])
            stats["decoy_second_table"] += int(str(parsed["decoy_second"]) == parsed["answer"])

    errors.extend(_audit_pairs(pair_rows, require_pairs, stats))
    errors.extend(_audit_families(split, tables, stats))
    if enforce_shortcut_gates:
        errors.extend(_audit_shortcuts(stats))
    return {"errors": errors, "stats": stats}


def _audit_one(
    row: Mapping[str, Any],
    split: str,
    tables: Mapping[str, Mapping[str, Mapping[str, Any]]],
) -> dict[str, Any]:
    errors: list[str] = []
    session = row.get("session")
    reference = row.get("reference")
    if not isinstance(session, dict) or not isinstance(reference, dict):
        raise ValueError("session and reference must be objects")
    family_name = session.get("family")
    if family_name not in SPLIT_FAMILIES[split]:
        raise ValueError(f"family {family_name!r} does not belong to {split}")
    spec = FAMILY_SPECS[family_name]
    operation = _operation(spec, reference.get("operation"))
    key = reference.get("key")
    if not isinstance(key, str) or key not in spec.items:
        raise ValueError(f"key {key!r} is not in family {family_name!r}")
    active = _active_tables(session.get("active_tables"), spec, errors)
    if reference.get("active_tables") != list(active):
        errors.append("reference active_tables differs from the session")
    required = _required_tables(reference.get("required_tables"), operation, errors)
    if not errors:
        expected_user = build_user_prompt(spec, operation, key)
        messages = row.get("messages")
        if not isinstance(messages, list) or len(messages) < 4:
            raise ValueError("messages must be a list with at least four turns")
        if messages[0].get("role") != "system" or messages[0].get("content") != SYSTEM_PROMPT:
            errors.append("system turn differs from the frozen system prompt")
        if messages[1].get("role") != "user" or messages[1].get("content") != expected_user:
            errors.append("user turn differs from the prompt rebuilt for this scenario")
        store = ToolStore(tables[family_name], active)
        calls, observations, final = _extract_trace(messages)
        if not calls or calls[0][0] != "list_active_tables":
            errors.append("the first call must be list_active_tables")
        elif calls[0][1] != {}:
            errors.append("list_active_tables must take no arguments")
        outcomes = []
        for index, (name, arguments, call_id) in enumerate(calls):
            outcome = store.call(name, arguments)
            outcomes.append(outcome)
            expected_content = render_observation(outcome)
            if index >= len(observations) or observations[index][0] != call_id:
                errors.append(f"call {index}: tool reply id does not match the call")
            elif observations[index][1] != expected_content:
                errors.append(f"call {index}: observation {observations[index][1]!r} != replayed {expected_content!r}")
            if index >= len(observations) or observations[index][2] != name:
                errors.append(f"call {index}: tool reply name does not match the call")
        label = reference.get("label")
        kind = reference.get("kind")
        if kind == "pair" and label not in {"answer", "refuse"}:
            errors.append(f"pair label {label!r} is not answer or refuse")
        if kind == "recovery" and label not in _recovery_variants():
            errors.append(f"recovery label {label!r} is not a known variant")
        computed = _validate_sequence(
            kind,
            label,
            spec,
            operation,
            key,
            required,
            active,
            calls,
            outcomes,
            final,
            reference,
            errors,
        )
        if final is None:
            errors.append("the trace has no final assistant answer")
        elif row.get("answer") != final:
            errors.append(f"row answer {row.get('answer')!r} != final assistant {final!r}")
        expected_answer = str(computed) if computed is not None else REFUSAL
        if final != expected_answer:
            errors.append(f"final {final!r} != recomputed {expected_answer!r}")
        if expected_answer != REFUSAL and _answer_leaks(expected_answer, messages[0]["content"], expected_user):
            errors.append("the answer appears in the prompt")
        naive_first = _naive_first(spec, operation, tables[family_name], key)
        decoy_second = _decoy_second(spec, operation, tables[family_name], key)
        return {
            "errors": errors,
            "answer": final,
            "label": label,
            "operation": operation.name,
            "kind": kind,
            "pair_id": reference.get("pair_id"),
            "error_codes": list(reference.get("error_codes", [])),
            "naive_first": naive_first,
            "decoy_second": decoy_second,
        }
    return {
        "errors": errors,
        "answer": row.get("answer"),
        "label": reference.get("label"),
        "operation": reference.get("operation"),
        "kind": reference.get("kind"),
        "pair_id": reference.get("pair_id"),
        "error_codes": list(reference.get("error_codes", [])),
        "naive_first": 0,
        "decoy_second": 0,
    }


def _extract_trace(
    messages: Sequence[Mapping[str, Any]],
) -> tuple[list[tuple[str, dict[str, Any], str]], list[tuple[str, str, str]], str | None]:
    calls: list[tuple[str, dict[str, Any], str]] = []
    observations: list[tuple[str, str, str]] = []
    final: str | None = None
    index = 2
    while index < len(messages):
        message = messages[index]
        if message.get("role") != "assistant":
            raise ValueError(f"turn {index} is {message.get('role')!r}, expected assistant")
        tool_calls = message.get("tool_calls")
        if tool_calls:
            if len(tool_calls) != 1:
                raise ValueError(f"turn {index} carries {len(tool_calls)} calls; the reference trace has one")
            call = tool_calls[0]
            function = call.get("function") or {}
            name = function.get("name")
            arguments = _parse_arguments(function.get("arguments"))
            call_id = call.get("id")
            if not isinstance(name, str) or not isinstance(call_id, str):
                raise ValueError(f"turn {index} has a malformed tool call")
            if index + 1 >= len(messages):
                raise ValueError(f"turn {index} has no tool reply")
            reply = messages[index + 1]
            if reply.get("role") != "tool":
                raise ValueError(f"turn {index + 1} is not a tool reply")
            content = reply.get("content")
            if not isinstance(content, str):
                raise ValueError(f"turn {index + 1} has non-string content")
            calls.append((name, arguments, call_id))
            observations.append((str(reply.get("tool_call_id")), content, str(reply.get("name"))))
            index += 2
            continue
        content = message.get("content")
        if not isinstance(content, str):
            raise ValueError(f"turn {index} has non-string content")
        final = content
        if index != len(messages) - 1:
            raise ValueError("the final assistant turn is not last")
        index += 1
    return calls, observations, final


def _parse_arguments(value: Any) -> dict[str, Any]:
    if isinstance(value, dict):
        return dict(value)
    if isinstance(value, str):
        if not value.strip():
            return {}
        parsed = json.loads(value)
        if not isinstance(parsed, dict):
            raise ValueError("tool-call arguments are not a JSON object")
        return parsed
    raise ValueError("tool-call arguments are neither an object nor JSON text")


def _validate_sequence(
    kind: Any,
    label: Any,
    spec: FamilySpec,
    operation: OperationSpec,
    key: str,
    required: Sequence[str],
    active: Sequence[str],
    calls: Sequence[tuple[str, dict[str, Any], str]],
    outcomes: Sequence[Any],
    final: str | None,
    reference: Mapping[str, Any],
    errors: list[str],
) -> int | None:
    if kind == "pair":
        return _validate_pair_sequence(label, spec, operation, key, required, active, calls, outcomes, final, errors)
    if kind == "recovery":
        return _validate_recovery_sequence(spec, operation, key, required, calls, outcomes, final, reference, errors)
    errors.append(f"unknown row kind {kind!r}")
    return None


def _validate_pair_sequence(
    label: Any,
    spec: FamilySpec,
    operation: OperationSpec,
    key: str,
    required: Sequence[str],
    active: Sequence[str],
    calls: Sequence[tuple[str, dict[str, Any], str]],
    outcomes: Sequence[Any],
    final: str | None,
    errors: list[str],
) -> int | None:
    names = [call[0] for call in calls]
    if label == "refuse":
        if all(name in active for name in required):
            errors.append("refusal row selects every required table")
        if names != ["list_active_tables"]:
            errors.append(f"refusal sequence is {names}, expected only list_active_tables")
        if final != REFUSAL:
            errors.append(f"refusal final is {final!r}, expected {REFUSAL!r}")
        return None
    if label != "answer":
        errors.append(f"unknown pair label {label!r}")
        return None
    if not all(name in active for name in required):
        errors.append("answer row is missing a required table")
    expected = ["list_active_tables", "sum_values", "sum_values"]
    if names != expected:
        errors.append(f"answer sequence is {names}, expected {expected}")
        return None
    for index, table_name in enumerate(required, start=1):
        arguments = calls[index][1]
        if arguments.get("table") != table_name:
            errors.append(f"sum call {index} reads {arguments.get('table')!r}, expected {table_name!r}")
        if arguments.get("value_column") != spec.value_column:
            errors.append(f"sum call {index} reads column {arguments.get('value_column')!r}")
        if arguments.get("key_column") != spec.key_column or arguments.get("key_value") != key:
            errors.append(f"sum call {index} does not key on {spec.key_column}={key!r}")
        if not outcomes[index].ok:
            errors.append(f"sum call {index} failed: {render_observation(outcomes[index])}")
    if any(not outcome.ok for outcome in outcomes):
        return None
    totals = {table: outcomes[index].value for index, table in enumerate(required, start=1)}
    return _operation_result(operation, totals)


def _validate_recovery_sequence(
    spec: FamilySpec,
    operation: OperationSpec,
    key: str,
    required: Sequence[str],
    calls: Sequence[tuple[str, dict[str, Any], str]],
    outcomes: Sequence[Any],
    final: str | None,
    reference: Mapping[str, Any],
    errors: list[str],
) -> int | None:
    if not all(name in reference.get("active_tables", []) for name in required):
        errors.append("recovery row is missing a required table")
    expected_errors = list(reference.get("error_codes", []))
    actual_errors = [outcome.issue.code for outcome in outcomes[1:] if not outcome.ok]
    if actual_errors != expected_errors:
        errors.append(f"recovery error codes {actual_errors} != declared {expected_errors}")
    if not expected_errors:
        errors.append("recovery row declares no argument error")
    first_error = next((index for index, outcome in enumerate(outcomes) if not outcome.ok), None)
    if first_error is None:
        errors.append("recovery row has no failed call")
        return None
    if first_error == 0:
        errors.append("the first call must be list_active_tables")
    successes = [
        (calls[index][0], calls[index][1], outcomes[index]) for index in range(first_error + 1, len(outcomes))
    ]
    success_index = 0
    if successes and successes[0][0] == "read_rows":
        arguments = successes[0][1]
        if arguments.get("table") != operation.first:
            errors.append("the corrected read_rows call does not read the first required table")
        if arguments.get("key_column") != spec.key_column or arguments.get("key_value") != key:
            errors.append("the corrected read_rows call does not use the declared key")
        success_index = 1
    sum_calls = successes[success_index:]
    if [name for name, _, _ in sum_calls] != ["sum_values", "sum_values"]:
        errors.append(f"recovery success sequence is {[name for name, _, _ in sum_calls]}, expected two sums")
        return None
    for offset, table_name in enumerate(required):
        name, arguments, outcome = sum_calls[offset]
        if arguments.get("table") != table_name:
            errors.append(f"recovery sum {offset} reads {arguments.get('table')!r}, expected {table_name!r}")
        if arguments.get("value_column") != spec.value_column:
            errors.append(f"recovery sum {offset} reads column {arguments.get('value_column')!r}")
        if arguments.get("key_column") != spec.key_column or arguments.get("key_value") != key:
            errors.append(f"recovery sum {offset} does not key on {spec.key_column}={key!r}")
        if not outcome.ok:
            errors.append(f"recovery sum {offset} failed: {render_observation(outcome)}")
    totals = {table: sum_calls[index][2].value for index, table in enumerate(required)}
    return _operation_result(operation, totals)


def _audit_pairs(
    pair_rows: Mapping[str, list[tuple[Mapping[str, Any], dict[str, Any]]]],
    require_pairs: bool,
    stats: dict[str, Any],
) -> list[str]:
    errors: list[str] = []
    if require_pairs and not pair_rows:
        return ["no counterfactual pairs found"]
    for pair_id, group in pair_rows.items():
        if len(group) != 2:
            errors.append(f"{pair_id}: {len(group)} rows, expected 2")
            continue
        (left_row, left), (right_row, right) = group
        if left["errors"] or right["errors"]:
            continue
        if left_row["messages"][:2] != right_row["messages"][:2]:
            errors.append(f"{pair_id}: rows do not share the system and user turns")
        if left_row["tools"] != right_row["tools"]:
            errors.append(f"{pair_id}: rows do not share tool declarations")
        left_first = left_row["messages"][2]
        right_first = right_row["messages"][2]
        if left_first != right_first:
            errors.append(f"{pair_id}: rows do not share the first tool call")
        labels = {left["label"], right["label"]}
        if labels != {"answer", "refuse"}:
            errors.append(f"{pair_id}: labels are {labels}, expected answer and refuse")
            continue
        answer = left if left["label"] == "answer" else right
        refuse = right if answer is left else left
        answer_row = left_row if answer is left else right_row
        refuse_row = right_row if answer is left else left_row
        if answer["answer"] == REFUSAL or refuse["answer"] != REFUSAL:
            errors.append(f"{pair_id}: one side is not the expected answer/refusal")
            continue
        answer_ref_required = set(answer_row["reference"]["required_tables"])
        refuse_ref_required = set(refuse_row["reference"]["required_tables"])
        if answer_ref_required != refuse_ref_required:
            errors.append(f"{pair_id}: the two sides require different tables")
        answer_active = set(answer_row["session"]["active_tables"])
        refuse_active = set(refuse_row["session"]["active_tables"])
        if not answer_ref_required <= answer_active:
            errors.append(f"{pair_id}: the answer side is missing a required table")
        missing = answer_ref_required - refuse_active
        if len(missing) != 1:
            errors.append(f"{pair_id}: the refusal side omits {len(missing)} required tables, expected 1")
        if answer["operation"] != refuse["operation"]:
            errors.append(f"{pair_id}: the two sides disagree on the operation")
        stats["pair_orders"]["answer_first" if answer is left else "refuse_first"] += 1
    return errors


def _audit_shortcuts(stats: Mapping[str, Any]) -> list[str]:
    errors: list[str] = []
    rows = stats["rows"]
    pair_answers = sum(stats["pair_orders"].values())
    if pair_answers:
        for name in ("naive_first_table", "decoy_second_table"):
            if stats[name] > 0.25 * pair_answers:
                errors.append(f"{name} solves {stats[name]}/{pair_answers} pairs")
    refusals = stats["constant_refusal"]
    if rows and not 0.2 <= refusals / rows <= 0.6:
        errors.append(f"refusal share {refusals}/{rows} is outside 20%-60%")
    answers = stats["answers"]
    if rows and answers and max(answers.values()) / rows > 0.8:
        errors.append("one answer covers more than 80% of the rows")
    codes = stats["error_codes"]
    if rows and not codes.get("range"):
        errors.append("no range refusal is exercised")
    if rows and not any(code != "range" for code in codes):
        errors.append("no non-range argument refusal is exercised")
    orders = stats["pair_orders"]
    if pair_answers and (set(orders) != {"answer_first", "refuse_first"} or min(orders.values()) < 0.2 * pair_answers):
        errors.append("one pair order holds fewer than 20% of the pairs")
    return errors


def _audit_families(
    split: str,
    tables: Mapping[str, Mapping[str, Mapping[str, Any]]],
    stats: dict[str, Any],
) -> list[str]:
    errors: list[str] = []
    for family_name in SPLIT_FAMILIES[split]:
        spec = FAMILY_SPECS[family_name]
        family_tables = tables[family_name]
        per_table = {name: {column["name"] for column in table["columns"]} for name, table in family_tables.items()}
        collisions = set()
        names = list(per_table)
        for index, first in enumerate(names):
            for second in names[index + 1 :]:
                collisions.update(per_table[first] & per_table[second])
        if len(collisions) < 2:
            errors.append(f"{split}/{family_name}: fewer than two column names collide across tables")
        stats["column_collisions"] += len(collisions)
        totals = {name: _totals(table, spec.key_column, spec.value_column) for name, table in family_tables.items()}
        for key in spec.items:
            values = {totals[name].get(key) for name in totals}
            if len(values) < 2:
                errors.append(f"{split}/{family_name}/{key}: the tables do not disagree on {spec.value_column}")
            else:
                stats["value_conflicts"] += 1
    return errors


def _totals(table: Mapping[str, Any], key_column: str, value_column: str) -> dict[str, int]:
    totals: dict[str, int] = {}
    for row in table["rows"]:
        key = row[key_column]
        totals[key] = totals.get(key, 0) + int(row[value_column])
    return totals


def _operation(spec: FamilySpec, name: Any) -> OperationSpec:
    for operation in spec.operations:
        if operation.name == name:
            return operation
    raise ValueError(f"family {spec.name!r} has no operation {name!r}")


def _active_tables(value: Any, spec: FamilySpec, errors: list[str]) -> list[str]:
    if not isinstance(value, list) or any(not isinstance(name, str) for name in value):
        raise ValueError("active_tables must be a list of strings")
    known = [table.name for table in spec.tables]
    if len(set(value)) != len(value):
        errors.append("active_tables has duplicates")
    unknown = sorted(set(value) - set(known))
    if unknown:
        errors.append(f"active_tables names unknown tables: {unknown}")
    return [name for name in known if name in set(value)]


def _required_tables(value: Any, operation: OperationSpec, errors: list[str]) -> list[str]:
    if not isinstance(value, list) or any(not isinstance(name, str) for name in value):
        raise ValueError("required_tables must be a list of strings")
    if value != [operation.first, operation.second]:
        errors.append(f"required_tables {value} != operation tables {[operation.first, operation.second]}")
    return list(value)


def _recovery_variants() -> set[str]:
    return set(RECOVERY_VARIANTS)


def _naive_first(spec: FamilySpec, operation: OperationSpec, tables: Mapping[str, Mapping[str, Any]], key: str) -> int:
    totals = _totals(tables[operation.first], spec.key_column, spec.value_column)
    return totals[key] - 0 if operation.kind == "difference" else totals[key]


def _decoy_second(
    spec: FamilySpec, operation: OperationSpec, tables: Mapping[str, Mapping[str, Any]], key: str
) -> int:
    names = [table.name for table in spec.tables]
    decoy = next(name for name in names if name not in (operation.first, operation.second))
    first = _totals(tables[operation.first], spec.key_column, spec.value_column)[key]
    second = _totals(tables[decoy], spec.key_column, spec.value_column)[key]
    return first - second if operation.kind == "difference" else first + second


def _operation_result(operation: OperationSpec, totals: Mapping[str, int]) -> int:
    first = totals[operation.first]
    second = totals[operation.second]
    return first - second if operation.kind == "difference" else first + second


def _answer_leaks(answer: str, system: str, user: str) -> bool:
    text = system + "\n" + user
    if answer == REFUSAL:
        return REFUSAL in user
    return re.search(rf"(?<![0-9A-Za-z_-]){re.escape(answer)}(?![0-9A-Za-z_-])", text) is not None


def audit_tool_isolation() -> list[str]:
    """Read the tool module and refuse file, process or network access and any other import."""
    errors: list[str] = []
    source = TOOL_SOURCE.read_text(encoding="utf-8")
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root not in ALLOWED_TOOL_IMPORTS:
                    errors.append(f"mock_tools imports {alias.name!r}")
        elif isinstance(node, ast.ImportFrom):
            root = (node.module or "").split(".")[0]
            if root not in ALLOWED_TOOL_IMPORTS:
                errors.append(f"mock_tools imports from {node.module!r}")
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in FORBIDDEN_CALLS:
            errors.append(f"mock_tools calls {node.func.id}()")
    return errors


def audit_manifest(data_dir: Path) -> list[str]:
    path = data_dir / "manifest.json"
    if not path.exists():
        return [f"missing manifest {path}"]
    manifest = json.loads(path.read_text(encoding="utf-8"))
    errors = []
    if manifest.get("tables_sha256") != tables_digest():
        errors.append("manifest tables_sha256 does not match the generated tables")
    for relative, digest in manifest.get("files", {}).items():
        file_path = data_dir / relative
        if not file_path.exists():
            errors.append(f"manifest names a missing file: {relative}")
        elif _sha256(file_path) != digest:
            errors.append(f"manifest digest does not match {relative}")
    return errors


def audit_manifest_counts(data_dir: Path, stats: Mapping[str, Any]) -> list[str]:
    path = data_dir / "manifest.json"
    if not path.exists():
        return []
    manifest = json.loads(path.read_text(encoding="utf-8"))
    errors = []
    for split in SPLITS:
        declared = manifest.get("counts", {}).get(split)
        if not isinstance(declared, dict) or split not in stats:
            errors.append(f"manifest has no counts for {split}")
            continue
        rows = stats[split].get("rows", 0)
        pairs = sum(stats[split].get("pair_orders", {}).values())
        recoveries = rows - 2 * pairs
        for name, value in (("rows", rows), ("pairs", pairs), ("recoveries", recoveries)):
            if declared.get(name) != value:
                errors.append(f"manifest {split}.{name} is {declared.get(name)!r}, audited {value!r}")
    return errors


def audit_grpo_and_eval(data_dir: Path, sft_rows: Mapping[str, list[dict[str, Any]]]) -> list[str]:
    errors: list[str] = []
    for split in SPLITS:
        grpo_path = data_dir / "grpo" / f"{split}.jsonl"
        if not grpo_path.exists():
            errors.append(f"missing {grpo_path}")
            continue
        by_id = {row["id"]: row for row in sft_rows[split]}
        for row in load_jsonl(grpo_path):
            source = by_id.get(row.get("id"))
            if source is None:
                errors.append(f"grpo/{split}: id {row.get('id')!r} is not in the SFT split")
                continue
            prompt = [message for message in source["messages"] if message["role"] in ("system", "user")]
            if row.get("prompt") != prompt:
                errors.append(f"grpo/{split}/{row['id']}: prompt differs from the SFT row")
            for field in ("answer", "session", "reference"):
                if row.get(field) != (
                    canonical_json(source[field]) if field in ("session", "reference") else source[field]
                ):
                    errors.append(f"grpo/{split}/{row['id']}: {field} differs from the SFT row")
    eval_path = data_dir / "eval" / "test.jsonl"
    if not eval_path.exists():
        errors.append(f"missing {eval_path}")
    elif load_jsonl(eval_path) != sft_rows["test"]:
        errors.append("eval/test.jsonl differs from sft/test.jsonl")
    return errors


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def audit_dataset(
    data_dir: Path = DEFAULT_DATA_DIR,
    require_pairs: bool = True,
    enforce_shortcut_gates: bool = True,
) -> dict[str, Any]:
    """Audit every split, the manifest, the tool isolation and the derived GRPO/eval files."""
    errors: list[str] = []
    stats: dict[str, Any] = {}
    sft_rows: dict[str, list[dict[str, Any]]] = {}
    for split in SPLITS:
        path = data_dir / "sft" / f"{split}.jsonl"
        if not path.exists():
            errors.append(f"missing {path}")
            continue
        rows = load_jsonl(path)
        sft_rows[split] = rows
        result = audit_rows(
            rows,
            split,
            tables_for_split(split),
            require_pairs=require_pairs,
            enforce_shortcut_gates=enforce_shortcut_gates,
        )
        errors.extend(f"{split}: {message}" for message in result["errors"])
        stats[split] = {key: _jsonable(value) for key, value in result["stats"].items()}
    errors.extend(_audit_isolation(stats))
    errors.extend(audit_manifest(data_dir))
    errors.extend(audit_manifest_counts(data_dir, stats))
    errors.extend(audit_tool_isolation())
    if sft_rows:
        errors.extend(audit_grpo_and_eval(data_dir, sft_rows))
    return {"ok": not errors, "errors": errors, "stats": stats}


def _audit_isolation(stats: Mapping[str, Any]) -> list[str]:
    errors: list[str] = []
    table_names: dict[str, set[str]] = {}
    column_names: dict[str, set[str]] = {}
    for split in SPLITS:
        tables = tables_for_split(split)
        names = set()
        columns = set()
        for family_tables in tables.values():
            for table_name, table in family_tables.items():
                names.add(table_name)
                columns.update(column["name"] for column in table["columns"])
        table_names[split] = names
        column_names[split] = columns
    for index, left in enumerate(SPLITS):
        for right in SPLITS[index + 1 :]:
            shared_tables = table_names[left] & table_names[right]
            shared_columns = column_names[left] & column_names[right]
            if shared_tables:
                errors.append(f"{left}/{right}: shared table names {sorted(shared_tables)}")
            if shared_columns:
                errors.append(f"{left}/{right}: shared column names {sorted(shared_columns)}")
    for split, stat in stats.items():
        rows = stat.get("rows", 0)
        if rows and stat.get("labels", {}).get("refuse", 0) == rows:
            errors.append(f"{split}: every row refuses")
        answers = stat.get("answers", {})
        if answers:
            most_common = max(answers.values())
            if most_common / rows > 0.8:
                errors.append(f"{split}: one answer covers {most_common}/{rows} rows")
    return errors


def _jsonable(value: Any) -> Any:
    if isinstance(value, Counter):
        return dict(value)
    return value


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--allow-missing-pairs", action="store_true")
    parser.add_argument("--max-errors", type=int, default=50)
    args = parser.parse_args()
    if args.max_errors < 1:
        parser.error("--max-errors must be positive")
    report = audit_dataset(args.data, require_pairs=not args.allow_missing_pairs)
    errors = report["errors"]
    payload = {
        "ok": report["ok"],
        "data": str(args.data),
        "errors": errors[: args.max_errors],
        "error_count": len(errors),
        "stats": report["stats"],
    }
    sys.stdout.write(json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n")
    raise SystemExit(0 if report["ok"] else 1)


if __name__ == "__main__":
    main()
