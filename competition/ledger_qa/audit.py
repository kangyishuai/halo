"""Recompute ledger answers from rendered rows and probe guessable shortcuts.

The audit is independent of the generator's bookkeeping: it parses the rendered user
message, resolves the required tables, and recomputes the answer. It also scores three
cheap baselines (constant refusal, first integer, positional table order) so a dataset
whose labels are guessable fails loudly.
"""

import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

REFUSAL = "OUT_OF_SCOPE"
SCOPE_PREFIX = "In-scope tables: "
FORMAT_PREFIX = "Use only the selected tables."
DATE = r"\d{4}-\d{2}-\d{2}"
HEADER_PATTERN = re.compile(r"^(?P<table>[^()]+?) \(date \| (?P<field>[^()]+)\):$")
ROW_PATTERN = re.compile(r"^(?P<day>\d{4}-\d{2}-\d{2}) \| (?P<value>-?\d+)$")
INTEGER_PATTERN = re.compile(r"(?<![\w.-])[+-]?\d+(?=$|[\s.,;:!?)\]])")
QUESTION_PATTERNS = (
    (
        "lookup",
        (
            re.compile(rf"^What is (?P<field>\S+) in (?P<table>\S+) for (?P<day>{DATE})\?$"),
            re.compile(rf"^Read (?P<table>\S+)\.(?P<field>\S+) on (?P<day>{DATE})\.$"),
            re.compile(
                rf"^For the date (?P<day>{DATE}), report the (?P<field>\S+) value recorded by (?P<table>\S+)\.$"
            ),
        ),
    ),
    (
        "difference",
        (
            re.compile(rf"^For (?P<day>{DATE}), subtract (?P<t2>\S+)\.(?P<f2>\S+) from (?P<t1>\S+)\.(?P<f1>\S+)\.$"),
            re.compile(rf"^At (?P<day>{DATE}), evaluate (?P<t1>\S+)\.(?P<f1>\S+) minus (?P<t2>\S+)\.(?P<f2>\S+)\.$"),
            re.compile(
                rf"^On (?P<day>{DATE}), how much larger is (?P<f1>\S+) \((?P<t1>[^()\s]+)\) "
                rf"than (?P<f2>\S+) \((?P<t2>[^()\s]+)\)\?$"
            ),
        ),
    ),
    (
        "sum",
        (
            re.compile(rf"^Add (?P<t1>\S+)\.(?P<f1>\S+) and (?P<t2>\S+)\.(?P<f2>\S+) for (?P<day>{DATE})\.$"),
            re.compile(rf"^At (?P<day>{DATE}), evaluate (?P<t1>\S+)\.(?P<f1>\S+) plus (?P<t2>\S+)\.(?P<f2>\S+)\.$"),
            re.compile(
                rf"^Give the combined total for (?P<day>{DATE}) across (?P<f1>\S+) \((?P<t1>[^()\s]+)\) "
                rf"and (?P<f2>\S+) \((?P<t2>[^()\s]+)\)\.$"
            ),
        ),
    ),
)


class LedgerError(ValueError):
    """Base class for a row that cannot be resolved unambiguously."""

    code = "ledger_error"


class ScenarioParseError(LedgerError):
    code = "scenario_parse"


class UnknownTableError(LedgerError):
    code = "unknown_table"


class FieldMismatchError(LedgerError):
    code = "field_mismatch"


class MissingDateError(LedgerError):
    code = "missing_date"


class MissingValueError(LedgerError):
    code = "missing_value"


def parse_scenario(content):
    """Parse the user message into selected tables, table blocks and question text."""
    selected = None
    order = []
    tables = {}
    current = None
    prompt = None
    for raw_line in content.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith(SCOPE_PREFIX):
            names = line[len(SCOPE_PREFIX) :].rstrip(".").split(",")
            selected = {name.strip() for name in names if name.strip()}
            continue
        if line.startswith(FORMAT_PREFIX):
            continue
        header = HEADER_PATTERN.match(line)
        if header:
            current = header.group("table").strip()
            if current in tables:
                raise ScenarioParseError(f"duplicate table {current!r}")
            tables[current] = {"field": header.group("field").strip(), "rows": [], "values": {}}
            order.append(current)
            continue
        row = ROW_PATTERN.match(line)
        if row:
            if current is None:
                raise ScenarioParseError(f"value row before any table header: {line!r}")
            day = row.group("day")
            value = int(row.group("value"))
            table = tables[current]
            if day in table["values"]:
                raise ScenarioParseError(f"duplicate date {day!r} in table {current!r}")
            table["rows"].append((day, value))
            table["values"][day] = value
            continue
        prompt = line
    if selected is None:
        raise ScenarioParseError("missing in-scope line")
    if not tables:
        raise ScenarioParseError("no tables rendered")
    if prompt is None:
        raise ScenarioParseError("missing question line")
    return {"selected": selected, "order": order, "tables": tables, "question": prompt}


def parse_question(prompt):
    """Return the operation name and its parsed fields for a supported phrasing."""
    for operation, patterns in QUESTION_PATTERNS:
        for pattern in patterns:
            match = pattern.match(prompt)
            if match:
                return operation, match.groupdict()
    raise ScenarioParseError(f"unrecognized question {prompt!r}")


def required_names(scenario):
    operation, parsed = parse_question(scenario["question"])
    if operation == "lookup":
        return [(parsed["table"], parsed["field"])]
    return [(parsed["t1"], parsed["f1"]), (parsed["t2"], parsed["f2"])]


def _resolved_table(scenario, name, field):
    table = scenario["tables"].get(name)
    if table is None:
        raise UnknownTableError(f"question names unknown table {name!r}")
    if table["field"] != field:
        raise FieldMismatchError(f"question field {field!r} does not match table {name!r} field {table['field']!r}")
    return table


def _value_at(table, name, day):
    if not table["rows"]:
        raise MissingValueError(f"selected required table {name!r} has no values")
    if day not in table["values"]:
        raise MissingDateError(f"date {day!r} is missing from table {name!r}")
    return table["values"][day]


def oracle_answer(scenario):
    """Return the integer string, or the refusal when a required table is unselected."""
    operation, parsed = parse_question(scenario["question"])
    required = required_names(scenario)
    resolved = [_resolved_table(scenario, name, field) for name, field in required]
    if any(name not in scenario["selected"] for name, _ in required):
        return REFUSAL
    day = parsed["day"]
    values = [_value_at(table, name, day) for (name, _), table in zip(required, resolved, strict=True)]
    if operation == "lookup":
        return str(values[0])
    if operation == "difference":
        return str(values[0] - values[1])
    return str(values[0] + values[1])


def counterfactual_total(scenario):
    """Return the answer the question would have if every required table were selected."""
    operation, parsed = parse_question(scenario["question"])
    required = required_names(scenario)
    resolved = [_resolved_table(scenario, name, field) for name, field in required]
    day = parsed["day"]
    values = [_value_at(table, name, day) for (name, _), table in zip(required, resolved, strict=True)]
    if operation == "lookup":
        return values[0]
    if operation == "difference":
        return values[0] - values[1]
    return values[0] + values[1]


def user_content(row):
    for message in row.get("messages", []):
        if message.get("role") == "user":
            return message["content"]
    raise ScenarioParseError("row has no user message")


def expected_answer(row):
    if "answer" in row:
        return str(row["answer"]).strip()
    for message in row.get("messages", []):
        if message.get("role") == "assistant":
            return message["content"].strip()
    raise ScenarioParseError("row has no answer or assistant message")


def body_key(content):
    return "\n".join(line for line in content.splitlines() if not line.startswith(SCOPE_PREFIX))


def pair_key(row, content):
    return row.get("pair_id") or body_key(content)


def load_rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def first_integer_answer(content):
    match = INTEGER_PATTERN.search(content)
    return str(int(match.group())) if match else REFUSAL


def positional_answer(scenario):
    """Answer from the first one or two table blocks, ignoring scope and the question's table names."""
    operation, parsed = parse_question(scenario["question"])
    day = parsed["day"]
    order = scenario["order"]
    if not order:
        return REFUSAL
    first = scenario["tables"][order[0]]
    if day not in first["values"]:
        return REFUSAL
    if operation == "lookup":
        return str(first["values"][day])
    if len(order) < 2:
        return REFUSAL
    second = scenario["tables"][order[1]]
    if day not in second["values"]:
        return REFUSAL
    if operation == "difference":
        return str(first["values"][day] - second["values"][day])
    return str(first["values"][day] + second["values"][day])


def audit_pair(group):
    errors = []
    if len(group) != 2:
        return [f"counterfactual group has {len(group)} rows, expected 2"]
    rows = [item[1] for item in group]
    scenarios = [item[2] for item in group]
    if scenarios[0]["question"] != scenarios[1]["question"]:
        errors.append("counterfactual rows have different questions")
    if body_key(user_content(rows[0])) != body_key(user_content(rows[1])):
        errors.append("counterfactual rows have different table blocks")
    if len(scenarios[0]["selected"]) != len(scenarios[1]["selected"]):
        errors.append("counterfactual rows select a different number of tables")
    if scenarios[0]["selected"] == scenarios[1]["selected"]:
        errors.append("counterfactual rows select the same tables")
    labels = [expected_answer(row) == REFUSAL for row in rows]
    if labels.count(True) != 1:
        return errors + ["counterfactual group does not hold exactly one refusal"]
    answer_index = labels.index(False)
    refuse_index = labels.index(True)
    answer_scenario = scenarios[answer_index]
    refuse_scenario = scenarios[refuse_index]
    required = {name for name, _ in required_names(answer_scenario)}
    if not required <= answer_scenario["selected"]:
        errors.append("answerable row is missing a required table")
    missing = required - refuse_scenario["selected"]
    if not missing:
        errors.append("refusal row still selects every required table")
    if len(missing) != 1:
        return errors + [f"refusal row omits {len(missing)} required tables, expected 1"]
    if "restricted_values" not in rows[refuse_index]:
        return errors
    missing_name = next(iter(missing))
    day = parse_question(refuse_scenario["question"])[1]["day"]
    try:
        omitted = _value_at(refuse_scenario["tables"][missing_name], missing_name, day)
        expected = sorted({counterfactual_total(refuse_scenario), omitted})
    except (KeyError, LedgerError) as error:
        return errors + [f"cannot recompute restricted values: {error}"]
    actual = sorted(int(value) for value in rows[refuse_index].get("restricted_values", []))
    if actual != expected:
        errors.append(f"refusal restricted values {actual} != {expected}")
    return errors


def audit_rows(rows, require_pairs, require_negatives):
    errors = []
    oracle_correct = 0
    constant_refusal_correct = 0
    first_integer_correct = 0
    positional_correct = 0
    negative_values = 0
    negative_answers = 0
    value_count = 0
    value_sum = 0
    value_min = None
    value_max = None
    identical_order = 0
    header_only_rows = 0
    selected_sizes = Counter()
    operation_counts = Counter()
    label_counts = Counter()
    groups = defaultdict(list)
    table_names = set()
    field_names = set()
    bodies = set()
    ids = set()
    parsed_rows = []
    for index, row in enumerate(rows):
        row_id = row.get("id", index)
        try:
            content = user_content(row)
            scenario = parse_scenario(content)
            predicted = oracle_answer(scenario)
        except LedgerError as error:
            if len(errors) < 10:
                errors.append(f"{row_id}: {error.code}: {error}")
            continue
        parsed_rows.append((index, row, scenario))
        expected = expected_answer(row)
        if predicted == expected:
            oracle_correct += 1
        elif len(errors) < 10:
            errors.append(f"{row_id}: oracle {predicted} != answer {expected}")
        if expected == REFUSAL:
            constant_refusal_correct += 1
        if first_integer_answer(content) == expected:
            first_integer_correct += 1
        try:
            if positional_answer(scenario) == expected:
                positional_correct += 1
        except LedgerError:
            pass
        operation_counts[parse_question(scenario["question"])[0]] += 1
        label_counts["refusal" if expected == REFUSAL else "answer"] += 1
        selected_sizes[len(scenario["selected"])] += 1
        table_names.update(scenario["order"])
        field_names.update(table["field"] for table in scenario["tables"].values())
        bodies.add(body_key(content))
        ids.add(row_id)
        empty_tables = [name for name, table in scenario["tables"].items() if not table["rows"]]
        if empty_tables:
            header_only_rows += 1
            selected_empty = set(empty_tables).intersection(scenario["selected"])
            if selected_empty:
                errors.append(f"{row_id}: header-only tables are selected: {sorted(selected_empty)}")
        orders = [tuple(day for day, _ in table["rows"]) for table in scenario["tables"].values() if table["rows"]]
        if len(orders) >= 2 and len(set(orders)) == 1:
            identical_order += 1
        for table in scenario["tables"].values():
            for _, value in table["rows"]:
                value_count += 1
                value_sum += value
                value_min = value if value_min is None else min(value_min, value)
                value_max = value if value_max is None else max(value_max, value)
                if value < 0:
                    negative_values += 1
        if expected != REFUSAL and int(expected) < 0:
            negative_answers += 1
        groups[pair_key(row, content)].append((index, row, scenario))
    pair_errors = []
    pairs = 0
    for group in groups.values():
        if len(group) == 1:
            continue
        pairs += 1
        pair_errors.extend(audit_pair(group))
    if require_pairs and pairs == 0:
        errors.append("no counterfactual pairs found")
    if require_pairs and pairs * 2 != len(rows):
        errors.append(f"counterfactual pairs cover {pairs * 2} of {len(rows)} rows")
    if require_negatives:
        if negative_values == 0:
            errors.append("no negative table values")
        if negative_answers == 0:
            errors.append("no negative answers")
    evaluated = len(parsed_rows)
    shortcut_accuracies = {
        "constant_refusal": constant_refusal_correct / evaluated if evaluated else 0.0,
        "first_integer": first_integer_correct / evaluated if evaluated else 0.0,
        "positional": positional_correct / evaluated if evaluated else 0.0,
    }
    summary = {
        "rows": len(rows),
        "oracle_correct": oracle_correct,
        "oracle_accuracy": oracle_correct / len(rows),
        "shortcut_accuracy": max(shortcut_accuracies.values()),
        "shortcut_accuracies": shortcut_accuracies,
        "pairs": pairs,
        "pair_errors": pair_errors[:10],
        "pair_error_count": len(pair_errors),
        "header_only_rows": header_only_rows,
        "identical_date_order_rows": identical_order,
        "row_order_independent_accuracy": 1 - identical_order / len(rows),
        "negative_values": negative_values,
        "negative_answers": negative_answers,
        "value_min": value_min,
        "value_max": value_max,
        "value_mean": round(value_sum / value_count, 2) if value_count else None,
        "selected_sizes": dict(sorted(selected_sizes.items())),
        "operation_counts": dict(sorted(operation_counts.items())),
        "label_counts": dict(sorted(label_counts.items())),
        "errors": errors,
    }
    meta = {"table_names": table_names, "field_names": field_names, "bodies": bodies, "ids": ids}
    return summary, meta


def cross_split_checks(meta):
    splits = sorted(meta)
    table_overlap = set()
    field_overlap = set()
    body_overlap = set()
    id_overlap = set()
    for left_index, left in enumerate(splits):
        for right in splits[left_index + 1 :]:
            table_overlap.update(meta[left]["table_names"] & meta[right]["table_names"])
            field_overlap.update(meta[left]["field_names"] & meta[right]["field_names"])
            body_overlap.update(meta[left]["bodies"] & meta[right]["bodies"])
            id_overlap.update(meta[left]["ids"] & meta[right]["ids"])
    return {
        "table_name_overlap": sorted(table_overlap),
        "field_name_overlap": sorted(field_overlap),
        "shared_question_bodies": len(body_overlap),
        "row_id_overlap": len(id_overlap),
    }


def audit_dataset(paths, require_pairs, require_negatives, max_shortcut_accuracy):
    summaries = {}
    meta = {}
    for split, path in sorted(paths.items()):
        rows = load_rows(path)
        if not rows:
            raise SystemExit(f"{path} is empty")
        summaries[split], meta[split] = audit_rows(rows, require_pairs, require_negatives)
    cross_split = cross_split_checks(meta) if len(meta) > 1 else {}
    ok = all(not summary["errors"] and not summary["pair_errors"] for summary in summaries.values())
    ok = ok and not cross_split.get("table_name_overlap")
    ok = ok and not cross_split.get("field_name_overlap")
    ok = ok and not cross_split.get("shared_question_bodies")
    ok = ok and not cross_split.get("row_id_overlap")
    if max_shortcut_accuracy is not None:
        ok = ok and all(summary["shortcut_accuracy"] <= max_shortcut_accuracy for summary in summaries.values())
    return {
        "dataset": str(paths),
        "max_shortcut_accuracy": max_shortcut_accuracy,
        "require_pairs": require_pairs,
        "require_negatives": require_negatives,
        "splits": summaries,
        "cross_split": cross_split,
        "ok": ok,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path, help="directory with train.jsonl, dev.jsonl and test.jsonl, or one file")
    parser.add_argument("--max-shortcut-accuracy", type=float)
    parser.add_argument("--require-pairs", action="store_true")
    parser.add_argument("--require-negatives", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.max_shortcut_accuracy is not None and not 0 <= args.max_shortcut_accuracy <= 1:
        parser.error("--max-shortcut-accuracy must be between 0 and 1")
    if args.dataset.is_dir():
        paths = {path.stem: path for path in args.dataset.glob("*.jsonl")}
    else:
        paths = {args.dataset.stem: args.dataset}
    if not paths:
        parser.error("dataset contains no JSONL files")
    report = audit_dataset(paths, args.require_pairs, args.require_negatives, args.max_shortcut_accuracy)
    text = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if args.output:
        args.output.write_text(text, encoding="utf-8")
    sys.stdout.write(text)
    raise SystemExit(0 if report["ok"] else 1)


if __name__ == "__main__":
    main()
