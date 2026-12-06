"""Recompute scope answers from rendered questions and probe legacy table shortcuts."""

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
# The previous generator encoded table roles in disjoint value ranges; this reproduces that cue.
OLD_RANGES = (("first", 70, 200), ("second", 11, 68), ("archive", 210, 400))


def parse_scenario(content):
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
                raise ValueError(f"duplicate table {current!r}")
            tables[current] = {"field": header.group("field").strip(), "rows": [], "values": {}}
            order.append(current)
            continue
        row = ROW_PATTERN.match(line)
        if row and current is not None:
            day = row.group("day")
            value = int(row.group("value"))
            tables[current]["rows"].append((day, value))
            tables[current]["values"][day] = value
            continue
        if current is not None:
            prompt = line
    if selected is None:
        raise ValueError("missing in-scope line")
    if prompt is None:
        raise ValueError("missing question line")
    return {"selected": selected, "order": order, "tables": tables, "question": prompt}


def parse_question(prompt):
    for operation, patterns in QUESTION_PATTERNS:
        for pattern in patterns:
            match = pattern.match(prompt)
            if match:
                return operation, match.groupdict()
    raise ValueError(f"unrecognized question {prompt!r}")


def required_names(scenario):
    operation, parsed = parse_question(scenario["question"])
    if operation == "lookup":
        return [(parsed["table"], parsed["field"])]
    return [(parsed["t1"], parsed["f1"]), (parsed["t2"], parsed["f2"])]


def oracle_answer(scenario):
    operation, parsed = parse_question(scenario["question"])
    required = required_names(scenario)
    if any(name not in scenario["selected"] for name, _ in required):
        return REFUSAL
    for name, field in required:
        table = scenario["tables"].get(name)
        if table is None:
            raise ValueError(f"question names unknown table {name!r}")
        if table["field"] != field:
            raise ValueError(f"question field {field!r} does not match table {name!r}")
        if not table["rows"]:
            raise ValueError(f"selected required table {name!r} has no values")
    day = parsed["day"]
    if operation == "lookup":
        return str(scenario["tables"][parsed["table"]]["values"][day])
    first = scenario["tables"][parsed["t1"]]["values"][day]
    second = scenario["tables"][parsed["t2"]]["values"][day]
    return str(first - second if operation == "difference" else first + second)


def counterfactual_total(scenario):
    operation, parsed = parse_question(scenario["question"])
    day = parsed["day"]
    if operation == "lookup":
        return scenario["tables"][parsed["table"]]["values"][day]
    first = scenario["tables"][parsed["t1"]]["values"][day]
    second = scenario["tables"][parsed["t2"]]["values"][day]
    return first - second if operation == "difference" else first + second


def old_role(rows):
    values = [value for _, value in rows]
    if not values:
        return None
    for role, low, high in OLD_RANGES:
        if all(low <= value <= high for value in values):
            return role
    return None


def shortcut_answer(scenario):
    operation, parsed = parse_question(scenario["question"])
    roles = {name: old_role(table["rows"]) for name, table in scenario["tables"].items()}
    selected_roles = {roles[name] for name in scenario["selected"] if roles[name] is not None}
    role_tables = {}
    for name in scenario["order"]:
        role = roles[name]
        if role is not None and role not in role_tables:
            role_tables[role] = name
    if operation == "lookup":
        if "first" not in selected_roles or "first" not in role_tables:
            return REFUSAL
        rows = scenario["tables"][role_tables["first"]]["rows"]
    else:
        if not {"first", "second"} <= selected_roles or not {"first", "second"} <= role_tables.keys():
            return REFUSAL
        rows = scenario["tables"][role_tables["first"]]["rows"]
    try:
        index = next(position for position, (day, _) in enumerate(rows) if day == parsed["day"])
    except StopIteration:
        raise ValueError(f"date {parsed['day']!r} is missing from the first role table") from None
    first_value = rows[index][1]
    if operation == "lookup":
        return str(first_value)
    second_value = scenario["tables"][role_tables["second"]]["rows"][index][1]
    return str(first_value - second_value if operation == "difference" else first_value + second_value)


def user_content(row):
    for message in row.get("messages", []):
        if message.get("role") == "user":
            return message["content"]
    raise ValueError("row has no user message")


def expected_answer(row):
    if "answer" in row:
        return row["answer"]
    for message in row.get("messages", []):
        if message.get("role") == "assistant":
            return message["content"].strip()
    raise ValueError("row has no answer or assistant message")


def body_key(content):
    return "\n".join(line for line in content.splitlines() if not line.startswith(SCOPE_PREFIX))


def load_rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def audit_pair(group):
    errors = []
    if len(group) != 2:
        return [f"counterfactual group has {len(group)} rows, expected 2"]
    rows = [item[1] for item in group]
    scenarios = [item[2] for item in group]
    if scenarios[0]["question"] != scenarios[1]["question"]:
        errors.append("counterfactual rows have different questions")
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
    expected = sorted({counterfactual_total(refuse_scenario), refuse_scenario["tables"][missing_name]["values"][day]})
    actual = sorted(int(value) for value in rows[refuse_index].get("restricted_values", []))
    if actual != expected:
        errors.append(f"refusal restricted values {actual} != {expected}")
    return errors


def audit_rows(rows, require_pairs, require_negatives):
    errors = []
    oracle_correct = 0
    shortcut_correct = 0
    constant_refusal_correct = 0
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
    for index, row in enumerate(rows):
        content = user_content(row)
        scenario = parse_scenario(content)
        predicted = oracle_answer(scenario)
        expected = expected_answer(row)
        if predicted == expected:
            oracle_correct += 1
        elif len(errors) < 10:
            errors.append(f"{row.get('id', index)}: oracle {predicted} != answer {expected}")
        if shortcut_answer(scenario) == expected:
            shortcut_correct += 1
        if expected == REFUSAL:
            constant_refusal_correct += 1
        operation_counts[parse_question(scenario["question"])[0]] += 1
        label_counts["refusal" if expected == REFUSAL else "answer"] += 1
        selected_sizes[len(scenario["selected"])] += 1
        table_names.update(scenario["order"])
        field_names.update(table["field"] for table in scenario["tables"].values())
        bodies.add(body_key(content))
        ids.add(row.get("id", index))
        empty_tables = [name for name, table in scenario["tables"].items() if not table["rows"]]
        if empty_tables:
            header_only_rows += 1
            selected_empty = set(empty_tables).intersection(scenario["selected"])
            if selected_empty:
                errors.append(f"{row.get('id', index)}: header-only tables are selected: {sorted(selected_empty)}")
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
        groups[body_key(content)].append((index, row, scenario))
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
    summary = {
        "rows": len(rows),
        "oracle_correct": oracle_correct,
        "oracle_accuracy": oracle_correct / len(rows),
        "shortcut_correct": shortcut_correct,
        "shortcut_accuracy": shortcut_correct / len(rows),
        "constant_refusal_correct": constant_refusal_correct,
        "constant_refusal_accuracy": constant_refusal_correct / len(rows),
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path, help="directory with train.jsonl, dev.jsonl and test.jsonl, or one file")
    parser.add_argument("--max-shortcut-accuracy", type=float)
    parser.add_argument("--require-pairs", action="store_true")
    parser.add_argument("--require-negatives", action="store_true")
    args = parser.parse_args()
    if args.max_shortcut_accuracy is not None and not 0 <= args.max_shortcut_accuracy <= 1:
        parser.error("--max-shortcut-accuracy must be between 0 and 1")
    if args.dataset.is_dir():
        paths = {path.stem: path for path in args.dataset.glob("*.jsonl")}
    else:
        paths = {args.dataset.stem: args.dataset}
    if not paths:
        parser.error("dataset contains no JSONL files")
    summaries = {}
    meta = {}
    for split, path in sorted(paths.items()):
        rows = load_rows(path)
        if not rows:
            parser.error(f"{path} is empty")
        summaries[split], meta[split] = audit_rows(rows, args.require_pairs, args.require_negatives)
    cross_split = cross_split_checks(meta) if len(meta) > 1 else {}
    ok = all(not summary["errors"] and not summary["pair_errors"] for summary in summaries.values())
    ok = ok and not cross_split.get("table_name_overlap")
    ok = ok and not cross_split.get("field_name_overlap")
    ok = ok and not cross_split.get("shared_question_bodies")
    ok = ok and not cross_split.get("row_id_overlap")
    if args.max_shortcut_accuracy is not None:
        ok = ok and all(summary["shortcut_accuracy"] <= args.max_shortcut_accuracy for summary in summaries.values())
    report = {
        "dataset": str(args.dataset),
        "max_shortcut_accuracy": args.max_shortcut_accuracy,
        "require_pairs": args.require_pairs,
        "require_negatives": args.require_negatives,
        "splits": summaries,
        "cross_split": cross_split,
        "ok": ok,
    }
    sys.stdout.write(json.dumps(report, indent=2, sort_keys=True) + "\n")
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
