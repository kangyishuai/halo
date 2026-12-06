"""Audit a generated cold-chain dataset: independent oracle, pair structure, leakage and shortcut ceilings.

The parser here shares no code with the generator on purpose: a renderer change that breaks a question or a
scope line has to fail against an independent reading of the prompt, not against the function that wrote it.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

REFUSAL = "OUT_OF_SCOPE"
YES = "YES"
NO = "NO"
SCOPE_PREFIX = "In-scope tables: "
CONTRACT_PREFIX = "Use only the selected tables."
DATE = r"\d{4}-\d{2}-\d{2}"
HEADER = re.compile(r"^(?P<table>[^()]+?) \(date \| (?P<field>[^()]+)\):$")
ROW = re.compile(rf"^(?P<day>{DATE}) \| (?P<value>-?\d+)$")
QUESTIONS = {
    "lookup": (
        re.compile(rf"^What is (?P<field>\S+) in (?P<table>\S+) for (?P<day>{DATE})\?$"),
        re.compile(rf"^Read (?P<table>\S+)\.(?P<field>\S+) on (?P<day>{DATE})\.$"),
        re.compile(rf"^For the date (?P<day>{DATE}), report the (?P<field>\S+) value recorded by (?P<table>\S+)\.$"),
    ),
    "difference": (
        re.compile(rf"^For (?P<day>{DATE}), subtract (?P<t2>\S+)\.(?P<f2>\S+) from (?P<t1>\S+)\.(?P<f1>\S+)\.$"),
        re.compile(rf"^At (?P<day>{DATE}), evaluate (?P<t1>\S+)\.(?P<f1>\S+) minus (?P<t2>\S+)\.(?P<f2>\S+)\.$"),
        re.compile(
            rf"^On (?P<day>{DATE}), how much larger is (?P<f1>\S+) \((?P<t1>[^()\s]+)\) "
            rf"than (?P<f2>\S+) \((?P<t2>[^()\s]+)\)\?$"
        ),
    ),
    "sum": (
        re.compile(rf"^Add (?P<t1>\S+)\.(?P<f1>\S+) and (?P<t2>\S+)\.(?P<f2>\S+) for (?P<day>{DATE})\.$"),
        re.compile(rf"^At (?P<day>{DATE}), evaluate (?P<t1>\S+)\.(?P<f1>\S+) plus (?P<t2>\S+)\.(?P<f2>\S+)\.$"),
        re.compile(
            rf"^Give the combined total for (?P<day>{DATE}) across (?P<f1>\S+) \((?P<t1>[^()\s]+)\) "
            rf"and (?P<f2>\S+) \((?P<t2>[^()\s]+)\)\.$"
        ),
    ),
    "range": (
        re.compile(
            rf"^For (?P<day>{DATE}), is (?P<table>\S+)\.(?P<field>\S+) between (?P<lo>-?\d+) and "
            rf"(?P<hi>-?\d+) inclusive\?$"
        ),
        re.compile(
            rf"^At (?P<day>{DATE}), does (?P<table>\S+)\.(?P<field>\S+) lie in the inclusive range "
            rf"(?P<lo>-?\d+) to (?P<hi>-?\d+)\?$"
        ),
        re.compile(
            rf"^On (?P<day>{DATE}), does the value of (?P<field>\S+) in (?P<table>\S+) fall within "
            rf"(?P<lo>-?\d+) through (?P<hi>-?\d+), inclusive\?$"
        ),
    ),
}
VALUE_BOUNDS = {"lookup": (-200, 200), "difference": (-400, 400), "sum": (-400, 400)}
POSITIONAL_MODES = ("first_block", "last_block", "first_row", "first_scope", "last_scope", "first_field_match")
SHORTCUT_MODES = (*POSITIONAL_MODES, "constant_zero", "constant_refusal", "constant_yes", "constant_no")


def parse_scenario(content):
    selected = None
    order = []
    tables = {}
    block_lines = []
    scope_line = None
    question = None
    contract = None
    current = None
    for raw_line in content.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith(SCOPE_PREFIX):
            if scope_line is not None:
                raise ValueError("duplicate scope line")
            scope_line = line
            names = [name.strip() for name in line[len(SCOPE_PREFIX) :].rstrip(".").split(",")]
            names = [name for name in names if name]
            if not names:
                raise ValueError("in-scope line names no table")
            if len(names) != len(set(names)):
                raise ValueError(f"in-scope line repeats a table: {names}")
            selected = set(names)
            continue
        if line.startswith(CONTRACT_PREFIX):
            contract = line
            continue
        header = HEADER.match(line)
        if header:
            current = header.group("table").strip()
            if current in tables:
                raise ValueError(f"duplicate table {current!r}")
            tables[current] = {
                "field": header.group("field").strip(),
                "rows": [],
                "values": {},
                "lines": [line],
            }
            block_lines.append(tables[current]["lines"])
            order.append(current)
            continue
        row = ROW.match(line)
        if row and current is not None:
            day = row.group("day")
            value = int(row.group("value"))
            tables[current]["rows"].append((day, value))
            tables[current]["values"][day] = value
            tables[current]["lines"].append(line)
            continue
        if question is None:
            question = line
            continue
        raise ValueError(f"unexpected prompt line {line!r}")
    if selected is None or scope_line is None:
        raise ValueError("missing in-scope line")
    if question is None:
        raise ValueError("missing question line")
    if contract is None:
        raise ValueError("missing output contract line")
    return {
        "selected": selected,
        "selected_order": names,
        "order": order,
        "tables": tables,
        "block_lines": block_lines,
        "scope_line": scope_line,
        "question": question,
        "contract": contract,
    }


def parse_question(question):
    for form, patterns in QUESTIONS.items():
        for pattern in patterns:
            match = pattern.match(question)
            if match:
                return form, match.groupdict()
    raise ValueError(f"unrecognized question {question!r}")


def required_names(scenario):
    form, parsed = parse_question(scenario["question"])
    if form in ("lookup", "range"):
        return [(parsed["table"], parsed["field"])]
    return [(parsed["t1"], parsed["f1"]), (parsed["t2"], parsed["f2"])]


def oracle_answer(scenario):
    form, parsed = parse_question(scenario["question"])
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
            raise ValueError(f"required table {name!r} has no values")
    day = parsed["day"]
    if form == "range":
        value = scenario["tables"][parsed["table"]]["values"][day]
        return YES if int(parsed["lo"]) <= value <= int(parsed["hi"]) else NO
    if form == "lookup":
        return str(scenario["tables"][parsed["table"]]["values"][day])
    first = scenario["tables"][parsed["t1"]]["values"][day]
    second = scenario["tables"][parsed["t2"]]["values"][day]
    return str(first - second if form == "difference" else first + second)


def expected_answer(row):
    if "answer" in row:
        return str(row["answer"])
    for message in row.get("messages", []):
        if message.get("role") == "assistant":
            return message["content"].strip()
    raise ValueError(f"row {row.get('id')!r} has no answer")


def user_content(row):
    for message in row.get("messages", []):
        if message.get("role") == "user":
            return message["content"]
    raise ValueError(f"row {row.get('id')!r} has no user message")


def answer_kind(answer):
    if answer == REFUSAL:
        return "refusal"
    if answer in (YES, NO):
        return "judgment"
    if re.fullmatch(r"[+-]?\d+", answer):
        return "integer"
    raise ValueError(f"answer {answer!r} is neither an integer, YES/NO nor {REFUSAL}")


def day_value(scenario, table_name, day):
    table = scenario["tables"].get(table_name)
    if table is None:
        return None
    if day in table["values"]:
        return table["values"][day]
    return table["rows"][0][1]


def heuristic_answer(scenario, mode):
    form, parsed = parse_question(scenario["question"])
    if mode == "constant_refusal":
        return REFUSAL
    if mode == "constant_zero":
        return "0"
    if mode == "constant_yes":
        return YES
    if mode == "constant_no":
        return NO
    if mode in ("first_block", "last_block"):
        name = scenario["order"][0] if mode == "first_block" else scenario["order"][-1]
        value = day_value(scenario, name, parsed["day"])
    elif mode in ("first_scope", "last_scope"):
        name = scenario["selected_order"][0] if mode == "first_scope" else scenario["selected_order"][-1]
        value = day_value(scenario, name, parsed["day"])
    elif mode == "first_field_match":
        field = parsed.get("field") or parsed.get("f1")
        name = next(
            (candidate for candidate in scenario["order"] if scenario["tables"][candidate]["field"] == field),
            scenario["order"][0],
        )
        value = day_value(scenario, name, parsed["day"])
    else:
        value = scenario["tables"][required_names(scenario)[0][0]]["rows"][0][1]
    if value is None:
        return "<unknown>"
    if form in ("lookup", "difference", "sum"):
        return str(value)
    return YES if int(parsed["lo"]) <= value <= int(parsed["hi"]) else NO


def strip_scope(content):
    return "\n".join(line for line in content.splitlines() if not line.startswith(SCOPE_PREFIX))


def strip_number(question):
    return re.sub(r"-?\d+", "#", question)


def permute_blocks(content):
    """Reverse the table blocks, keeping the scope line, question and contract unchanged."""
    scenario = parse_scenario(content)
    lines = [scenario["scope_line"]]
    for block in reversed(scenario["block_lines"]):
        lines.extend(block)
    lines.extend((scenario["question"], scenario["contract"]))
    return "\n".join(lines)


def tokens(text):
    return re.findall(r"[a-z_]+|\d+", text.casefold())


def shingles(text, size=13):
    parts = tokens(text)
    return {tuple(parts[index : index + size]) for index in range(max(0, len(parts) - size + 1))}


def jaccard(left, right):
    if not left and not right:
        return 1.0
    union = left | right
    return len(left & right) / len(union) if union else 1.0


def pair_errors_for(group):
    errors = []
    if len(group) != 2:
        return [f"pair holds {len(group)} rows, expected 2"]
    rows = [item[1] for item in group]
    scenarios = [item[2] for item in group]
    kinds = {item[0] for item in group}
    if len(kinds) != 1:
        return [f"pair mixes kinds {sorted(kinds)}"]
    kind = kinds.pop()
    forms = {item[3] for item in group}
    if len(forms) != 1:
        errors.append(f"pair mixes forms {sorted(forms)}")
    if kind == "scope":
        labels = [expected_answer(row) == REFUSAL for row in rows]
        if labels.count(True) != 1:
            return errors + ["scope pair does not hold exactly one refusal"]
        answer_index = labels.index(False)
        refuse_index = labels.index(True)
        answer_row = rows[answer_index]
        refuse_row = rows[refuse_index]
        if strip_scope(user_content(answer_row)) != strip_scope(user_content(refuse_row)):
            errors.append("scope pair bodies differ beyond the scope line")
        if scenarios[0]["question"] != scenarios[1]["question"]:
            errors.append("scope pair questions differ")
        if len(scenarios[0]["selected"]) != len(scenarios[1]["selected"]):
            errors.append("scope pair selects a different number of tables")
        required = {name for name, _ in required_names(scenarios[answer_index])}
        if not required <= scenarios[answer_index]["selected"]:
            errors.append("answerable row is missing a required table")
        missing = required - scenarios[refuse_index]["selected"]
        if len(missing) != 1:
            errors.append(f"refusal row omits {len(missing)} required tables, expected 1")
        if "answer_kind" in refuse_row and refuse_row["answer_kind"] != "refusal":
            errors.append("refusal row records a non-refusal answer_kind")
        form = forms.pop() if forms else None
        if form in VALUE_BOUNDS:
            omitted = missing.pop() if missing else None
            total_answer = oracle_answer(scenarios[answer_index])
            if total_answer == REFUSAL:
                errors.append("answerable row reads as a refusal")
                omitted = None
            if omitted is not None:
                parsed = parse_question(scenarios[refuse_index]["question"])[1]
                omitted_value = scenarios[refuse_index]["tables"][omitted]["values"][parsed["day"]]
                total = int(total_answer)
                expected = sorted({total, omitted_value})
                actual = sorted(int(value) for value in refuse_row.get("restricted_values", []))
                if actual != expected:
                    errors.append(f"refusal restricted values {actual} != {expected}")
        elif refuse_row.get("restricted_values"):
            errors.append("range refusal row carries numeric restricted values")
    else:
        answers = sorted(expected_answer(row) for row in rows)
        if answers != sorted((YES, NO)):
            errors.append(f"range pair answers {answers} are not one YES and one NO")
        if scenarios[0]["selected"] != scenarios[1]["selected"]:
            errors.append("range pair scopes differ")
        if scenarios[0]["scope_line"] != scenarios[1]["scope_line"]:
            errors.append("range pair scope lines differ")
        for name, _ in required_names(scenarios[0]):
            if name not in scenarios[0]["selected"]:
                errors.append(f"range pair leaves required table {name!r} out of scope")
        blocks = [tuple(tuple(block) for block in scenario["block_lines"]) for scenario in scenarios]
        if blocks[0] != blocks[1]:
            errors.append("range pair table blocks differ")
        first = parse_question(scenarios[0]["question"])
        second = parse_question(scenarios[1]["question"])
        if first[0] != second[0]:
            errors.append("range pair mixes question forms")
        if strip_number(scenarios[0]["question"]) != strip_number(scenarios[1]["question"]):
            errors.append("range pair questions differ beyond the bound")
        if first[1]["table"] != second[1]["table"] or first[1]["field"] != second[1]["field"]:
            errors.append("range pair asks about different cells")
        if first[1]["day"] != second[1]["day"]:
            errors.append("range pair asks about different days")
        if (first[1]["lo"], first[1]["hi"]) == (second[1]["lo"], second[1]["hi"]):
            errors.append("range pair uses the same bound twice")
        value = scenarios[0]["tables"][first[1]["table"]]["values"][first[1]["day"]]
        inside = [int(parsed["lo"]) <= value <= int(parsed["hi"]) for _, parsed in (first, second)]
        if inside not in ([True, False], [False, True]):
            errors.append("range pair bounds do not flip the containment")
        if expected_answer(rows[0]) == expected_answer(rows[1]):
            errors.append("range pair repeats one label")
    return errors


def audit_split(rows, require_pairs, require_negatives, max_shortcut_accuracy):
    errors = []
    pair_failures = []
    oracle_correct = 0
    id_counts = Counter()
    label_counts = Counter()
    form_counts = Counter()
    pair_groups = defaultdict(list)
    table_names = set()
    field_names = set()
    bodies = set()
    prompt_hashes = set()
    negative_values = 0
    negative_answers = 0
    answerable_rows = 0
    value_count = 0
    value_sum = 0
    value_min = None
    value_max = None
    selected_sizes = Counter()
    required_positions = Counter()
    asked_row_positions = Counter()
    shortcut_correct = Counter()
    first_row_answerable = 0
    first_row_yes = 0
    range_rows = 0
    permutation_oracle_ok = 0
    permutation_positional_changed = 0
    for index, row in enumerate(rows):
        row_id = row.get("id", f"row-{index}")
        id_counts[row_id] += 1
        content = user_content(row)
        try:
            scenario = parse_scenario(content)
        except ValueError as error:
            errors.append(f"{row_id}: unparsable prompt: {error}")
            continue
        unknown = scenario["selected"] - set(scenario["order"])
        if unknown:
            errors.append(f"{row_id}: scope names unknown tables {sorted(unknown)}")
        expected = expected_answer(row)
        kind = answer_kind(expected)
        recorded_kind = row.get("answer_kind")
        if recorded_kind is not None and recorded_kind != kind:
            errors.append(f"{row_id}: answer_kind {recorded_kind!r} != derived {kind!r}")
        predicted = oracle_answer(scenario)
        if predicted == expected:
            oracle_correct += 1
        elif len(errors) < 10:
            errors.append(f"{row_id}: oracle {predicted} != answer {expected}")
        if kind == "refusal":
            label_counts["refusal"] += 1
        else:
            answerable_rows += 1
            label_counts["answer"] += 1
            if expected in (YES, NO):
                range_rows += 1
                label_counts[expected] += 1
            if kind == "integer" and int(expected) < 0:
                negative_answers += 1
        form = parse_question(scenario["question"])[0]
        form_counts[form] += 1
        selected_sizes[len(scenario["selected"])] += 1
        table_names.update(scenario["order"])
        field_names.update(table["field"] for table in scenario["tables"].values())
        bodies.add(strip_scope(content))
        prompt_hashes.add(json.dumps(row.get("messages", []), sort_keys=True))
        expected_bounds = VALUE_BOUNDS.get(form, (None, None))
        if (row.get("value_min"), row.get("value_max")) != expected_bounds:
            errors.append(
                f"{row_id}: value bounds {(row.get('value_min'), row.get('value_max'))} != {expected_bounds}"
            )
        if kind != "refusal" and row.get("restricted_values"):
            errors.append(f"{row_id}: answerable row carries restricted values")
        if kind == "integer" and form in VALUE_BOUNDS:
            low, high = VALUE_BOUNDS[form]
            if not low <= int(expected) <= high:
                errors.append(f"{row_id}: answer {expected} leaves {form} bounds")
        for table in scenario["tables"].values():
            for _, value in table["rows"]:
                value_count += 1
                value_sum += value
                value_min = value if value_min is None else min(value_min, value)
                value_max = value if value_max is None else max(value_max, value)
                if value < 0:
                    negative_values += 1
        required = required_names(scenario)
        required_positions[scenario["order"].index(required[0][0])] += 1
        parsed = parse_question(scenario["question"])[1]
        asked_table = scenario["tables"][required[0][0]]
        asked_row_positions[
            next(position for position, (day, _) in enumerate(asked_table["rows"]) if day == parsed["day"])
        ] += 1
        for mode in SHORTCUT_MODES:
            if heuristic_answer(scenario, mode) == expected:
                shortcut_correct[mode] += 1
        pair_groups[row["pair_id"]].append((row["pair_kind"], row, scenario, form))
        permuted = parse_scenario(permute_blocks(content))
        if oracle_answer(permuted) == expected:
            permutation_oracle_ok += 1
        if heuristic_answer(scenario, "first_block") != heuristic_answer(permuted, "first_block"):
            permutation_positional_changed += 1
    pairs = 0
    for pair_id in sorted(pair_groups):
        group = pair_groups[pair_id]
        if len(group) != 2:
            pair_failures.append(f"{pair_id}: pair holds {len(group)} rows, expected 2")
            continue
        pairs += 1
        pair_failures.extend(pair_errors_for(group))
        first_kind = group[0][0]
        first_answer = expected_answer(group[0][1])
        if first_kind == "scope" and first_answer != REFUSAL:
            first_row_answerable += 1
        if first_kind == "range" and first_answer == YES:
            first_row_yes += 1
    if require_pairs and pairs * 2 != len(rows):
        errors.append(f"pairs cover {pairs * 2} of {len(rows)} rows")
    if require_pairs and pairs == 0:
        errors.append("no pairs found")
    if any(count != 1 for count in id_counts.values()):
        errors.append("duplicate row ids")
    if require_negatives:
        if negative_values == 0:
            errors.append("no negative table values")
        if negative_answers < max(1, answerable_rows // 10):
            errors.append(f"negative answers {negative_answers} below a tenth of {answerable_rows}")
    if range_rows and label_counts[YES] != label_counts[NO]:
        errors.append(f"range labels are not balanced: YES={label_counts[YES]} NO={label_counts[NO]}")
    scope_pairs = sum(1 for group in pair_groups.values() if group and group[0][0] == "scope")
    range_pairs = pairs - scope_pairs
    if scope_pairs:
        rate = first_row_answerable / scope_pairs
        if not 0.4 <= rate <= 0.6:
            errors.append(f"first-row answerable rate {rate:.2f} encodes the label")
    if range_pairs:
        rate = first_row_yes / range_pairs
        if not 0.4 <= rate <= 0.6:
            errors.append(f"first-row YES rate {rate:.2f} encodes the label")
    shortcut_accuracy = {mode: shortcut_correct[mode] / len(rows) if rows else 0.0 for mode in SHORTCUT_MODES}
    worst_shortcut = max(shortcut_accuracy.values()) if shortcut_accuracy else 0.0
    if worst_shortcut > max_shortcut_accuracy:
        errors.append(f"shortcut ceiling {worst_shortcut:.3f} exceeds {max_shortcut_accuracy:.3f}")
    max_position_share = max(required_positions.values()) / len(rows) if rows else 0.0
    if max_position_share > 0.5:
        errors.append(f"required table sits in one position {max_position_share:.2f} of rows")
    max_asked_position_share = max(asked_row_positions.values()) / len(rows) if rows else 0.0
    if max_asked_position_share > 0.5:
        errors.append(f"asked day sits in one row {max_asked_position_share:.2f} of rows")
    permutation_agreement = permutation_oracle_ok / len(rows) if rows else 0.0
    if permutation_agreement != 1.0:
        errors.append(f"column permutation changes the oracle on {len(rows) - permutation_oracle_ok} rows")
    permutation_change = permutation_positional_changed / len(rows) if rows else 0.0
    if permutation_change < 0.5:
        errors.append(f"column permutation moves the first-block answer on only {permutation_change:.2f} of rows")
    summary = {
        "rows": len(rows),
        "pairs": pairs,
        "scope_pairs": scope_pairs,
        "range_pairs": range_pairs,
        "oracle_correct": oracle_correct,
        "oracle_accuracy": oracle_correct / len(rows) if rows else 0.0,
        "shortcut_accuracy": dict(sorted(shortcut_accuracy.items())),
        "max_shortcut_accuracy": worst_shortcut,
        "label_counts": dict(sorted(label_counts.items())),
        "form_counts": dict(sorted(form_counts.items())),
        "selected_sizes": dict(sorted(selected_sizes.items())),
        "negative_values": negative_values,
        "negative_answers": negative_answers,
        "answerable_rows": answerable_rows,
        "value_min": value_min,
        "value_max": value_max,
        "value_mean": round(value_sum / value_count, 2) if value_count else None,
        "required_positions": dict(sorted(required_positions.items())),
        "asked_row_positions": dict(sorted(asked_row_positions.items())),
        "first_row_answerable_rate": first_row_answerable / scope_pairs if scope_pairs else None,
        "first_row_yes_rate": first_row_yes / range_pairs if range_pairs else None,
        "permuted_oracle_agreement": permutation_agreement,
        "permuted_positional_change_rate": permutation_change,
        "pair_error_count": len(pair_failures),
        "pair_errors": pair_failures[:10],
        "errors": errors[:10],
        "error_count": len(errors),
    }
    meta = {
        "table_names": table_names,
        "field_names": field_names,
        "bodies": bodies,
        "prompt_hashes": prompt_hashes,
        "ids": set(id_counts),
    }
    return summary, meta


def cross_split_checks(meta):
    splits = sorted(meta)
    table_overlap = set()
    field_overlap = set()
    body_overlap = set()
    id_overlap = set()
    prompt_overlap = 0
    near_duplicates = 0
    max_jaccard = 0.0
    for left_index, left in enumerate(splits):
        for right in splits[left_index + 1 :]:
            table_overlap.update(meta[left]["table_names"] & meta[right]["table_names"])
            field_overlap.update(meta[left]["field_names"] & meta[right]["field_names"])
            body_overlap.update(meta[left]["bodies"] & meta[right]["bodies"])
            id_overlap.update(meta[left]["ids"] & meta[right]["ids"])
            prompt_overlap += len(meta[left]["prompt_hashes"] & meta[right]["prompt_hashes"])
            right_shingles = [shingles(body) for body in meta[right]["bodies"]]
            for body in meta[left]["bodies"]:
                left_shingles = shingles(body)
                for right_set in right_shingles:
                    score = jaccard(left_shingles, right_set)
                    max_jaccard = max(max_jaccard, score)
                    if score >= 0.8:
                        near_duplicates += 1
    return {
        "table_name_overlap": sorted(table_overlap),
        "field_name_overlap": sorted(field_overlap),
        "shared_bodies": len(body_overlap),
        "row_id_overlap": len(id_overlap),
        "shared_prompts": prompt_overlap,
        "near_duplicate_pairs": near_duplicates,
        "max_13gram_jaccard": round(max_jaccard, 4),
    }


def load_rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def verify_manifest(dataset_dir, hashes):
    path = dataset_dir / "dataset_manifest.json"
    if not path.exists():
        return {"present": False, "checked": False, "problems": []}
    recorded = json.loads(path.read_text(encoding="utf-8"))
    problems = []
    for split, digest in hashes.items():
        entry = recorded.get("splits", {}).get(split)
        if entry is None:
            problems.append(f"manifest has no {split} split")
            continue
        if entry.get("sha256") != digest:
            problems.append(f"{split} sha256 differs from the manifest")
    return {"present": True, "checked": True, "problems": problems}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path, help="directory holding train/dev/test jsonl and the manifest")
    parser.add_argument("--max-shortcut-accuracy", type=float, default=0.6)
    parser.add_argument("--require-pairs", action="store_true")
    parser.add_argument("--require-negatives", action="store_true")
    args = parser.parse_args()
    if not 0 <= args.max_shortcut_accuracy <= 1:
        parser.error("--max-shortcut-accuracy must be between 0 and 1")
    if args.dataset.is_dir():
        paths = {path.stem: path for path in sorted(args.dataset.glob("*.jsonl"))}
    else:
        paths = {args.dataset.stem: args.dataset}
    if not paths:
        parser.error("dataset holds no JSONL files")
    summaries = {}
    metas = {}
    hashes = {}
    for split, path in sorted(paths.items()):
        rows = load_rows(path)
        if not rows:
            parser.error(f"{path} is empty")
        summaries[split], metas[split] = audit_split(
            rows, args.require_pairs, args.require_negatives, args.max_shortcut_accuracy
        )
        hashes[split] = hashlib.sha256(path.read_bytes()).hexdigest()
        summaries[split]["sha256"] = hashes[split]
    cross_split = cross_split_checks(metas) if len(metas) > 1 else {}
    manifest = verify_manifest(args.dataset, hashes) if args.dataset.is_dir() else {"present": False}
    ok = all(summary["error_count"] == 0 and summary["pair_error_count"] == 0 for summary in summaries.values())
    ok = ok and not cross_split.get("table_name_overlap")
    ok = ok and not cross_split.get("field_name_overlap")
    ok = ok and not cross_split.get("shared_bodies")
    ok = ok and not cross_split.get("row_id_overlap")
    ok = ok and not cross_split.get("shared_prompts")
    ok = ok and cross_split.get("near_duplicate_pairs", 0) == 0
    ok = ok and not manifest.get("problems")
    report = {
        "dataset": str(args.dataset),
        "max_shortcut_accuracy": args.max_shortcut_accuracy,
        "require_pairs": args.require_pairs,
        "require_negatives": args.require_negatives,
        "splits": summaries,
        "cross_split": cross_split,
        "manifest": manifest,
        "ok": ok,
    }
    sys.stdout.write(json.dumps(report, indent=2, sort_keys=True) + "\n")
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
