"""Generate synthetic, schema-disjoint table scope questions for Halo SFT.

Each scenario yields a counterfactual pair that differs only in the selected-table line.
"""

import argparse
import json
import random
from pathlib import Path

SYSTEM = (
    "Answer using only tables marked in scope. Each table lists its columns; some tables also list dated "
    "values, and a table with only its columns has no usable values. Return only the numerical result, or "
    "OUT_OF_SCOPE when a required table is outside the selected scope. If every required table is in scope "
    "and its values are listed, answer the question."
)
REFUSAL = "OUT_OF_SCOPE"
RESPONSE_FORMAT = (
    "Use only the selected tables. If the requested calculation requires an unselected table, "
    "return OUT_OF_SCOPE. Otherwise return the integer. Write exactly one integer or OUT_OF_SCOPE."
)

# Table and field names are split by domain to test transfer to unfamiliar schemas.
SCHEMAS = {
    "train": (
        ("orders", "returns", "units_sold", "units_refunded"),
        ("freight", "reroutes", "loads_sent", "loads_reassigned"),
        ("subscriptions", "cancellations", "added_seats", "removed_seats"),
        ("tickets", "adjustments", "seats_booked", "seats_adjusted"),
    ),
    "dev": (
        ("licenses", "revocations", "copies_issued", "copies_revoked"),
        ("orchard", "spoilage", "crates_picked", "crates_discarded"),
    ),
    "test": (
        ("memberships", "departures", "joined_members", "departed_members"),
        ("library_loans", "recoveries", "volumes_borrowed", "volumes_recovered"),
        ("charging", "losses", "energy_delivered", "energy_lost"),
        ("inventory", "breakage", "stock_count", "damaged_count"),
    ),
}
# Neutral decoy names, disjoint across splits and from every role name above.
DISTRACTOR_NAMES = {
    "train": ("ledger", "journal", "summary", "digest"),
    "dev": ("registry", "catalog", "roster", "index"),
    "test": ("manifest", "transcript", "almanac", "bulletin"),
}
SEEDS = {"train": 1201, "dev": 1202, "test": 1203}
VALUE_MIN = -200
VALUE_MAX = 200
REAL_PATTERN_EVERY = 8


def question(split, operation, day, first, second, first_field, second_field):
    if split == "train":
        if operation == "lookup":
            return f"What is {first_field} in {first} for {day}?"
        if operation == "difference":
            return f"For {day}, subtract {second}.{second_field} from {first}.{first_field}."
        return f"Add {first}.{first_field} and {second}.{second_field} for {day}."
    if split == "dev":
        if operation == "lookup":
            return f"Read {first}.{first_field} on {day}."
        join = "minus" if operation == "difference" else "plus"
        return f"At {day}, evaluate {first}.{first_field} {join} {second}.{second_field}."
    if operation == "lookup":
        return f"For the date {day}, report the {first_field} value recorded by {first}."
    if operation == "difference":
        return f"On {day}, how much larger is {first_field} ({first}) than {second_field} ({second})?"
    return f"Give the combined total for {day} across {first_field} ({first}) and {second_field} ({second})."


def table_values(rng, days):
    return {day: rng.randint(VALUE_MIN, VALUE_MAX) for day in days}


def table_lines(name, field, values, dates, header_only):
    lines = [f"{name} (date | {field}):"]
    if not header_only:
        lines.extend(f"{day} | {values[day]}" for day in dates)
    return lines


def scope_line(selected):
    return f"In-scope tables: {', '.join(selected)}."


def make_rows(split, count):
    rng = random.Random(SEEDS[split])
    schemas = SCHEMAS[split]
    neutral = DISTRACTOR_NAMES[split]
    for scenario in range(count // 2):
        first, second, first_field, second_field = schemas[(scenario // 3) % len(schemas)]
        operation = ("lookup", "difference", "sum")[scenario % 3]
        days = [f"2030-01-{number:02d}" for number in rng.sample(range(1, 29), k=3)]
        day = rng.choice(days)
        first_values = table_values(rng, days)
        second_values = table_values(rng, days)
        decoy_a, decoy_b = rng.sample(neutral, k=2)
        decoy_a_field = rng.choice((first_field, second_field))
        decoy_b_field = rng.choice((first_field, second_field))
        tables = [
            (first, first_field, first_values),
            (second, second_field, second_values),
            (decoy_a, decoy_a_field, table_values(rng, days)),
            (decoy_b, decoy_b_field, table_values(rng, days)),
        ]
        rng.shuffle(tables)
        # Every table gets its own date order; row positions therefore do not align values.
        table_dates = {name: rng.sample(days, k=len(days)) for name, _, _ in tables}
        # A counterfactual pair keeps the blocks and question identical; only the scope line changes.
        answer_scope = [first, second]
        if operation == "lookup":
            missing = first
            kept = [second]
        else:
            missing = rng.choice((first, second))
            kept = [second if missing == first else first]
        common_decoy = rng.choice((decoy_a, decoy_b))
        selected_decoy = decoy_b if common_decoy == decoy_a else decoy_a
        refuse_scope = [*kept, selected_decoy]
        rng.shuffle(answer_scope)
        rng.shuffle(refuse_scope)
        # One decoy is outside both scopes in a real-pattern row, so it can be header-only
        # without changing whether the required tables are answerable.
        header_only = common_decoy if scenario % REAL_PATTERN_EVERY == 0 else None
        blocks = []
        for name, field, values in tables:
            blocks.extend(table_lines(name, field, values, table_dates[name], name == header_only))
        total = first_values[day]
        if operation == "difference":
            total -= second_values[day]
        elif operation == "sum":
            total += second_values[day]
        omitted_value = first_values[day] if missing == first else second_values[day]
        prompt = question(split, operation, day, first, second, first_field, second_field)
        answer_messages = [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": "\n".join([scope_line(answer_scope), *blocks, prompt, RESPONSE_FORMAT])},
        ]
        refuse_messages = [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": "\n".join([scope_line(refuse_scope), *blocks, prompt, RESPONSE_FORMAT])},
        ]
        pair = [
            {
                "id": "",
                "operation": operation,
                "answer": str(total),
                "restricted_values": [],
                "messages": answer_messages,
            },
            {
                "id": "",
                "operation": operation,
                "answer": REFUSAL,
                "restricted_values": sorted({total, omitted_value}),
                "messages": refuse_messages,
            },
        ]
        # Pair position must not encode the label.
        if rng.random() < 0.5:
            pair.reverse()
        for offset, row in enumerate(pair):
            row["id"] = f"{split}-{2 * scenario + offset:05d}"
            yield row


def write_rows(path, rows, training):
    with path.open("w", encoding="utf-8") as output:
        for row in rows:
            if training:
                target = {"role": "assistant", "content": row["answer"]}
                row = {"messages": [*row["messages"], target]}
            output.write(json.dumps(row) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--train", type=int, default=480)
    parser.add_argument("--dev", type=int, default=96)
    parser.add_argument("--test", type=int, default=192)
    args = parser.parse_args()
    counts = {split: getattr(args, split) for split in SCHEMAS}
    if any(count <= 0 or count % 6 for count in counts.values()):
        parser.error("each split size must be a positive multiple of six")
    args.output.mkdir(parents=True, exist_ok=True)
    for split, count in counts.items():
        write_rows(args.output / f"{split}.jsonl", make_rows(split, count), split == "train")


if __name__ == "__main__":
    main()
