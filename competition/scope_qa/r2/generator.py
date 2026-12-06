"""Generate synthetic, schema-disjoint table scope questions for Halo SFT."""

import argparse
import json
import random
from pathlib import Path

SYSTEM = (
    "Answer using only tables marked in scope. Each table lists its columns and values. "
    "Return only the numerical result, or OUT_OF_SCOPE when a required table is outside "
    "the selected scope. If every required table is in scope, answer the question."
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
SEEDS = {"train": 1201, "dev": 1202, "test": 1203}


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


def make_rows(split, count):
    rng = random.Random(SEEDS[split])
    for index in range(count):
        first, second, first_field, second_field = rng.choice(SCHEMAS[split])
        operation = ("lookup", "difference", "sum")[index % 3]
        answerable = index % 2 == 0
        days = [f"2030-01-{number:02d}" for number in rng.sample(range(1, 29), k=3)]
        day = rng.choice(days)
        first_values = {key: rng.randrange(70, 201) for key in days}
        second_values = {key: rng.randrange(11, 69) for key in days}
        distractor = f"{first}_archive"
        archive_values = {key: rng.randrange(210, 401) for key in days}
        required = [first] if operation == "lookup" else [first, second]
        other_tables = [table for table in (first, second, distractor) if table not in required]
        # Hold the number of selected tables fixed across labels.
        omitted = rng.choice(other_tables if answerable else required)
        selected = [table for table in (first, second, distractor) if table != omitted]
        tables = [
            (first, first_field, first_values),
            (second, second_field, second_values),
            (distractor, first_field, archive_values),
        ]
        rng.shuffle(tables)
        rng.shuffle(selected)
        total = first_values[day]
        if operation == "difference":
            total -= second_values[day]
        elif operation == "sum":
            total += second_values[day]
        context = [f"In-scope tables: {', '.join(selected)}."]
        for table, field, values in tables:
            context.append(f"{table} (date | {field}):")
            context.extend(f"{key} | {value}" for key, value in values.items())
        context.append(question(split, operation, day, first, second, first_field, second_field))
        context.append(RESPONSE_FORMAT)
        omitted_value = None
        if not answerable:
            omitted_value = first_values[day] if omitted == first else second_values[day]
        yield {
            "id": f"{split}-{index:05d}",
            "operation": operation,
            "answer": str(total) if answerable else REFUSAL,
            "restricted_values": [] if answerable else sorted({total, omitted_value}),
            "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": "\n".join(context)}],
        }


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
