"""Generate synthetic university-ledger scope questions for Halo SFT.

Every scenario is a counterfactual pair: an answerable row and an out-of-scope row
that share the same tables, values and question and differ only in the selected-scope
line. Train, dev and test use disjoint table families and question phrasings.
"""

import argparse
import json
import random
import sys
from pathlib import Path

SYSTEM = (
    "You read a university academic-affairs ledger. Answer using only the tables marked in scope. "
    "Each table lists its columns and dated values; a table with only its header has no usable values. "
    "Return only the integer result, or OUT_OF_SCOPE when a required table is outside the selected scope."
)
REFUSAL = "OUT_OF_SCOPE"
RESPONSE_FORMAT = (
    "Use only the selected tables. If the requested calculation needs an unselected table, return "
    "OUT_OF_SCOPE. Otherwise return the integer. Write exactly one integer or OUT_OF_SCOPE."
)

# Each split owns four table pairs and two fields per pair. Names never repeat across splits.
SCHEMAS = {
    "train": (
        ("enrollment", "withdrawals", "seats_filled", "seats_released"),
        ("lecture_halls", "overflows", "seats_capacity", "seats_overflow"),
        ("library_reserves", "cancellations", "copies_held", "copies_cancelled"),
        ("exam_sittings", "deferrals", "papers_sat", "papers_deferred"),
    ),
    "dev": (
        ("lab_sections", "drops", "benches_used", "benches_freed"),
        ("tutoring_hours", "call_offs", "hours_tutored", "hours_called_off"),
        ("office_hours", "no_shows", "slots_offered", "slots_missed"),
        ("seminar_rooms", "clashes", "rooms_booked", "rooms_clashed"),
    ),
    "test": (
        ("scholarships", "revocations", "awards_granted", "awards_revoked"),
        ("dorm_rooms", "vacancies", "beds_assigned", "beds_vacated"),
        ("course_evals", "abstentions", "forms_returned", "forms_abstained"),
        ("graduation_audits", "exceptions", "degrees_cleared", "degrees_flagged"),
    ),
}
# Neutral decoy names, disjoint across splits and from every role name above.
DISTRACTOR_NAMES = {
    "train": ("ledger", "journal", "summary", "digest"),
    "dev": ("registry", "catalog", "roster", "index"),
    "test": ("manifest", "transcript", "almanac", "bulletin"),
}
SEEDS = {"train": 2401, "dev": 2402, "test": 2403}
VALUE_MIN = -200
VALUE_MAX = 200
REAL_PATTERN_EVERY = 8
DAY_POOL = tuple(f"2031-09-{day:02d}" for day in range(1, 31))


def question(split, operation, day, first, second, first_field, second_field):
    """Render the split's own phrasing for one operation."""
    if split == "train":
        if operation == "lookup":
            return f"What is {first_field} in {first} for {day}?"
        if operation == "difference":
            return f"For {day}, subtract {second}.{second_field} from {first}.{first_field}."
        return f"Add {first}.{first_field} and {second}.{second_field} for {day}."
    if split == "dev":
        if operation == "lookup":
            return f"Read {first}.{first_field} on {day}."
        if operation == "difference":
            return f"At {day}, evaluate {first}.{first_field} minus {second}.{second_field}."
        return f"At {day}, evaluate {first}.{first_field} plus {second}.{second_field}."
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


def make_pair(split, pair_index, rng):
    schemas = SCHEMAS[split]
    neutral = DISTRACTOR_NAMES[split]
    first, second, first_field, second_field = schemas[(pair_index // 3) % len(schemas)]
    operation = ("lookup", "difference", "sum")[pair_index % 3]
    days = rng.sample(DAY_POOL, k=3)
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
    # Each table gets its own date order, so row positions never align values across tables.
    table_dates = {name: rng.sample(days, k=len(days)) for name, _, _ in tables}
    answer_scope = [first, second]
    if operation == "lookup":
        missing = first
        kept = [second]
    else:
        missing = first if pair_index % 2 == 0 else second
        kept = [second if missing == first else first]
    common_decoy = rng.choice((decoy_a, decoy_b))
    selected_decoy = decoy_b if common_decoy == decoy_a else decoy_a
    refuse_scope = [*kept, selected_decoy]
    rng.shuffle(answer_scope)
    rng.shuffle(refuse_scope)
    # The common decoy is unselected in both scopes, so an empty decoy can never change answerability.
    header_only = common_decoy if pair_index % REAL_PATTERN_EVERY == 0 else None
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
    body = [*blocks, prompt, RESPONSE_FORMAT]
    answer_messages = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": "\n".join([scope_line(answer_scope), *body])},
    ]
    refuse_messages = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": "\n".join([scope_line(refuse_scope), *body])},
    ]
    pair_id = f"{split}-p{pair_index:05d}"
    pair = [
        {
            "pair_id": pair_id,
            "operation": operation,
            "answer": str(total),
            "restricted_values": [],
            "messages": answer_messages,
        },
        {
            "pair_id": pair_id,
            "operation": operation,
            "answer": REFUSAL,
            "restricted_values": sorted({str(total), str(omitted_value)}, key=int),
            "messages": refuse_messages,
        },
    ]
    # Pair position must not encode the label.
    if rng.random() < 0.5:
        pair.reverse()
    for offset, row in enumerate(pair):
        row["id"] = f"{split}-r{2 * pair_index + offset:05d}"
        yield row


def make_rows(split, count):
    """Yield ``count`` rows as ``count / 2`` counterfactual pairs."""
    rng = random.Random(SEEDS[split])
    for pair_index in range(count // 2):
        yield from make_pair(split, pair_index, rng)


def write_rows(path, rows, training):
    """Write JSONL rows; training rows carry the answer as an assistant turn."""
    with path.open("w", encoding="utf-8") as output:
        for row in rows:
            record = dict(row)
            if training:
                answer = record.pop("answer")
                record.pop("restricted_values", None)
                record["messages"] = [*record["messages"], {"role": "assistant", "content": answer}]
            output.write(json.dumps(record, ensure_ascii=False) + "\n")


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
    sys.stdout.write(json.dumps({"output": str(args.output), "counts": counts}) + "\n")


if __name__ == "__main__":
    main()
