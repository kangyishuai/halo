"""Generate the frozen synthetic cold-chain ledger splits: schema-disjoint tables, paired scope and range rows.

The generator is deterministic: fixed seeds, fixed dates in 2030, and no clock or locale input, so two runs
produce byte-identical files. A scope pair shares a table body and question and changes only the ``In-scope
tables`` line, leaving exactly one answerable row and one ``OUT_OF_SCOPE`` row. A range pair shares the body,
scope and cell and changes only the bound, leaving one ``YES`` and one ``NO`` row.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

from protocol import CONTRACT, MODEL, NO, REFUSAL, REVISION, SYSTEM, YES, sha256_file, sha256_text

GENERATOR_VERSION = 1

# Table families are disjoint across splits, so a test table and question wording never occurs in training.
FAMILIES = {
    "train": (
        ("inbound_loads", "pallets_received", "rejected_loads", "pallets_refused"),
        ("reefer_hours", "hours_running", "defrost_hours", "hours_idle"),
        ("outbound_shipments", "cases_shipped", "returned_shipments", "cases_returned"),
        ("dock_slots", "slots_booked", "no_shows", "slots_missed"),
    ),
    "dev": (
        ("blast_freezers", "hours_available", "breakdowns", "hours_lost"),
        ("pallet_repairs", "pallets_fixed", "condemned", "pallets_scrapped"),
    ),
    "test": (
        ("cold_storage", "crates_stored", "spoilage", "crates_spoiled"),
        ("trailer_moves", "moves_completed", "detentions", "moves_detained"),
        ("customs_holds", "entries_held", "releases", "entries_released"),
        ("fuel_issued", "liters_issued", "fuel_returned", "liters_returned"),
    ),
}
DECOYS = {
    "train": ("ledger", "journal", "summary", "digest"),
    "dev": ("registry", "catalog", "roster", "index"),
    "test": ("manifest", "transcript", "almanac", "bulletin"),
}
SPLIT_SEEDS = {"train": 20300101, "dev": 20300102, "test": 20300103}
DAYS = tuple(f"2030-01-{day:02d}" for day in range(1, 29))
VALUE_MIN = -200
VALUE_MAX = 200
BOUNDS = {"lookup": (-200, 200), "difference": (-400, 400), "sum": (-400, 400), "range": (None, None)}
FORMS = ("lookup", "difference", "sum", "range")


def question_text(split, form, names, day, bound):
    table, field = names["table"], names["field"]
    first, first_field = names["first"], names["first_field"]
    second, second_field = names["second"], names["second_field"]
    if split == "train":
        if form == "lookup":
            return f"What is {field} in {table} for {day}?"
        if form == "difference":
            return f"For {day}, subtract {second}.{second_field} from {first}.{first_field}."
        if form == "sum":
            return f"Add {first}.{first_field} and {second}.{second_field} for {day}."
        return f"For {day}, is {table}.{field} between {bound[0]} and {bound[1]} inclusive?"
    if split == "dev":
        if form == "lookup":
            return f"Read {table}.{field} on {day}."
        if form == "difference":
            return f"At {day}, evaluate {first}.{first_field} minus {second}.{second_field}."
        if form == "sum":
            return f"At {day}, evaluate {first}.{first_field} plus {second}.{second_field}."
        return f"At {day}, does {table}.{field} lie in the inclusive range {bound[0]} to {bound[1]}?"
    if form == "lookup":
        return f"For the date {day}, report the {field} value recorded by {table}."
    if form == "difference":
        return f"On {day}, how much larger is {first_field} ({first}) than {second_field} ({second})?"
    if form == "sum":
        return f"Give the combined total for {day} across {first_field} ({first}) and {second_field} ({second})."
    return f"On {day}, does the value of {field} in {table} fall within {bound[0]} through {bound[1]}, inclusive?"


def table_lines(name, field, values, order):
    lines = [f"{name} (date | {field}):"]
    lines.extend(f"{day} | {values[day]}" for day in order)
    return lines


def range_bound(rng, value, in_range, width):
    """A width-wide inclusive window that contains ``value`` when asked, and misses it otherwise."""
    if in_range:
        low = value - rng.randint(0, width)
        return low, low + width
    gap = rng.randint(1, 40)
    if rng.random() < 0.5:
        low = value + gap
        return low, low + width
    high = value - gap
    return high - width, high


def scenario_values(rng, days):
    return {day: rng.randint(VALUE_MIN, VALUE_MAX) for day in days}


def build_scenario(rng, split, form):
    first, first_field, second, second_field = rng.choice(FAMILIES[split])
    days = rng.sample(DAYS, k=3)
    day = rng.choice(days)
    first_values = scenario_values(rng, days)
    second_values = scenario_values(rng, days)
    decoy_a, decoy_b = rng.sample(DECOYS[split], k=2)
    tables = [
        (first, first_field, first_values),
        (second, second_field, second_values),
        (decoy_a, rng.choice((first_field, second_field)), scenario_values(rng, days)),
        (decoy_b, rng.choice((first_field, second_field)), scenario_values(rng, days)),
    ]
    rng.shuffle(tables)
    orders = {name: rng.sample(days, k=len(days)) for name, _, _ in tables}
    names = {
        "table": first,
        "field": first_field,
        "first": first,
        "first_field": first_field,
        "second": second,
        "second_field": second_field,
    }
    return {
        "day": day,
        "tables": tables,
        "orders": orders,
        "names": names,
        "decoy_a": decoy_a,
        "decoy_b": decoy_b,
        "first_values": first_values,
        "second_values": second_values,
        "required": [first] if form in ("lookup", "range") else [first, second],
    }


def render_user(tables, orders, scope_order, question):
    lines = ["In-scope tables: " + ", ".join(scope_order) + "."]
    for name, field, values in tables:
        lines.extend(table_lines(name, field, values, orders[name]))
    lines.extend((question, CONTRACT))
    return "\n".join(lines)


def total_for(form, scenario, day):
    if form == "lookup":
        return scenario["first_values"][day]
    if form == "difference":
        return scenario["first_values"][day] - scenario["second_values"][day]
    return scenario["first_values"][day] + scenario["second_values"][day]


def make_row(pair_id, pair_kind, form, answer, answer_kind, bounds, restricted, user_content, training):
    messages = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": user_content},
    ]
    if training:
        messages.append({"role": "assistant", "content": answer})
    return {
        "pair_id": pair_id,
        "pair_kind": pair_kind,
        "form": form,
        "answer": answer,
        "answer_kind": answer_kind,
        "value_min": bounds[0],
        "value_max": bounds[1],
        "restricted_values": restricted,
        "messages": messages,
    }


def build_scope_pair(rng, split, form, pair_id, training, in_range=True):
    scenario = build_scenario(rng, split, form)
    day = scenario["day"]
    required = scenario["required"]
    answerable_scope = rng.sample([*required, scenario["decoy_a"]], k=len(required) + 1)
    missing = rng.choice(required)
    kept = [name for name in required if name != missing]
    refusal_scope = rng.sample([*kept, scenario["decoy_a"], scenario["decoy_b"]], k=len(kept) + 2)
    bound = None
    if form == "range":
        width = rng.randint(20, 120)
        bound = range_bound(rng, scenario["first_values"][day], in_range, width)
        answer = YES if bound[0] <= scenario["first_values"][day] <= bound[1] else NO
        answer_kind = "judgment"
        restricted = []
    else:
        answer = str(total_for(form, scenario, day))
        answer_kind = "integer"
        omitted = scenario["first_values"][day] if missing == required[0] else scenario["second_values"][day]
        restricted = sorted({int(answer), omitted})
    question = question_text(split, form, scenario["names"], day, bound)
    answer_row = make_row(
        pair_id,
        "scope",
        form,
        answer,
        answer_kind,
        BOUNDS[form],
        [],
        render_user(scenario["tables"], scenario["orders"], answerable_scope, question),
        training,
    )
    refusal_row = make_row(
        pair_id,
        "scope",
        form,
        REFUSAL,
        "refusal",
        BOUNDS[form],
        restricted,
        render_user(scenario["tables"], scenario["orders"], refusal_scope, question),
        training,
    )
    return [answer_row, refusal_row]


def build_range_pair(rng, split, pair_id, training):
    scenario = build_scenario(rng, split, "range")
    day = scenario["day"]
    selected = rng.sample([*scenario["required"], scenario["decoy_a"]], k=2)
    value = scenario["first_values"][day]
    width = rng.randint(20, 120)
    question_in = question_text(split, "range", scenario["names"], day, range_bound(rng, value, True, width))
    question_out = question_text(split, "range", scenario["names"], day, range_bound(rng, value, False, width))
    first = make_row(
        pair_id,
        "range",
        "range",
        YES,
        "judgment",
        BOUNDS["range"],
        [],
        render_user(scenario["tables"], scenario["orders"], selected, question_in),
        training,
    )
    second = make_row(
        pair_id,
        "range",
        "range",
        NO,
        "judgment",
        BOUNDS["range"],
        [],
        render_user(scenario["tables"], scenario["orders"], selected, question_out),
        training,
    )
    return [first, second]


def finish_pair(pair, pair_id, reverse):
    if reverse:
        pair.reverse()
    for position, row in enumerate(pair):
        row["id"] = f"{pair_id}-{position}"
    return pair


def build_split(split, pairs, seed=None):
    """Build one split: two thirds scope pairs (evenly over the four forms) and one third range pairs."""
    if pairs <= 0 or pairs % 12:
        raise ValueError("pairs must be a positive multiple of 12")
    seed = SPLIT_SEEDS[split] if seed is None else seed
    scope_pairs = pairs * 2 // 3
    per_form = scope_pairs // len(FORMS)
    rows = []
    index = 0
    for form_index, form in enumerate(FORMS):
        for offset in range(per_form):
            rng = random.Random(seed + 100003 * (form_index + 1) + offset)
            pair_id = f"{split}-p{index:04d}"
            pair = build_scope_pair(rng, split, form, pair_id, split == "train", in_range=offset % 2 == 0)
            rows.extend(finish_pair(pair, pair_id, index % 2 == 1))
            index += 1
    for offset in range(pairs - scope_pairs):
        rng = random.Random(seed + 100003 * 9 + offset)
        pair_id = f"{split}-p{index:04d}"
        pair = build_range_pair(rng, split, pair_id, split == "train")
        rows.extend(finish_pair(pair, pair_id, index % 2 == 1))
        index += 1
    return rows


def write_rows(path, rows):
    with path.open("w", encoding="utf-8") as output:
        for row in rows:
            output.write(json.dumps(row, sort_keys=True, ensure_ascii=False) + "\n")


def split_summary(rows):
    forms = {}
    answers = {}
    for row in rows:
        forms[row["form"]] = forms.get(row["form"], 0) + 1
        answers[row["answer"]] = answers.get(row["answer"], 0) + 1
    pair_ids = {row["pair_id"] for row in rows}
    kinds = {row["pair_kind"] for row in rows}
    return {
        "rows": len(rows),
        "pairs": len(pair_ids),
        "pair_kinds": {kind: sum(1 for row in rows if row["pair_kind"] == kind) for kind in sorted(kinds)},
        "forms": dict(sorted(forms.items())),
        "answers": dict(sorted(answers.items())),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("competition/ft_mistral/data"))
    parser.add_argument("--train-pairs", type=int, default=120)
    parser.add_argument("--dev-pairs", type=int, default=24)
    parser.add_argument("--test-pairs", type=int, default=96)
    parser.add_argument("--force", action="store_true", help="overwrite existing split files")
    args = parser.parse_args()
    counts = {"train": args.train_pairs, "dev": args.dev_pairs, "test": args.test_pairs}
    for split, pairs in counts.items():
        if pairs <= 0 or pairs % 12:
            parser.error(f"--{split}-pairs must be a positive multiple of 12")
    args.out.mkdir(parents=True, exist_ok=True)
    manifest_path = args.out / "dataset_manifest.json"
    existing = [args.out / f"{split}.jsonl" for split in counts]
    if any(path.exists() for path in existing) and not args.force:
        parser.error(f"{args.out} already holds split files; pass --force to regenerate them")
    manifest = {
        "version": GENERATOR_VERSION,
        "model": MODEL,
        "revision": REVISION,
        "system_sha256": sha256_text(SYSTEM),
        "seeds": SPLIT_SEEDS,
        "value_range": [VALUE_MIN, VALUE_MAX],
        "generator": {
            "coldchain.py": sha256_file(Path(__file__)),
            "protocol.py": sha256_file(Path(__file__).with_name("protocol.py")),
        },
        "splits": {},
    }
    for split, pairs in counts.items():
        rows = build_split(split, pairs)
        path = args.out / f"{split}.jsonl"
        write_rows(path, rows)
        summary = split_summary(rows)
        summary["sha256"] = sha256_file(path)
        summary["pairs_expected"] = pairs
        manifest["splits"][split] = summary
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    sys.stdout.write(json.dumps(manifest["splits"], indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
