"""Deterministic record-evidence QA corpus for Halo SFT.

A row pairs short fictional JSON records with a closed-form numeric question. The
target cites every record that supports the number, or answers INSUFFICIENT when a
required record or field is absent, or two records with the same id disagree.
Counterfactual rows share a question and differ by one structurally checked edit.
"""

from __future__ import annotations

import copy
import json
import math
import random
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

DEFAULT_SEED = 20261210
SPLIT_SEEDS = {"train": DEFAULT_SEED, "dev": DEFAULT_SEED + 1, "test": DEFAULT_SEED + 2}
SPLIT_FAMILIES = {
    "train": ("ledger", "manifest"),
    "dev": ("roster", "sections"),
    "test": ("signal", "pairwise"),
}
INSUFFICIENT = "INSUFFICIENT"
NO_CITATIONS = "NONE"
ANSWER_FORMAT = "CITE: <record ids|NONE>\nANSWER: <integer|INSUFFICIENT>"
SYSTEM_PROMPT = (
    "You answer questions about short fictional JSON records. Use only the records in the user message. "
    "Cite every record you use, by id, in the CITE line. If a requested record or field is absent, or two "
    "records share an id and disagree, answer INSUFFICIENT with CITE: NONE. Reply with exactly two lines:\n"
    "CITE: <comma-separated ids, or NONE>\nANSWER: <integer, or INSUFFICIENT>"
)
OPERATIONS = ("lookup", "difference", "sum")
LEDGER_SLOTS = ("crates", "rejects")
MANIFEST_ITEMS = (("crate units", "crate"), ("pallet units", "pallet"))
ROSTER_SITES = (("north hours", "north"), ("south hours", "south"))
SECTION_AREAS = (("intake crates", "intake"), ("outflow crates", "outflow"))
SIGNAL_TICKS = (("tick 1 level", 1), ("tick 2 level", 2))
GAUGE_PHASES = (("before reading", "before"), ("after reading", "after"))


@dataclass(frozen=True)
class Family:
    """One record structure; a family belongs to exactly one split."""

    name: str
    prefix: str
    kind: str
    slots: tuple[str, str]
    build: Callable[[str, Mapping[str, int]], dict]
    read: Callable[[dict, str], int | None]
    values: Callable[[dict], dict[str, int]]


def build_ledger(record_id: str, values: Mapping[str, int]) -> dict:
    """Build a flat ledger record with a key/value totals map."""
    return {
        "id": record_id,
        "kind": "ledger",
        "counts": {slot: values[slot] for slot in LEDGER_SLOTS if slot in values},
    }


def read_ledger(record: dict, slot: str) -> int | None:
    """Read one ledger slot, or None when the key is absent."""
    return record["counts"].get(slot)


def values_ledger(record: dict) -> dict[str, int]:
    """Return the present ledger slots."""
    return dict(record["counts"])


def build_manifest(record_id: str, values: Mapping[str, int]) -> dict:
    """Build a manifest record as a list of item rows."""
    items = [{"item": item, "units": values[slot]} for slot, item in MANIFEST_ITEMS if slot in values]
    return {"id": record_id, "kind": "manifest", "items": items}


def read_manifest(record: dict, slot: str) -> int | None:
    """Read one manifest item's units, or None when the item is absent."""
    item = dict(MANIFEST_ITEMS)[slot]
    for row in record["items"]:
        if row["item"] == item:
            return row["units"]
    return None


def values_manifest(record: dict) -> dict[str, int]:
    """Return present manifest slots keyed by their question phrase."""
    by_item = {item: slot for slot, item in MANIFEST_ITEMS}
    return {by_item[row["item"]]: row["units"] for row in record["items"]}


def build_roster(record_id: str, values: Mapping[str, int]) -> dict:
    """Build a roster record as a list of site rows."""
    rows = [{"site": site, "hours": values[slot]} for slot, site in ROSTER_SITES if slot in values]
    return {"id": record_id, "kind": "roster", "rows": rows}


def read_roster(record: dict, slot: str) -> int | None:
    """Read one roster site's hours, or None when the site is absent."""
    site = dict(ROSTER_SITES)[slot]
    for row in record["rows"]:
        if row["site"] == site:
            return row["hours"]
    return None


def values_roster(record: dict) -> dict[str, int]:
    """Return present roster slots keyed by their question phrase."""
    by_site = {site: slot for slot, site in ROSTER_SITES}
    return {by_site[row["site"]]: row["hours"] for row in record["rows"]}


def build_sections(record_id: str, values: Mapping[str, int]) -> dict:
    """Build a record with one nested section per present slot."""
    sections = {area: {"crates": values[slot]} for slot, area in SECTION_AREAS if slot in values}
    return {"id": record_id, "kind": "store", "sections": sections}


def read_sections(record: dict, slot: str) -> int | None:
    """Read one nested section value, or None when the section is absent."""
    area = dict(SECTION_AREAS)[slot]
    section = record["sections"].get(area)
    return None if section is None else section.get("crates")


def values_sections(record: dict) -> dict[str, int]:
    """Return present section slots keyed by their question phrase."""
    by_area = {area: slot for slot, area in SECTION_AREAS}
    return {
        by_area[area]: section["crates"]
        for area, section in record["sections"].items()
        if area in by_area and "crates" in section
    }


def build_signal(record_id: str, values: Mapping[str, int]) -> dict:
    """Build a signal record as a list of ordered samples."""
    samples = [{"tick": tick, "level": values[slot]} for slot, tick in SIGNAL_TICKS if slot in values]
    return {"id": record_id, "kind": "signal", "samples": samples}


def read_signal(record: dict, slot: str) -> int | None:
    """Read one signal sample, or None when the tick is absent."""
    tick = dict(SIGNAL_TICKS)[slot]
    for sample in record["samples"]:
        if sample["tick"] == tick:
            return sample["level"]
    return None


def values_signal(record: dict) -> dict[str, int]:
    """Return present signal slots keyed by their question phrase."""
    by_tick = {tick: slot for slot, tick in SIGNAL_TICKS}
    return {by_tick[sample["tick"]]: sample["level"] for sample in record["samples"] if sample["tick"] in by_tick}


def build_pairwise(record_id: str, values: Mapping[str, int]) -> dict:
    """Build a record with paired before/after observations."""
    observations = [{"phase": phase, "reading": values[slot]} for slot, phase in GAUGE_PHASES if slot in values]
    return {"id": record_id, "kind": "gauge", "observations": observations}


def read_pairwise(record: dict, slot: str) -> int | None:
    """Read one gauge phase, or None when the phase is absent."""
    phase = dict(GAUGE_PHASES)[slot]
    for observation in record["observations"]:
        if observation["phase"] == phase:
            return observation["reading"]
    return None


def values_pairwise(record: dict) -> dict[str, int]:
    """Return present gauge slots keyed by their question phrase."""
    by_phase = {phase: slot for slot, phase in GAUGE_PHASES}
    return {
        by_phase[observation["phase"]]: observation["reading"]
        for observation in record["observations"]
        if observation["phase"] in by_phase
    }


FAMILIES = (
    Family("ledger", "L", "ledger", LEDGER_SLOTS, build_ledger, read_ledger, values_ledger),
    Family(
        "manifest",
        "M",
        "manifest",
        tuple(slot for slot, _ in MANIFEST_ITEMS),
        build_manifest,
        read_manifest,
        values_manifest,
    ),
    Family("roster", "R", "roster", tuple(slot for slot, _ in ROSTER_SITES), build_roster, read_roster, values_roster),
    Family(
        "sections",
        "S",
        "store",
        tuple(slot for slot, _ in SECTION_AREAS),
        build_sections,
        read_sections,
        values_sections,
    ),
    Family("signal", "G", "signal", tuple(slot for slot, _ in SIGNAL_TICKS), build_signal, read_signal, values_signal),
    Family(
        "pairwise",
        "P",
        "gauge",
        tuple(slot for slot, _ in GAUGE_PHASES),
        build_pairwise,
        read_pairwise,
        values_pairwise,
    ),
)
FAMILIES_BY_NAME = {family.name: family for family in FAMILIES}


@dataclass(frozen=True)
class Term:
    """One record id plus one slot that contributes to the numeric answer."""

    record_id: str
    slot: str


@dataclass(frozen=True)
class Query:
    """A lookup, sum or difference over explicit record slots."""

    op: str
    terms: tuple[Term, ...]


@dataclass(frozen=True)
class Label:
    """The deterministic answer and the citations that support it."""

    status: str
    answer: int | None
    citations: tuple[str, ...]
    reason: str | None


@dataclass(frozen=True)
class Scenario:
    """Records plus the query that is asked of them."""

    family: Family
    records: list[dict]
    query: Query
    label: Label
    edit: dict | None = None


class IdPool:
    """A deterministic supply of five-digit record ids for one family and split."""

    def __init__(self, prefix: str, rng: random.Random, count: int) -> None:
        self.prefix = prefix
        self._present = iter(rng.sample(range(10000, 90000), count))

    def next(self) -> str:
        """Return an id that may be assigned to a rendered record."""
        return f"{self.prefix}-{next(self._present):05d}"


def question_text(family: Family, query: Query) -> str:
    """Render the one-sentence question for a query."""
    phrases = [f"the {term.slot} recorded in {family.kind} {term.record_id}" for term in query.terms]
    if query.op == "lookup":
        return f"What is {phrases[0]}?"
    if query.op == "sum":
        return f"Add {phrases[0]} to {phrases[1]}."
    if query.op == "difference":
        return f"Subtract {phrases[1]} from {phrases[0]}."
    raise ValueError(f"unknown operation {query.op!r}")


def solve(family: Family, records: Sequence[dict], query: Query) -> Label:
    """Recompute a label from records and a query; the only source of truth for a row."""
    values = []
    for term in query.terms:
        matches = [record for record in records if record["id"] == term.record_id]
        if not matches:
            return Label("insufficient", None, (), "missing_record")
        extracted = [family.read(record, term.slot) for record in matches]
        if any(value is None for value in extracted):
            if len(extracted) > 1 and any(value is not None for value in extracted):
                return Label("insufficient", None, (), "conflict")
            return Label("insufficient", None, (), "missing_field")
        if len(set(extracted)) > 1:
            return Label("insufficient", None, (), "conflict")
        values.append(extracted[0])
    if query.op == "lookup":
        answer = values[0]
    elif query.op == "sum":
        answer = values[0] + values[1]
    elif query.op == "difference":
        answer = values[0] - values[1]
    else:
        raise ValueError(f"unknown operation {query.op!r}")
    citations = tuple(sorted({term.record_id for term in query.terms}))
    return Label("answer", answer, citations, None)


def query_to_dict(query: Query) -> dict:
    """Serialize a query for the row metadata."""
    return {"op": query.op, "terms": [{"record_id": term.record_id, "slot": term.slot} for term in query.terms]}


def query_from_dict(data: Mapping[str, Any]) -> Query:
    """Read a query back from row metadata."""
    return Query(data["op"], tuple(Term(term["record_id"], term["slot"]) for term in data["terms"]))


def label_to_dict(label: Label) -> dict:
    """Serialize a label for scoring and inspection."""
    return {
        "status": label.status,
        "answer": label.answer,
        "citations": list(label.citations),
        "reason": label.reason,
    }


def label_from_dict(data: Mapping[str, Any]) -> Label:
    """Read a label back from row metadata."""
    return Label(data["status"], data["answer"], tuple(data["citations"]), data["reason"])


def target_from_label(label: Label) -> str:
    """Render the exact assistant target for a label."""
    if label.status == "insufficient":
        return f"CITE: {NO_CITATIONS}\nANSWER: {INSUFFICIENT}"
    return f"CITE: {', '.join(label.citations)}\nANSWER: {label.answer}"


def render_prompt(records: Sequence[dict], question: str) -> str:
    """Render the user turn: sorted-key JSON records plus the question."""
    lines = [json.dumps(record, sort_keys=True, separators=(",", ":")) for record in records]
    return "\n".join(["Records:", *lines, "", f"Question: {question}", "", "Reply with the two lines only."])


def row_messages(records: Sequence[dict], question: str, label: Label) -> list[dict]:
    """Build the Halo SFT chat turns for a row."""
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": render_prompt(records, question)},
        {"role": "assistant", "content": target_from_label(label)},
    ]


def extract_question(content: str) -> str:
    """Read the question line from a rendered user turn."""
    for line in content.splitlines():
        if line.startswith("Question: "):
            return line[len("Question: ") :]
    raise ValueError("user turn has no question line")


def extract_records(content: str) -> list[dict]:
    """Read the JSON record lines from a rendered user turn."""
    lines = content.splitlines()
    try:
        start = lines.index("Records:") + 1
    except ValueError as error:
        raise ValueError("user turn has no records block") from error
    records = []
    for line in lines[start:]:
        if line.startswith("{"):
            records.append(json.loads(line))
        elif line.startswith("Question: "):
            break
    return records


def _copy(records: Sequence[dict]) -> list[dict]:
    return copy.deepcopy(list(records))


def _record_values(family: Family, record: dict) -> dict[str, int]:
    return dict(family.values(record))


def _reject_unknown_record(family: Family, records: Sequence[dict], record_id: str) -> int:
    for index, record in enumerate(records):
        if record["id"] == record_id:
            return index
    raise ValueError(f"{family.name} has no record {record_id!r}")


def remove_slot(family: Family, records: Sequence[dict], record_id: str, slot: str) -> list[dict]:
    """Return a copy with one slot removed from the first record with record_id."""
    output = _copy(records)
    index = _reject_unknown_record(family, output, record_id)
    values = _record_values(family, output[index])
    if slot not in values:
        raise ValueError(f"{family.name} record {record_id!r} has no slot {slot!r}")
    del values[slot]
    output[index] = family.build(record_id, values)
    return output


def remove_record(records: Sequence[dict], record_id: str) -> list[dict]:
    """Return a copy without every record whose id is record_id."""
    output = [record for record in records if record["id"] != record_id]
    if len(output) == len(records):
        raise ValueError(f"no record {record_id!r} to remove")
    return output


def shift_slot(family: Family, records: Sequence[dict], record_id: str, slot: str, delta: int) -> list[dict]:
    """Return a copy with one slot shifted by delta in the first matching record."""
    output = _copy(records)
    index = _reject_unknown_record(family, output, record_id)
    values = _record_values(family, output[index])
    if slot not in values:
        raise ValueError(f"{family.name} record {record_id!r} has no slot {slot!r}")
    values[slot] += delta
    output[index] = family.build(record_id, values)
    return output


def shift_record_at(family: Family, records: Sequence[dict], index: int, slot: str, delta: int) -> list[dict]:
    """Return a copy with one slot shifted by delta at an explicit record index."""
    output = _copy(records)
    record = output[index]
    values = _record_values(family, record)
    if slot not in values:
        raise ValueError(f"{family.name} record at index {index} has no slot {slot!r}")
    values[slot] += delta
    output[index] = family.build(record["id"], values)
    return output


def add_conflict(
    family: Family, records: Sequence[dict], record_id: str, slot: str, delta: int
) -> tuple[list[dict], int, int]:
    """Append a duplicate id carrying a different slot value; return records, index, old value."""
    output = _copy(records)
    index = _reject_unknown_record(family, output, record_id)
    values = _record_values(family, output[index])
    if slot not in values:
        raise ValueError(f"{family.name} record {record_id!r} has no slot {slot!r}")
    old_value = values[slot]
    values[slot] = old_value + delta
    output.append(family.build(record_id, values))
    return output, len(output) - 1, old_value


def _values_for(family: Family, rng: random.Random) -> dict[str, int]:
    return {slot: rng.randint(2, 99) for slot in family.slots}


def make_answerable(family: Family, op: str, rng: random.Random, ids: IdPool) -> Scenario:
    """Build a scenario whose terms all resolve, plus one or two distinct distractors."""
    term_count = 1 if op == "lookup" else 2
    term_ids: list[str] = []
    while len(term_ids) < term_count:
        candidate = ids.next()
        if candidate not in term_ids:
            term_ids.append(candidate)
    terms = tuple(Term(record_id, rng.choice(family.slots)) for record_id in term_ids)
    records = [family.build(record_id, _values_for(family, rng)) for record_id in term_ids]
    used = set(term_ids)
    for _ in range(rng.choice((1, 2))):
        distractor_id = ids.next()
        while distractor_id in used:
            distractor_id = ids.next()
        used.add(distractor_id)
        records.append(family.build(distractor_id, _values_for(family, rng)))
    rng.shuffle(records)
    query = Query(op, terms)
    label = solve(family, records, query)
    if label.status != "answer":
        raise AssertionError(f"answerable {family.name} scenario resolved to {label.reason}")
    return Scenario(family, records, query, label)


def _scenario(family: Family, query: Query, records: list[dict], edit: dict | None) -> Scenario:
    return Scenario(family, records, query, solve(family, records, query), edit)


def _sufficiency_pair(family: Family, op: str, rng: random.Random, ids: IdPool) -> list[tuple[str, Scenario]]:
    base = make_answerable(family, op, rng, ids)
    if rng.random() < 0.7:
        term = rng.choice(base.query.terms)
        records = remove_slot(family, base.records, term.record_id, term.slot)
        edit = {"kind": "remove_slot", "record_id": term.record_id, "slot": term.slot}
    else:
        term = rng.choice(base.query.terms)
        records = remove_record(base.records, term.record_id)
        edit = {"kind": "remove_record", "record_id": term.record_id}
    negative = _scenario(family, base.query, records, edit)
    if negative.label.status != "insufficient":
        raise AssertionError("sufficiency counterfactual stayed answerable")
    return [("base", base), ("counterfactual", negative)]


def _restore_pair(family: Family, op: str, rng: random.Random, ids: IdPool) -> list[tuple[str, Scenario]]:
    full = make_answerable(family, op, rng, ids)
    term = rng.choice(full.query.terms)
    if rng.random() < 0.5:
        records = remove_record(full.records, term.record_id)
        edit = {"kind": "remove_record", "record_id": term.record_id}
    else:
        records = remove_slot(family, full.records, term.record_id, term.slot)
        edit = {"kind": "remove_slot", "record_id": term.record_id, "slot": term.slot}
    negative = _scenario(family, full.query, records, edit)
    if negative.label.status != "insufficient":
        raise AssertionError("restore counterfactual stayed answerable")
    return [("counterfactual", negative), ("base", full)]


def _value_shift_pair(family: Family, op: str, rng: random.Random, ids: IdPool) -> list[tuple[str, Scenario]]:
    base = make_answerable(family, op, rng, ids)
    term = rng.choice(base.query.terms)
    delta = rng.randint(1, 30)
    records = shift_slot(family, base.records, term.record_id, term.slot, delta)
    shifted = _scenario(
        family,
        base.query,
        records,
        {"kind": "shift_value", "record_id": term.record_id, "slot": term.slot, "delta": delta},
    )
    if shifted.label.status != "answer" or shifted.label.answer == base.label.answer:
        raise AssertionError("value shift did not change the answer")
    if shifted.label.citations != base.label.citations:
        raise AssertionError("value shift changed the citations")
    return [("base", base), ("counterfactual", shifted)]


def _conflict_shift_pair(family: Family, op: str, rng: random.Random, ids: IdPool) -> list[tuple[str, Scenario]]:
    base = make_answerable(family, op, rng, ids)
    term = rng.choice(base.query.terms)
    records, index, old_value = add_conflict(family, base.records, term.record_id, term.slot, rng.randint(1, 20))
    conflicted = _scenario(
        family,
        base.query,
        records,
        {"kind": "add_conflict", "record_id": term.record_id, "slot": term.slot, "value": old_value},
    )
    if conflicted.label.status != "insufficient" or conflicted.label.reason != "conflict":
        raise AssertionError("duplicate record did not produce a conflict")
    delta = rng.randint(1, 20)
    shifted_records = shift_record_at(family, records, index, term.slot, delta)
    shifted = _scenario(
        family,
        base.query,
        shifted_records,
        {
            "kind": "shift_conflict",
            "record_id": term.record_id,
            "record_index": index,
            "slot": term.slot,
            "delta": delta,
        },
    )
    if shifted.label.status != "insufficient" or shifted.label.reason != "conflict":
        raise AssertionError("conflict shift stopped being a conflict")
    return [("base", conflicted), ("counterfactual", shifted)]


PAIR_BUILDERS = {
    "sufficiency": _sufficiency_pair,
    "restore": _restore_pair,
    "value_shift": _value_shift_pair,
    "conflict_shift": _conflict_shift_pair,
}


def split_seed(split: str, seed: int) -> int:
    """Derive the split seed; the default reproduces the published split seeds exactly."""
    if split not in SPLIT_FAMILIES:
        raise ValueError(f"unknown split {split!r}")
    if seed == DEFAULT_SEED:
        return SPLIT_SEEDS[split]
    return seed + {"train": 0, "dev": 1, "test": 2}[split]


def pair_kind_plan(count: int) -> list[str]:
    """Return a balanced pair-kind plan; value and conflict counts stay equal."""
    if count < 2:
        raise ValueError("a split needs at least two pairs")
    value = round(count * 0.15)
    conflict = value
    sufficiency = round(count * 0.40)
    restore = count - sufficiency - value - conflict
    if restore < 0:
        raise ValueError(f"cannot balance {count} pairs")
    return (
        ["sufficiency"] * sufficiency + ["restore"] * restore + ["value_shift"] * value + ["conflict_shift"] * conflict
    )


def operation_plan(count: int) -> list[str]:
    """Return a balanced lookup/difference/sum plan."""
    return [OPERATIONS[index % len(OPERATIONS)] for index in range(count)]


def _make_row(
    split: str,
    family: Family,
    pair_kind: str,
    pair_role: str,
    scenario: Scenario,
) -> dict:
    question = question_text(family, scenario.query)
    label = solve(family, scenario.records, scenario.query)
    return {
        "id": "",
        "split": split,
        "family": family.name,
        "pair_id": "",
        "pair_role": pair_role,
        "pair_kind": pair_kind,
        "operation": scenario.query.op,
        "messages": row_messages(scenario.records, question, label),
        "label": label_to_dict(label),
        "query": query_to_dict(scenario.query),
        "records": scenario.records,
        "edit": scenario.edit,
    }


def generate_split(split: str, rows: int, seed: int) -> list[dict]:
    """Generate one split; families and pair kinds are isolated and balanced."""
    if split not in SPLIT_FAMILIES:
        raise ValueError(f"unknown split {split!r}")
    families = SPLIT_FAMILIES[split]
    if rows % (2 * len(families)):
        raise ValueError(f"{split} rows must be a multiple of {2 * len(families)}")
    per_family_rows = rows // len(families)
    per_family_pairs = per_family_rows // 2
    current_seed = split_seed(split, seed)
    family_pairs: dict[str, list[list[dict]]] = {}
    for family_name in families:
        family = FAMILIES_BY_NAME[family_name]
        rng = random.Random(f"{current_seed}:{family.name}")
        kinds = pair_kind_plan(per_family_pairs)
        operations = operation_plan(per_family_pairs)
        rng.shuffle(kinds)
        rng.shuffle(operations)
        ids = IdPool(family.prefix, rng, per_family_pairs * 10)
        pairs = []
        for kind, operation in zip(kinds, operations, strict=True):
            scenarios = PAIR_BUILDERS[kind](family, operation, rng, ids)
            rng.shuffle(scenarios)
            pairs.append([_make_row(split, family, kind, role, scenario) for role, scenario in scenarios])
        family_pairs[family.name] = pairs
    output = []
    for pair_index in range(per_family_pairs):
        for family_name in families:
            output.extend(family_pairs[family_name][pair_index])
    for index, row in enumerate(output):
        row["id"] = f"{split}-{index:05d}"
        row["pair_id"] = f"{split}-p{index // 2:04d}"
    return output


def _diff_record(family: Family, left: dict, right: dict) -> dict:
    if left["id"] != right["id"]:
        return {"change": "replace_record"}
    left_values = family.values(left)
    right_values = family.values(right)
    if set(left_values) == set(right_values):
        changed = [
            (slot, left_values[slot], right_values[slot])
            for slot in left_values
            if left_values[slot] != right_values[slot]
        ]
        if len(changed) == 1:
            slot, before, after = changed[0]
            return {"change": "shift_slot", "slot": slot, "from": before, "to": after}
        return {"change": "multiple_slot_changes" if changed else "none"}
    added = set(right_values) - set(left_values)
    removed = set(left_values) - set(right_values)
    common = set(left_values) & set(right_values)
    if len(added) == 1 and not removed and all(left_values[slot] == right_values[slot] for slot in common):
        return {"change": "add_slot", "slot": next(iter(added))}
    if len(removed) == 1 and not added and all(left_values[slot] == right_values[slot] for slot in common):
        return {"change": "remove_slot", "slot": next(iter(removed))}
    return {"change": "multiple_slot_changes"}


def record_diff(family: Family, left: Sequence[dict], right: Sequence[dict]) -> dict:
    """Describe the single structural edit between two same-question record lists."""
    if len(left) == len(right):
        changed = [index for index, (a, b) in enumerate(zip(left, right, strict=True)) if a != b]
        if len(changed) != 1:
            return {"kind": "multiple_record_changes" if changed else "none"}
        index = changed[0]
        return {
            "kind": "record",
            "index": index,
            "record_id": left[index]["id"],
            **_diff_record(family, left[index], right[index]),
        }
    if len(right) == len(left) + 1:
        for index, (a, b) in enumerate(zip(left, right[: len(left)], strict=True)):
            if a != b:
                return {"kind": "add_record", "index": index, "record_id": right[index]["id"], "record": right[index]}
        return {"kind": "add_record", "index": len(left), "record_id": right[-1]["id"], "record": right[-1]}
    if len(left) == len(right) + 1:
        for index, (a, b) in enumerate(zip(left[: len(right)], right, strict=True)):
            if a != b:
                return {"kind": "remove_record", "index": index, "record_id": left[index]["id"], "record": left[index]}
        return {"kind": "remove_record", "index": len(right), "record_id": left[-1]["id"], "record": left[-1]}
    return {"kind": "multiple_record_changes"}


def _change_kind(diff: dict) -> str:
    return diff["kind"] if diff["kind"] in ("add_record", "remove_record") else diff.get("change", diff["kind"])


def _same_question(left: dict, right: dict) -> bool:
    return extract_question(left["messages"][1]["content"]) == extract_question(right["messages"][1]["content"])


def _pair_errors(rows: Sequence[dict]) -> list[str]:
    if len(rows) != 2:
        return [f"pair {rows[0]['pair_id'] if rows else '?'} has {len(rows)} rows"]
    left, right = rows
    errors = []
    for key in ("split", "family", "operation", "pair_kind"):
        if left[key] != right[key]:
            errors.append(f"pair {left['pair_id']} differs on {key}")
    if {left["pair_role"], right["pair_role"]} != {"base", "counterfactual"}:
        errors.append(f"pair {left['pair_id']} does not have one base and one counterfactual")
    if not _same_question(left, right):
        errors.append(f"pair {left['pair_id']} has different questions")
    family = FAMILIES_BY_NAME.get(left["family"])
    if family is None:
        return [f"pair {left['pair_id']} has unknown family {left['family']!r}"]
    for row in rows:
        expected = solve(family, row["records"], query_from_dict(row["query"]))
        if label_to_dict(expected) != row["label"]:
            errors.append(f"{row['id']} label does not recompute")
        if extract_records(row["messages"][1]["content"]) != row["records"]:
            errors.append(f"{row['id']} prompt records do not match metadata")
    answer_statuses = {left["label"]["status"], right["label"]["status"]}
    if answer_statuses == {"answer"}:
        oriented = record_diff(family, left["records"], right["records"])
    elif "insufficient" in answer_statuses and "answer" in answer_statuses:
        answer_row = left if left["label"]["status"] == "answer" else right
        negative_row = right if answer_row is left else left
        oriented = record_diff(family, answer_row["records"], negative_row["records"])
    else:
        oriented = record_diff(family, left["records"], right["records"])
    kind = left["pair_kind"]
    if kind in ("sufficiency", "restore"):
        statuses = sorted(row["label"]["status"] for row in rows)
        if statuses != ["answer", "insufficient"]:
            errors.append(f"{kind} pair {left['pair_id']} does not flip answerability")
        negative = next(row for row in rows if row["label"]["status"] == "insufficient")
        reason = negative["label"]["reason"]
        expected_type = "remove_record" if reason == "missing_record" else "remove_slot"
        if _change_kind(oriented) != expected_type:
            errors.append(f"{kind} pair {left['pair_id']} changed {_change_kind(oriented)}, expected {expected_type}")
        if sum(row["edit"] is None for row in rows) != 1:
            errors.append(f"{kind} pair {left['pair_id']} must have exactly one unedited row")
        else:
            edit = next(row["edit"] for row in rows if row["edit"] is not None)
            if edit.get("kind") != expected_type:
                errors.append(f"{kind} pair {left['pair_id']} edit kind {edit.get('kind')!r} is not {expected_type}")
            if edit.get("record_id") != oriented.get("record_id"):
                errors.append(f"{kind} pair {left['pair_id']} edit record does not match the diff")
            if expected_type == "remove_slot" and edit.get("slot") != oriented.get("slot"):
                errors.append(f"{kind} pair {left['pair_id']} edit slot does not match the diff")
    elif kind == "value_shift":
        if left["label"]["status"] != "answer" or right["label"]["status"] != "answer":
            errors.append(f"value_shift pair {left['pair_id']} is not answerable on both sides")
        elif left["label"]["answer"] == right["label"]["answer"]:
            errors.append(f"value_shift pair {left['pair_id']} kept the same answer")
        elif left["label"]["citations"] != right["label"]["citations"]:
            errors.append(f"value_shift pair {left['pair_id']} changed citations")
        if oriented.get("kind") != "record" or oriented.get("change") != "shift_slot":
            errors.append(f"value_shift pair {left['pair_id']} is not a single slot shift")
        if sum(row["edit"] is None for row in rows) != 1:
            errors.append(f"value_shift pair {left['pair_id']} must have exactly one unedited row")
        else:
            edit = next(row["edit"] for row in rows if row["edit"] is not None)
            if edit.get("kind") != "shift_value":
                errors.append(f"value_shift pair {left['pair_id']} edit kind is not shift_value")
            if edit.get("record_id") != oriented.get("record_id") or edit.get("slot") != oriented.get("slot"):
                errors.append(f"value_shift pair {left['pair_id']} edit does not match the diff")
            elif abs(edit.get("delta", 0)) != abs(oriented.get("to", 0) - oriented.get("from", 0)):
                errors.append(f"value_shift pair {left['pair_id']} edit delta does not match the diff")
    elif kind == "conflict_shift":
        if any(row["label"]["status"] != "insufficient" or row["label"]["reason"] != "conflict" for row in rows):
            errors.append(f"conflict_shift pair {left['pair_id']} is not insufficient/conflict on both sides")
        if oriented.get("kind") != "record" or oriented.get("change") != "shift_slot":
            errors.append(f"conflict_shift pair {left['pair_id']} is not a single slot shift")
        term_ids = {term["record_id"] for term in left["query"]["terms"]}
        if not any(
            count > 1
            for row in rows
            for record_id, count in Counter(record["id"] for record in row["records"]).items()
            if record_id in term_ids
        ):
            errors.append(f"conflict_shift pair {left['pair_id']} has no duplicated term record")
        edits = {row["edit"].get("kind") if row["edit"] else None for row in rows}
        if edits != {"add_conflict", "shift_conflict"}:
            errors.append(
                f"conflict_shift pair {left['pair_id']} has wrong edits {sorted(str(edit) for edit in edits)}"
            )
        shift = next(row["edit"] for row in rows if row["edit"] and row["edit"].get("kind") == "shift_conflict")
        if abs(shift.get("delta", 0)) != abs(oriented.get("to", 0) - oriented.get("from", 0)):
            errors.append(f"conflict_shift pair {left['pair_id']} edit delta does not match the diff")
    else:
        errors.append(f"pair {left['pair_id']} has unknown kind {kind!r}")
    return errors


def audit_rows(rows_by_split: Mapping[str, Sequence[dict]]) -> dict:
    """Run every deterministic corpus check; return checks, errors and statistics."""
    checks = []
    errors = []

    def check(name: str, ok: bool, detail: Any) -> None:
        checks.append({"name": name, "ok": bool(ok), "detail": detail})
        if not ok:
            errors.append(f"{name}: {detail}")

    all_rows = [row for split in SPLIT_FAMILIES for row in rows_by_split.get(split, ())]
    ids = [row["id"] for row in all_rows]
    check("unique_row_ids", len(ids) == len(set(ids)), {"rows": len(ids), "unique": len(set(ids))})

    label_errors = []
    target_errors = []
    prompt_errors = []
    for row in all_rows:
        family = FAMILIES_BY_NAME.get(row.get("family"))
        if family is None:
            label_errors.append(f"{row['id']} has unknown family {row.get('family')!r}")
            continue
        label = label_from_dict(row["label"])
        recomputed = solve(family, row["records"], query_from_dict(row["query"]))
        if label_to_dict(recomputed) != row["label"]:
            label_errors.append(f"{row['id']} label mismatch")
        if row["messages"][-1] != {"role": "assistant", "content": target_from_label(label)}:
            target_errors.append(f"{row['id']} assistant target mismatch")
        content = row["messages"][1]["content"]
        if extract_records(content) != row["records"]:
            prompt_errors.append(f"{row['id']} prompt records mismatch")
        if extract_question(content) != question_text(family, query_from_dict(row["query"])):
            prompt_errors.append(f"{row['id']} question mismatch")
    check("labels_recompute", not label_errors, label_errors[:8])
    check("assistant_targets", not target_errors, target_errors[:8])
    check("prompt_records", not prompt_errors, prompt_errors[:8])

    family_splits: dict[str, set[str]] = {}
    prefix_splits: dict[str, set[str]] = {}
    for split, rows in rows_by_split.items():
        for row in rows:
            family_splits.setdefault(row["family"], set()).add(split)
            family = FAMILIES_BY_NAME.get(row["family"])
            if family is None:
                errors.append(f"{row['id']} has unknown family {row['family']!r}")
                continue
            prefix_splits.setdefault(family.prefix, set()).add(split)
            for record in row["records"]:
                if not record["id"].startswith(f"{family.prefix}-"):
                    errors.append(f"{row['id']} record {record['id']} is outside prefix {family.prefix}")
    check(
        "family_split_isolation",
        all(len(splits) == 1 for splits in family_splits.values()),
        {name: sorted(splits) for name, splits in family_splits.items()},
    )
    check(
        "prefix_split_isolation",
        all(len(splits) == 1 for splits in prefix_splits.values()),
        {prefix: sorted(splits) for prefix, splits in prefix_splits.items()},
    )
    for split, expected_families in SPLIT_FAMILIES.items():
        actual = {row["family"] for row in rows_by_split.get(split, ())}
        check(f"{split}_families", actual == set(expected_families), sorted(actual))

    seen_prompts: dict[str, str] = {}
    seen_records: dict[str, str] = {}
    duplicates = []
    for row in all_rows:
        prompt = row["messages"][1]["content"]
        prompt_hash = json.dumps(prompt, sort_keys=True)
        if prompt_hash in seen_prompts and seen_prompts[prompt_hash] != row["split"]:
            duplicates.append(f"{row['id']} repeats a prompt from {seen_prompts[prompt_hash]}")
        seen_prompts[prompt_hash] = row["split"]
        for record in row["records"]:
            record_hash = json.dumps(record, sort_keys=True)
            if record_hash in seen_records and seen_records[record_hash] != row["split"]:
                duplicates.append(f"{row['id']} repeats a record from {seen_records[record_hash]}")
            seen_records[record_hash] = row["split"]
    check("cross_split_duplicates", not duplicates, duplicates[:8])

    text_errors = []
    for row in all_rows:
        text = "\n".join(message["content"] for message in row["messages"])
        if not text.isascii():
            text_errors.append(f"{row['id']} is not ASCII")
        if "@" in text or "http://" in text or "https://" in text or "www." in text:
            text_errors.append(f"{row['id']} contains a link or address")
    check("benign_synthetic_text", not text_errors, text_errors[:8] or "ASCII, no links, no addresses")

    balance = {}
    for split, rows in rows_by_split.items():
        answerable = sum(row["label"]["status"] == "answer" for row in rows)
        balance[split] = {
            "rows": len(rows),
            "answerable": answerable,
            "answerable_rate": answerable / max(len(rows), 1),
        }
    check(
        "label_balance",
        all(0.45 <= stat["answerable_rate"] <= 0.55 for stat in balance.values()),
        balance,
    )

    positions: list[int] = []
    guess_probabilities: list[float] = []
    citation_sizes: dict[int, int] = {}
    distractor_errors = []
    for row in all_rows:
        if row["label"]["status"] != "answer":
            continue
        required = set(row["label"]["citations"])
        record_ids = [record["id"] for record in row["records"]]
        first_required = next((index for index, record_id in enumerate(record_ids) if record_id in required), None)
        if first_required is None:
            distractor_errors.append(f"{row['id']} has no rendered required record")
            continue
        positions.append(first_required)
        if not set(record_ids) - required:
            distractor_errors.append(f"{row['id']} has no distractor")
        citation_sizes[len(required)] = citation_sizes.get(len(required), 0) + 1
        guess_probabilities.append(1.0 / math.comb(len(record_ids), len(required)))
    position_counts = {str(index): positions.count(index) for index in sorted(set(positions))}
    first_share = max(position_counts.values()) / len(positions) if positions else 1.0
    check("distractors_present", not distractor_errors, distractor_errors[:8])
    check(
        "required_position_balance", first_share < 0.6, {"counts": position_counts, "max_share": round(first_share, 3)}
    )
    check("citation_size_distribution", citation_sizes.get(1, 0) > 0 and citation_sizes.get(2, 0) > 0, citation_sizes)

    pairs: dict[str, list[dict]] = {}
    for row in all_rows:
        pairs.setdefault(row["pair_id"], []).append(row)
    pair_errors = []
    for pair_rows in pairs.values():
        pair_errors.extend(_pair_errors(pair_rows))
    check("counterfactual_pairs", not pair_errors, pair_errors[:12])
    check("pair_sizes", all(len(pair_rows) == 2 for pair_rows in pairs.values()), len(pairs))

    stats = {
        "rows": len(all_rows),
        "pairs": len(pairs),
        "splits": balance,
        "by_family": _counts(all_rows, "family"),
        "by_operation": _counts(all_rows, "operation"),
        "by_pair_kind": _counts(all_rows, "pair_kind"),
        "by_status": _counts(all_rows, "label", "status"),
        "citation_sizes": citation_sizes,
        "required_position_counts": position_counts,
        "mean_citation_guess_probability": (
            sum(guess_probabilities) / len(guess_probabilities) if guess_probabilities else 0.0
        ),
    }
    return {"ok": not errors, "checks": checks, "errors": errors, "stats": stats}


def _counts(rows: Sequence[dict], field: str, nested: str | None = None) -> dict[str, int]:
    counts: dict[str, int] = {}
    for row in rows:
        value = row[field][nested] if nested else row[field]
        counts[value] = counts.get(value, 0) + 1
    return dict(sorted(counts.items()))
