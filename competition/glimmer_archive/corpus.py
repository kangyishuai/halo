"""Deterministic synthetic archive corpus for the Glimmer citation-and-sufficiency task.

A row gives three or four short prose documents from a fictional archive and one question. The model
answers with the documents that state the fact and either an exact integer/date or ``INSUFFICIENT``.
Every scenario is a counterfactual pair: the two rows share the question and differ by one checked
edit. The label is computed from the structured facts, never from the rendered prompt.
"""

from __future__ import annotations

import copy
import random
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date, timedelta
from typing import Any

from protocol import ANSWERABLE, INSUFFICIENT, NO_CITATIONS, REFUSAL, SYSTEM_PROMPT, USER_HEADER

DEFAULT_SEED = 20261210
SPLIT_SEEDS = {"train": DEFAULT_SEED, "dev": DEFAULT_SEED + 1, "test": DEFAULT_SEED + 2}
SPLIT_FAMILIES = {"train": ("receipt", "ledger"), "dev": ("gazette", "inventory"), "test": ("dispatch", "minutes")}
PAIR_KINDS = ("support_removed", "detail_added", "conflict_added", "value_shift", "citation_shift")
OPERATIONS = ("lookup", "date", "sum", "difference", "earliest", "latest")
COUNT_OPERATIONS = ("lookup", "sum", "difference")
DATE_OPERATIONS = ("date", "earliest", "latest")
VALUE_MIN = 3
VALUE_MAX = 97
DATE_START = date(2031, 1, 1)
DATE_SPAN = 360


@dataclass(frozen=True)
class Family:
    """One document family: its noun pools, prose templates and question forms."""

    name: str
    prefix: str
    split: str
    entities: tuple[str, ...]
    items: tuple[str, ...]
    units: tuple[str, ...]
    places: tuple[str, ...]
    collections: tuple[str, ...]
    title: str
    count_body: str
    date_body: str
    missing_count_body: str
    missing_date_body: str
    questions: Mapping[str, str]


@dataclass(frozen=True)
class Target:
    """One fact the question asks for: an entity/item pair and the answer's type."""

    entity: str
    item: str
    unit: str
    kind: str


@dataclass(frozen=True)
class Query:
    """A question: its operation, the facts it needs and the place named in the question."""

    operation: str
    targets: tuple[Target, ...]
    place: str

    def to_dict(self) -> dict:
        """Return the JSON form used in a row's audit metadata."""
        return {
            "operation": self.operation,
            "targets": [
                {"entity": target.entity, "item": target.item, "unit": target.unit, "kind": target.kind}
                for target in self.targets
            ],
            "place": self.place,
        }


@dataclass
class Doc:
    """One archive excerpt and the structured fact it states."""

    id: str
    title: str
    date: str
    body: str
    role: str
    kind: str
    entity: str
    item: str
    unit: str
    value: int | str | None
    event_date: str | None
    place: str
    collection: str
    number: int

    def to_dict(self) -> dict:
        """Return the JSON form used in a row's audit metadata."""
        return {
            "id": self.id,
            "title": self.title,
            "date": self.date,
            "body": self.body,
            "role": self.role,
            "kind": self.kind,
            "entity": self.entity,
            "item": self.item,
            "unit": self.unit,
            "value": self.value,
            "event_date": self.event_date,
            "place": self.place,
            "collection": self.collection,
            "number": self.number,
        }


def _family_map() -> dict[str, Family]:
    """Return the six families keyed by name."""
    return {family.name: family for family in FAMILIES}


def _receipt() -> Family:
    return Family(
        name="receipt",
        prefix="R",
        split="train",
        entities=("Kestrel", "Heron", "Mallard", "Osprey", "Tern", "Petrel"),
        items=("lamp oil", "rope", "salt", "coal", "canvas", "tar"),
        units=("crates", "barrels", "sacks", "bales"),
        places=("North Quay", "Old Harbour", "Mill Jetty"),
        collections=("receipt book", "day book", "tally book"),
        title="Harbour receipt {n}, {date}",
        count_body=(
            "Received from the {entity}, {value} {unit} of {item}. The duty clerk signed the entry on {date}."
        ),
        date_body=(
            "Received from the {entity} on {event_date}: {item} landed at {place}. The entry was signed on {date}."
        ),
        missing_count_body=(
            "Received from the {entity} a consignment of {item}. The tally column was left blank; the entry is dated {date}."
        ),
        missing_date_body="Received from the {entity} a consignment of {item}. The landing date was not entered; the entry is dated {date}.",
        questions={
            "lookup": "How many {unit} of {item} did the {entity} deliver?",
            "date": "On what date did the {entity}'s {item} land?",
            "sum": "How many {unit} of {item} did the {entity_a} and the {entity_b} deliver in total?",
            "difference": "How many more {unit} of {item} did the {entity_a} deliver than the {entity_b}?",
            "earliest": "Which landed earlier, the {entity_a} or the {entity_b} {item}? Give the date.",
            "latest": "Which landed later, the {entity_a} or the {entity_b} {item}? Give the date.",
        },
    )


def _ledger() -> Family:
    return Family(
        name="ledger",
        prefix="L",
        split="train",
        entities=("Ashby", "Corran", "Dunmore", "Fell", "Grieve", "Hollis"),
        items=("timber", "pig iron", "wool", "flax", "limestone", "peat"),
        units=("loads", "tons", "hundredweight", "cords"),
        places=("Low Yard", "Foundry Row", "Canal Basin"),
        collections=("ledger", "folio book", "balance book"),
        title="Ledger folio {n}, {date}",
        count_body=(
            "Folio {n} records {value} {unit} of {item} issued to {entity}. The balance was carried forward on {date}."
        ),
        date_body=(
            "Folio {n} records an issue of {item} to {entity} on {event_date}. "
            "The balance was carried forward on {date}."
        ),
        missing_count_body="Folio {n} records an issue of {item} to {entity}; the quantity was not entered. The entry is dated {date}.",
        missing_date_body="Folio {n} records an issue of {item} to {entity}; the issue date was not entered. The entry is dated {date}.",
        questions={
            "lookup": "How many {unit} of {item} were issued to {entity}?",
            "date": "On what date was the {item} issued to {entity}?",
            "sum": "How many {unit} of {item} were issued to {entity_a} and {entity_b} in total?",
            "difference": "How many more {unit} of {item} were issued to {entity_a} than to {entity_b}?",
            "earliest": "Which issue came first, the {item} to {entity_a} or to {entity_b}? Give the date.",
            "latest": "Which issue came later, the {item} to {entity_a} or to {entity_b}? Give the date.",
        },
    )


def _gazette() -> Family:
    return Family(
        name="gazette",
        prefix="G",
        split="dev",
        entities=("Aurora", "Bellwether", "Cormorant", "Dovetail", "Egret", "Fulmar"),
        items=("tea", "coffee", "sugar", "indigo", "cotton", "rice"),
        units=("chests", "bags", "cases", "hampers"),
        places=("East Wharf", "Custom House", "Lantern Pier"),
        collections=("gazette", "notice book", "shipping news"),
        title="The {place} Gazette, {date}",
        count_body=(
            "The {entity} brought in {value} {unit} of {item}, the harbour notice reports. "
            "The notice was printed on {date}."
        ),
        date_body=(
            "The {entity} brought in {item} on {event_date}, the harbour notice reports. "
            "The notice was printed on {date}."
        ),
        missing_count_body="The {entity} brought in a consignment of {item}; the notice gives no quantity. The notice is dated {date}.",
        missing_date_body="The {entity} brought in a consignment of {item}; the notice gives no arrival date. The notice is dated {date}.",
        questions={
            "lookup": "According to the gazette, how many {unit} of {item} did the {entity} bring in?",
            "date": "According to the gazette, on what date did the {entity}'s {item} arrive?",
            "sum": (
                "According to the gazette, how many {unit} of {item} did the {entity_a} and the "
                "{entity_b} bring in altogether?"
            ),
            "difference": (
                "According to the gazette, how many more {unit} of {item} did the {entity_a} bring in "
                "than the {entity_b}?"
            ),
            "earliest": (
                "According to the gazette, whose {item} arrived first, the {entity_a} or the "
                "{entity_b}? Give the date."
            ),
            "latest": (
                "According to the gazette, whose {item} arrived later, the {entity_a} or the "
                "{entity_b}? Give the date."
            ),
        },
    )


def _inventory() -> Family:
    return Family(
        name="inventory",
        prefix="I",
        split="dev",
        entities=("Barrow", "Cresswell", "Draper", "Ellery", "Fairbairn", "Gable"),
        items=("candles", "soap", "starch", "vinegar", "hops", "saltpetre"),
        units=("boxes", "jars", "kegs", "packets"),
        places=("West Store", "Cellar Row", "Pump Court"),
        collections=("inventory", "stock book", "store sheet"),
        title="Inventory sheet {n}, {date}",
        count_body=("At {place}, {value} {unit} of {item} are held for {entity}. The sheet was checked on {date}."),
        date_body=("At {place}, {item} was consigned to {entity} on {event_date}. The sheet was checked on {date}."),
        missing_count_body="At {place}, a consignment of {item} is held for {entity}; the count is missing. The sheet is dated {date}.",
        missing_date_body="At {place}, {item} is held for {entity}; the consignment date is missing. The sheet is dated {date}.",
        questions={
            "lookup": "How many {unit} of {item} does {place} hold for {entity}?",
            "date": "On what date was the {item} consigned to {entity} at {place}?",
            "sum": "How many {unit} of {item} does {place} hold for {entity_a} and {entity_b} together?",
            "difference": "How many more {unit} of {item} does {place} hold for {entity_a} than for {entity_b}?",
            "earliest": (
                "Which consignment came first at {place}, the {item} for {entity_a} or for {entity_b}? Give the date."
            ),
            "latest": (
                "Which consignment came later at {place}, the {item} for {entity_a} or for {entity_b}? Give the date."
            ),
        },
    )


def _dispatch() -> Family:
    return Family(
        name="dispatch",
        prefix="D",
        split="test",
        entities=("Vigil", "Wanderer", "Greyfin", "Longshank", "Quickstep", "Stillwater"),
        items=("permit stamps", "signal flags", "cartridge paper", "cordage", "rations", "medicine"),
        units=("bundles", "tins", "reams", "coils"),
        places=("Signal Station", "North Battery", "Cliff Post"),
        collections=("dispatch book", "signal log", "post book"),
        title="Dispatch {n}, {date}",
        count_body=(
            "Dispatch from {place}: the {entity} reports {value} {unit} of {item} landed. Acknowledgement requested."
        ),
        date_body=(
            "Dispatch from {place}: the {entity} reports {item} landed on {event_date}. Acknowledgement requested."
        ),
        missing_count_body=(
            "Dispatch from {place}: the {entity} reports a landing of {item}; the quantity is omitted. The dispatch is dated {date}."
        ),
        missing_date_body="Dispatch from {place}: the {entity} reports a landing of {item}; the date is omitted. The dispatch is dated {date}.",
        questions={
            "lookup": "How many {unit} of {item} did the {entity} report landed?",
            "date": "On what date did the {entity} report the {item} landed?",
            "sum": "How many {unit} of {item} did the {entity_a} and the {entity_b} report landed in total?",
            "difference": "How many more {unit} of {item} did the {entity_a} report than the {entity_b}?",
            "earliest": (
                "Which landing was reported first, the {entity_a}'s {item} or the {entity_b}'s? Give the date."
            ),
            "latest": (
                "Which landing was reported later, the {entity_a}'s {item} or the {entity_b}'s? Give the date."
            ),
        },
    )


def _minutes() -> Family:
    return Family(
        name="minutes",
        prefix="M",
        split="test",
        entities=("Harbour Board", "Relief Committee", "School Board", "Turnpike Trust", "Watch Committee"),
        items=("blankets", "seed potatoes", "slates", "chalk sticks", "sandbags", "lime sacks"),
        units=("parcels", "cartloads", "tuns", "hogsheads"),
        places=("Town Hall", "Corn Exchange", "Guild Room"),
        collections=("minutes", "board book", "committee file"),
        title="Minutes, {date}",
        count_body=(
            "The committee noted that {value} {unit} of {item} were assigned to {entity}. "
            "The minute was approved on {date}."
        ),
        date_body=(
            "The committee noted that {item} were assigned to {entity} on {event_date}. "
            "The minute was approved on {date}."
        ),
        missing_count_body=(
            "The committee noted an assignment of {item} to {entity}; the quantity was not minuted. The minute is dated {date}."
        ),
        missing_date_body="The committee noted an assignment of {item} to {entity}; the date was not minuted. The minute is dated {date}.",
        questions={
            "lookup": "How many {unit} of {item} were assigned to {entity}?",
            "date": "On what date were the {item} assigned to {entity}?",
            "sum": "How many {unit} of {item} were assigned to {entity_a} and {entity_b} in total?",
            "difference": "How many more {unit} of {item} were assigned to {entity_a} than to {entity_b}?",
            "earliest": "Which assignment came first, the {item} to {entity_a} or to {entity_b}? Give the date.",
            "latest": "Which assignment came later, the {item} to {entity_a} or to {entity_b}? Give the date.",
        },
    )


FAMILIES = (_receipt(), _ledger(), _gazette(), _inventory(), _dispatch(), _minutes())
FAMILY_BY_NAME = _family_map()


def _pick(rng: random.Random, values: tuple[Any, ...]) -> Any:
    """Pick one value deterministically."""
    return values[rng.randrange(len(values))]


def _record_date(rng: random.Random) -> str:
    """Return a date in the archive's single year."""
    return (DATE_START + timedelta(days=rng.randrange(DATE_SPAN))).isoformat()


def _record_date_for(rng: random.Random, event_date: str | None) -> str:
    """Return a record date after a date question's event date, or any date for a count."""
    if event_date is None:
        return _record_date(rng)
    return (date.fromisoformat(event_date) + timedelta(days=rng.randint(1, 20))).isoformat()


def _event_dates(rng: random.Random, count: int) -> list[str]:
    """Return distinct event dates."""
    values: list[str] = []
    while len(values) < count:
        candidate = (DATE_START + timedelta(days=rng.randrange(DATE_SPAN - 50))).isoformat()
        if candidate not in values:
            values.append(candidate)
    return values


def _count_values(rng: random.Random, count: int, difference: bool) -> list[int]:
    """Return distinct counts, ordered high-to-low for a difference question."""
    values = rng.sample(range(VALUE_MIN, VALUE_MAX + 1), k=count)
    if difference:
        values.sort(reverse=True)
    return values


def _render_body(family: Family, doc: Doc) -> str:
    """Render a document body from its structured fields and role."""
    fields = {
        "n": doc.number,
        "date": doc.date,
        "entity": doc.entity,
        "item": doc.item,
        "unit": doc.unit,
        "value": doc.value,
        "event_date": doc.event_date,
        "place": doc.place,
        "collection": doc.collection,
    }
    if doc.value is None:
        template = family.missing_count_body if doc.kind == "count" else family.missing_date_body
    elif doc.kind == "count":
        template = family.count_body
    else:
        template = family.date_body
    return template.format(**fields)


def _render_title(family: Family, doc: Doc) -> str:
    """Render a document title from its structured fields."""
    return family.title.format(n=doc.number, date=doc.date, place=doc.place)


def _next_doc(
    family: Family,
    *,
    kind: str,
    role: str,
    entity: str,
    item: str,
    unit: str,
    value: int | str | None,
    event_date: str | None,
    record_date: str,
    place: str,
    collection: str,
    number: int,
    counters: dict[str, int],
) -> Doc:
    """Allocate one document id and render its body."""
    doc_id = f"{family.prefix}-{counters[family.prefix]:03d}"
    counters[family.prefix] += 1
    doc = Doc(
        id=doc_id,
        title="",
        date=record_date,
        body="",
        role=role,
        kind=kind,
        entity=entity,
        item=item,
        unit=unit,
        value=value,
        event_date=event_date,
        place=place,
        collection=collection,
        number=number,
    )
    doc.title = _render_title(family, doc)
    doc.body = _render_body(family, doc)
    return doc


def _question(family: Family, query: Query) -> str:
    """Render a question from its operation and targets."""
    first = query.targets[0]
    second = query.targets[1] if len(query.targets) > 1 else first
    fields = {
        "entity": first.entity,
        "entity_a": first.entity,
        "entity_b": second.entity if len(query.targets) > 1 else "",
        "item": first.item,
        "unit": first.unit,
        "place": query.place,
    }
    return family.questions[query.operation].format(**fields)


def render_user(question: str, docs: list[Doc]) -> str:
    """Render the user turn: the dossier then the question."""
    lines = [USER_HEADER, ""]
    for doc in docs:
        lines.append(f"- {doc.id} | {doc.title}")
        lines.append(f"  {doc.body}")
        lines.append("")
    lines.append(f"Question: {question}")
    return "\n".join(lines)


def solve(query: Query, docs: list[Doc]) -> dict:
    """Compute the label from the query and the structured facts.

    The matching rule is exact entity and item equality. A missing record, a matching record with no
    value, and two matching records with different values are three distinct insufficient reasons.
    """
    citations: set[str] = set()
    values: list[int | str] = []
    for target in query.targets:
        matches = [doc for doc in docs if doc.entity == target.entity and doc.item == target.item]
        if not matches:
            return _insufficient("absent_record", target, [])
        present = [doc for doc in matches if doc.value is not None]
        if not present:
            return _insufficient("missing_detail", target, matches)
        distinct = {doc.value for doc in present}
        if len(distinct) > 1:
            return _insufficient("conflict", target, present)
        values.append(present[0].value)
        citations.update(doc.id for doc in present)
    return {
        "status": ANSWERABLE,
        "answer": _answer(query.operation, values),
        "citations": sorted(citations),
        "reason": None,
        "target": None,
    }


def _answer(operation: str, values: list[int | str]) -> int | str:
    """Compute the answer for an operation over one or two values."""
    if operation in ("lookup", "date"):
        return values[0]
    first, second = values[0], values[1]
    if operation == "sum":
        return int(first) + int(second)
    if operation == "difference":
        return int(first) - int(second)
    if operation == "earliest":
        return min(str(first), str(second))
    if operation == "latest":
        return max(str(first), str(second))
    raise ValueError(f"unknown operation {operation!r}")


def _insufficient(reason: str, target: Target, docs: list[Doc]) -> dict:
    """Build an insufficient label with its structural reason."""
    return {
        "status": INSUFFICIENT,
        "answer": None,
        "citations": [],
        "reason": reason,
        "target": {"entity": target.entity, "item": target.item},
        "documents": [doc.id for doc in docs],
    }


def _value_word(kind: str) -> str:
    """Name the missing value in a reasoning sentence."""
    return "quantity" if kind == "count" else "date"


def _reasoning(query: Query, docs: list[Doc], label: dict) -> str:
    """Render a short evidence summary for the assistant's reasoning segment."""
    if label["status"] == ANSWERABLE:
        parts: list[str] = []
        for target in query.targets:
            matches = [
                doc
                for doc in docs
                if doc.entity == target.entity and doc.item == target.item and doc.value is not None
            ]
            values = sorted({str(doc.value) for doc in matches})
            ids = [doc.id for doc in matches]
            if len(ids) == 1:
                parts.append(f"Document {ids[0]} gives {values[0]} for the {target.entity}'s {target.item}.")
            else:
                parts.append(
                    f"Documents {', '.join(ids[:-1])} and {ids[-1]} both give {values[0]} for the "
                    f"{target.entity}'s {target.item}."
                )
        if query.operation in ("sum", "difference"):
            parts.append(f"The {query.operation} is {label['answer']}.")
        elif query.operation in ("earliest", "latest"):
            parts.append(f"The {query.operation} date is {label['answer']}.")
        else:
            parts.append(f"The answer is {label['answer']}.")
        return " ".join(parts)
    target = query.targets[0]
    reason = label["reason"]
    if reason == "absent_record":
        return f"No document names the {target.entity} with {target.item}. The archive does not establish the answer."
    if reason == "missing_detail":
        doc = label["documents"][0]
        return (
            f"Document {doc} names the {target.entity} with {target.item}, but gives no "
            f"{_value_word(target.kind)}. The evidence is insufficient."
        )
    docs = [doc for doc in docs if doc.id in label["documents"]]
    first, second = docs[0], docs[1]
    return (
        f"Document {first.id} gives {first.value} and document {second.id} gives {second.value} for the "
        f"same {target.entity} and {target.item}. The documents conflict, so the evidence is insufficient."
    )


def _row(
    *,
    split: str,
    pair_id: str,
    role: str,
    family: Family,
    query: Query,
    docs: list[Doc],
    label: dict,
    pair_kind: str,
    edit: dict | None,
) -> dict:
    """Assemble one JSONL row."""
    question = f"Case {pair_id}: {_question(family, query)}"
    assistant = {
        "role": "assistant",
        "content": render_target(label),
        "reasoning_content": _reasoning(query, docs, label),
    }
    return {
        "id": f"{pair_id}-{role}",
        "split": split,
        "family": family.name,
        "operation": query.operation,
        "pair_id": pair_id,
        "pair_kind": pair_kind,
        "pair_role": label["status"],
        "question": question,
        "query": query.to_dict(),
        "documents": [doc.to_dict() for doc in docs],
        "label": label,
        "edit": edit,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": render_user(question, docs)},
            assistant,
        ],
    }


def _choose_operation(pair_kind: str, rng: random.Random) -> str:
    """Pick an operation the pair kind can build."""
    if pair_kind in ("detail_added", "conflict_added", "value_shift", "citation_shift"):
        return _pick(rng, ("lookup", "date"))
    return _pick(rng, OPERATIONS)


def _choose_targets(family: Family, operation: str, rng: random.Random) -> tuple[tuple[Target, ...], list[int | str]]:
    """Build one or two targets and their values."""
    count = 1 if operation in ("lookup", "date") else 2
    entities = tuple(rng.sample(family.entities, k=count))
    item = _pick(rng, family.items)
    unit = _pick(rng, family.units)
    if operation in COUNT_OPERATIONS:
        values: list[int | str] = list(_count_values(rng, count, operation == "difference"))
        kind = "count"
    else:
        values = list(_event_dates(rng, count))
        kind = "date"
    targets = tuple(Target(entity=entity, item=item, unit=unit, kind=kind) for entity in entities)
    return targets, values


def _support_doc(
    family: Family,
    target: Target,
    value: int | str,
    rng: random.Random,
    counters: dict[str, int],
) -> Doc:
    """Build one supporting document for a target."""
    event_date = str(value) if target.kind == "date" else None
    record_date = _record_date_for(rng, event_date)
    if target.kind == "count":
        return _next_doc(
            family,
            kind="count",
            role="support",
            entity=target.entity,
            item=target.item,
            unit=target.unit,
            value=value,
            event_date=None,
            record_date=record_date,
            place=_pick(rng, family.places),
            collection=_pick(rng, family.collections),
            number=rng.randint(1, 99),
            counters=counters,
        )
    return _next_doc(
        family,
        kind="date",
        role="support",
        entity=target.entity,
        item=target.item,
        unit=target.unit,
        value=value,
        event_date=str(value),
        record_date=record_date,
        place=_pick(rng, family.places),
        collection=_pick(rng, family.collections),
        number=rng.randint(1, 99),
        counters=counters,
    )


def _decoy_docs(
    family: Family,
    targets: tuple[Target, ...],
    values: list[int | str],
    rng: random.Random,
    counters: dict[str, int],
) -> list[Doc]:
    """Build two distractors: one same-item/different-entity, one same-entity/different-item."""
    target_entities = {target.entity for target in targets}
    target_items = {target.item for target in targets}
    item = targets[0].item
    unit = targets[0].unit
    kind = targets[0].kind

    other_entities = tuple(entity for entity in family.entities if entity not in target_entities)
    other_items = tuple(entry for entry in family.items if entry not in target_items)
    decoys: list[Doc] = []
    for entity, decoy_item in ((_pick(rng, other_entities), item), (targets[0].entity, _pick(rng, other_items))):
        value = _decoy_value(kind, values, rng)
        event_date = str(value) if kind == "date" else None
        decoys.append(
            _next_doc(
                family,
                kind=kind,
                role="decoy",
                entity=entity,
                item=decoy_item,
                unit=unit,
                value=value,
                event_date=event_date,
                record_date=_record_date_for(rng, event_date),
                place=_pick(rng, family.places),
                collection=_pick(rng, family.collections),
                number=rng.randint(1, 99),
                counters=counters,
            )
        )
    return decoys


def _decoy_value(kind: str, values: list[int | str], rng: random.Random) -> int | str:
    """Return a decoy value different from every target value."""
    if kind == "count":
        taken = {int(value) for value in values}
        while True:
            candidate = rng.randint(VALUE_MIN, VALUE_MAX)
            if candidate not in taken:
                return candidate
    taken_dates = {str(value) for value in values}
    while True:
        candidate_date = (DATE_START + timedelta(days=rng.randrange(DATE_SPAN - 50))).isoformat()
        if candidate_date not in taken_dates:
            return candidate_date


def _conflict_doc(family: Family, target: Target, support: Doc, rng: random.Random, counters: dict[str, int]) -> Doc:
    """Build a document that states the same fact with a different value."""
    if target.kind == "count":
        value = _decoy_value("count", [support.value], rng)
        doc = _next_doc(
            family,
            kind="count",
            role="conflict",
            entity=target.entity,
            item=target.item,
            unit=target.unit,
            value=value,
            event_date=None,
            record_date=_record_date_for(rng, None),
            place=_pick(rng, family.places),
            collection=_pick(rng, family.collections),
            number=rng.randint(1, 99),
            counters=counters,
        )
        return doc
    value = _decoy_value("date", [support.value], rng)
    doc = _next_doc(
        family,
        kind="date",
        role="conflict",
        entity=target.entity,
        item=target.item,
        unit=target.unit,
        value=value,
        event_date=str(value),
        record_date=_record_date_for(rng, str(value)),
        place=_pick(rng, family.places),
        collection=_pick(rng, family.collections),
        number=rng.randint(1, 99),
        counters=counters,
    )
    return doc


def _retheme(family: Family, doc: Doc) -> None:
    """Re-render a document after a structured edit."""
    doc.title = _render_title(family, doc)
    doc.body = _render_body(family, doc)


def _shift_value(doc: Doc, target: Target, rng: random.Random) -> tuple[int | str, int | str]:
    """Change a supporting value and return the old/new pair."""
    old = doc.value
    new = _decoy_value("count", [old], rng) if target.kind == "count" else _decoy_value("date", [old], rng)
    doc.value = new
    doc.event_date = str(new) if target.kind == "date" else None
    return old, new


def build_pair(split: str, pair_index: int, rng: random.Random, counters: dict[str, int]) -> list[dict]:
    """Build one counterfactual pair for a split."""
    family = FAMILY_BY_NAME[SPLIT_FAMILIES[split][pair_index % len(SPLIT_FAMILIES[split])]]
    pair_kind = PAIR_KINDS[pair_index % len(PAIR_KINDS)]
    operation = _choose_operation(pair_kind, rng)
    targets, values = _choose_targets(family, operation, rng)
    query = Query(operation=operation, targets=targets, place=_pick(rng, family.places))

    supports = [
        _support_doc(family, target, value, rng, counters) for target, value in zip(targets, values, strict=True)
    ]
    if pair_kind == "citation_shift":
        duplicate = _support_doc(family, targets[0], values[0], rng, counters)
        if duplicate.body == supports[0].body:
            duplicate.place = next(place for place in family.places if place != supports[0].place)
            _retheme(family, duplicate)
        supports.append(duplicate)
    decoys = _decoy_docs(family, targets, values, rng, counters)
    full = supports + decoys
    if family.name == "inventory":
        place = supports[0].place
        query = Query(operation=operation, targets=targets, place=place)
        for doc in full:
            doc.place = place
            _retheme(family, doc)
    rng.shuffle(full)
    pair_id = f"{split}-{pair_index:04d}"

    if pair_kind == "support_removed":
        removed = supports[0]
        base_docs = copy.deepcopy(full)
        sibling_docs = [doc for doc in copy.deepcopy(full) if doc.id != removed.id]
        base_label = solve(query, base_docs)
        sibling_label = solve(query, sibling_docs)
        edit = {"kind": "remove_support", "document": removed.id, "target": targets[0].entity}
        rows = [
            _row(
                split=split,
                pair_id=pair_id,
                role="a",
                family=family,
                query=query,
                docs=base_docs,
                label=base_label,
                pair_kind=pair_kind,
                edit=None,
            ),
            _row(
                split=split,
                pair_id=pair_id,
                role="b",
                family=family,
                query=query,
                docs=sibling_docs,
                label=sibling_label,
                pair_kind=pair_kind,
                edit=edit,
            ),
        ]
        return rows

    if pair_kind == "detail_added":
        edited = supports[0]
        base_docs = copy.deepcopy(full)
        base_target_doc = next(doc for doc in base_docs if doc.id == edited.id)
        base_target_doc.value = None
        base_target_doc.event_date = None
        _retheme(family, base_target_doc)
        sibling_docs = copy.deepcopy(full)
        base_label = solve(query, base_docs)
        sibling_label = solve(query, sibling_docs)
        edit = {
            "kind": "add_detail",
            "document": edited.id,
            "from": None,
            "to": edited.value,
            "target": targets[0].entity,
        }
        rows = [
            _row(
                split=split,
                pair_id=pair_id,
                role="a",
                family=family,
                query=query,
                docs=base_docs,
                label=base_label,
                pair_kind=pair_kind,
                edit=None,
            ),
            _row(
                split=split,
                pair_id=pair_id,
                role="b",
                family=family,
                query=query,
                docs=sibling_docs,
                label=sibling_label,
                pair_kind=pair_kind,
                edit=edit,
            ),
        ]
        return rows

    if pair_kind == "conflict_added":
        support = supports[0]
        conflict = _conflict_doc(family, targets[0], support, rng, counters)
        base_docs = copy.deepcopy(full)
        sibling_docs = copy.deepcopy(full)
        sibling_docs.insert(rng.randrange(len(sibling_docs) + 1), conflict)
        base_label = solve(query, base_docs)
        sibling_label = solve(query, sibling_docs)
        edit = {
            "kind": "add_conflict",
            "document": conflict.id,
            "value": conflict.value,
            "target": targets[0].entity,
        }
        rows = [
            _row(
                split=split,
                pair_id=pair_id,
                role="a",
                family=family,
                query=query,
                docs=base_docs,
                label=base_label,
                pair_kind=pair_kind,
                edit=None,
            ),
            _row(
                split=split,
                pair_id=pair_id,
                role="b",
                family=family,
                query=query,
                docs=sibling_docs,
                label=sibling_label,
                pair_kind=pair_kind,
                edit=edit,
            ),
        ]
        return rows

    if pair_kind == "value_shift":
        base_docs = copy.deepcopy(full)
        sibling_docs = copy.deepcopy(full)
        target_doc = next(doc for doc in sibling_docs if doc.id == supports[0].id)
        old, new = _shift_value(target_doc, targets[0], rng)
        _retheme(family, target_doc)
        base_label = solve(query, base_docs)
        sibling_label = solve(query, sibling_docs)
        edit = {
            "kind": "shift_value",
            "document": supports[0].id,
            "from": old,
            "to": new,
            "target": targets[0].entity,
        }
        rows = [
            _row(
                split=split,
                pair_id=pair_id,
                role="a",
                family=family,
                query=query,
                docs=base_docs,
                label=base_label,
                pair_kind=pair_kind,
                edit=None,
            ),
            _row(
                split=split,
                pair_id=pair_id,
                role="b",
                family=family,
                query=query,
                docs=sibling_docs,
                label=sibling_label,
                pair_kind=pair_kind,
                edit=edit,
            ),
        ]
        return rows

    if pair_kind == "citation_shift":
        base_docs = copy.deepcopy(full)
        sibling_docs = copy.deepcopy(full)
        duplicate = supports[-1]
        edited = next(doc for doc in sibling_docs if doc.id == duplicate.id)
        decoy_entity = _pick(rng, tuple(entity for entity in family.entities if entity != targets[0].entity))
        edited.entity = decoy_entity
        edited.role = "decoy"
        _retheme(family, edited)
        base_label = solve(query, base_docs)
        sibling_label = solve(query, sibling_docs)
        edit = {
            "kind": "drop_support",
            "document": duplicate.id,
            "from": targets[0].entity,
            "to": decoy_entity,
            "target": targets[0].entity,
        }
        rows = [
            _row(
                split=split,
                pair_id=pair_id,
                role="a",
                family=family,
                query=query,
                docs=base_docs,
                label=base_label,
                pair_kind=pair_kind,
                edit=None,
            ),
            _row(
                split=split,
                pair_id=pair_id,
                role="b",
                family=family,
                query=query,
                docs=sibling_docs,
                label=sibling_label,
                pair_kind=pair_kind,
                edit=edit,
            ),
        ]
        return rows

    raise ValueError(f"unknown pair kind {pair_kind!r}")


def build_rows(split: str, count: int, seed: int | None = None) -> list[dict]:
    """Build a split's rows in pair order."""
    if count % 2:
        raise ValueError("a split's row count must be even")
    rng = random.Random(SPLIT_SEEDS[split] if seed is None else seed)
    counters = {family.prefix: 1 for family in FAMILIES}
    rows: list[dict] = []
    for pair_index in range(count // 2):
        rows.extend(build_pair(split, pair_index, rng, counters))
    return rows


def render_target(label: dict) -> str:
    """Render the two-line assistant target from a label."""
    citations = ", ".join(label["citations"]) if label["citations"] else NO_CITATIONS
    answer = label["answer"] if label["status"] == ANSWERABLE else REFUSAL
    return f"CITE: {citations}\nANSWER: {answer}"
