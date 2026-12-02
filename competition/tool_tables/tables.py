"""Fictional local-business tables, split into disjoint table families.

Every value is generated here from a fixed seed; nothing is read from disk or a service. A family keeps one key
column and one integer value column across its three tables, so the same key appears in every table with a
different total. The three table names, and every column name, belong to one split only.
"""

from __future__ import annotations

import hashlib
import json
import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

SEED_BASE = 20261202


@dataclass(frozen=True)
class ColumnSpec:
    name: str
    kind: str


@dataclass(frozen=True)
class TableSpec:
    name: str
    description: str
    columns: tuple[ColumnSpec, ...]


@dataclass(frozen=True)
class OperationSpec:
    name: str
    label: str
    first: str
    second: str
    kind: str  # "difference" or "sum"


@dataclass(frozen=True)
class FamilySpec:
    split: str
    name: str
    key_column: str
    value_column: str
    items: tuple[str, ...]
    tables: tuple[TableSpec, ...]
    operations: tuple[OperationSpec, ...]


def _columns(*specs: tuple[str, str]) -> tuple[ColumnSpec, ...]:
    return tuple(ColumnSpec(name, kind) for name, kind in specs)


FAMILY_SPECS: Mapping[str, FamilySpec] = {
    "bakery": FamilySpec(
        split="train",
        name="bakery",
        key_column="item_code",
        value_column="loaf_count",
        items=("rye-104", "wheat-207", "oat-318", "barley-425", "spelt-512"),
        tables=(
            TableSpec(
                "bakery_tickets",
                "Sale ticket lines for loaves.",
                _columns(
                    ("ticket_ref", "string"),
                    ("item_code", "string"),
                    ("loaf_count", "integer"),
                    ("price_cents", "integer"),
                ),
            ),
            TableSpec(
                "bakery_voids",
                "Ticket lines voided after a sale.",
                _columns(
                    ("ticket_ref", "string"),
                    ("item_code", "string"),
                    ("loaf_count", "integer"),
                    ("price_cents", "integer"),
                ),
            ),
            TableSpec(
                "bakery_batches",
                "Batches baked, one row per batch.",
                _columns(
                    ("batch_ref", "string"),
                    ("item_code", "string"),
                    ("loaf_count", "integer"),
                    ("cost_cents", "integer"),
                ),
            ),
        ),
        operations=(
            OperationSpec("net", "net recorded loaves", "bakery_tickets", "bakery_voids", "difference"),
            OperationSpec("combined", "combined recorded loaves", "bakery_tickets", "bakery_voids", "sum"),
            OperationSpec("batch_surplus", "batch surplus", "bakery_batches", "bakery_tickets", "difference"),
        ),
    ),
    "bike_shop": FamilySpec(
        split="train",
        name="bike_shop",
        key_column="part_code",
        value_column="unit_count",
        items=("chain-11", "brake-22", "wheel-33", "cog-44", "frame-55"),
        tables=(
            TableSpec(
                "bike_repairs",
                "Repair jobs completed and billed.",
                _columns(
                    ("job_ref", "string"),
                    ("part_code", "string"),
                    ("unit_count", "integer"),
                    ("unit_cents", "integer"),
                ),
            ),
            TableSpec(
                "bike_returns",
                "Repair jobs reopened or refunded.",
                _columns(
                    ("job_ref", "string"),
                    ("part_code", "string"),
                    ("unit_count", "integer"),
                    ("unit_cents", "integer"),
                ),
            ),
            TableSpec(
                "bike_parts",
                "Parts kits assembled for jobs.",
                _columns(
                    ("assembly_ref", "string"),
                    ("part_code", "string"),
                    ("unit_count", "integer"),
                    ("cost_cents", "integer"),
                ),
            ),
        ),
        operations=(
            OperationSpec("net", "net completed units", "bike_repairs", "bike_returns", "difference"),
            OperationSpec("combined", "combined recorded units", "bike_repairs", "bike_returns", "sum"),
            OperationSpec("assembly_surplus", "assembly surplus", "bike_parts", "bike_repairs", "difference"),
        ),
    ),
    "pharmacy": FamilySpec(
        split="dev",
        name="pharmacy",
        key_column="drug_code",
        value_column="pack_count",
        items=("amox-10", "metf-20", "insu-30", "salb-40", "ator-50"),
        tables=(
            TableSpec(
                "rx_fills",
                "Prescription fills dispensed.",
                _columns(
                    ("script_ref", "string"),
                    ("drug_code", "string"),
                    ("pack_count", "integer"),
                    ("pack_cents", "integer"),
                ),
            ),
            TableSpec(
                "rx_reversals",
                "Fills reversed after dispensing.",
                _columns(
                    ("script_ref", "string"),
                    ("drug_code", "string"),
                    ("pack_count", "integer"),
                    ("pack_cents", "integer"),
                ),
            ),
            TableSpec(
                "rx_stock",
                "Stock lots received.",
                _columns(
                    ("lot_ref", "string"),
                    ("drug_code", "string"),
                    ("pack_count", "integer"),
                    ("lot_cents", "integer"),
                ),
            ),
        ),
        operations=(
            OperationSpec("net", "net dispensed packs", "rx_fills", "rx_reversals", "difference"),
            OperationSpec("combined", "combined recorded packs", "rx_fills", "rx_reversals", "sum"),
            OperationSpec("stock_surplus", "stock surplus", "rx_stock", "rx_fills", "difference"),
        ),
    ),
    "print_shop": FamilySpec(
        split="dev",
        name="print_shop",
        key_column="paper_code",
        value_column="sheet_count",
        items=("matte-70", "gloss-80", "bond-90", "silk-100", "news-110"),
        tables=(
            TableSpec(
                "print_jobs",
                "Print jobs completed.",
                _columns(
                    ("job_code", "string"),
                    ("paper_code", "string"),
                    ("sheet_count", "integer"),
                    ("sheet_cents", "integer"),
                ),
            ),
            TableSpec(
                "print_waste",
                "Sheets discarded after a job.",
                _columns(
                    ("job_code", "string"),
                    ("paper_code", "string"),
                    ("sheet_count", "integer"),
                    ("sheet_cents", "integer"),
                ),
            ),
            TableSpec(
                "print_rolls",
                "Paper rolls received.",
                _columns(
                    ("roll_ref", "string"),
                    ("paper_code", "string"),
                    ("sheet_count", "integer"),
                    ("roll_cents", "integer"),
                ),
            ),
        ),
        operations=(
            OperationSpec("net", "net printed sheets", "print_jobs", "print_waste", "difference"),
            OperationSpec("combined", "combined recorded sheets", "print_jobs", "print_waste", "sum"),
            OperationSpec("roll_surplus", "roll surplus", "print_rolls", "print_jobs", "difference"),
        ),
    ),
    "greenhouse": FamilySpec(
        split="test",
        name="greenhouse",
        key_column="crop_code",
        value_column="crate_count",
        items=("basil-01", "mint-02", "thyme-03", "dill-04", "sage-05"),
        tables=(
            TableSpec(
                "gh_harvests",
                "Crates harvested.",
                _columns(
                    ("harvest_ref", "string"),
                    ("crop_code", "string"),
                    ("crate_count", "integer"),
                    ("crate_cents", "integer"),
                ),
            ),
            TableSpec(
                "gh_losses",
                "Crates lost after harvest.",
                _columns(
                    ("harvest_ref", "string"),
                    ("crop_code", "string"),
                    ("crate_count", "integer"),
                    ("crate_cents", "integer"),
                ),
            ),
            TableSpec(
                "gh_beds",
                "Crates planted by bed.",
                _columns(
                    ("bed_ref", "string"),
                    ("crop_code", "string"),
                    ("crate_count", "integer"),
                    ("bed_cents", "integer"),
                ),
            ),
        ),
        operations=(
            OperationSpec("net", "net harvested crates", "gh_harvests", "gh_losses", "difference"),
            OperationSpec("combined", "combined recorded crates", "gh_harvests", "gh_losses", "sum"),
            OperationSpec("bed_surplus", "bed surplus", "gh_beds", "gh_harvests", "difference"),
        ),
    ),
    "tool_library": FamilySpec(
        split="test",
        name="tool_library",
        key_column="item_tag",
        value_column="loan_count",
        items=("drill-1", "saw-2", "level-3", "plane-4", "vise-5"),
        tables=(
            TableSpec(
                "tool_loans",
                "Tool loans checked out.",
                _columns(
                    ("loan_ref", "string"),
                    ("item_tag", "string"),
                    ("loan_count", "integer"),
                    ("fine_cents", "integer"),
                ),
            ),
            TableSpec(
                "tool_returns",
                "Tool loans checked back in.",
                _columns(
                    ("loan_ref", "string"),
                    ("item_tag", "string"),
                    ("loan_count", "integer"),
                    ("fine_cents", "integer"),
                ),
            ),
            TableSpec(
                "tool_shelf",
                "Tools placed on the shelf.",
                _columns(
                    ("shelf_ref", "string"),
                    ("item_tag", "string"),
                    ("loan_count", "integer"),
                    ("shelf_cents", "integer"),
                ),
            ),
        ),
        operations=(
            OperationSpec("net", "net loaned tools", "tool_loans", "tool_returns", "difference"),
            OperationSpec("combined", "combined recorded loans", "tool_loans", "tool_returns", "sum"),
            OperationSpec("shelf_surplus", "shelf surplus", "tool_shelf", "tool_loans", "difference"),
        ),
    ),
}

SPLIT_FAMILIES: Mapping[str, tuple[str, ...]] = {
    "train": ("bakery", "bike_shop"),
    "dev": ("pharmacy", "print_shop"),
    "test": ("greenhouse", "tool_library"),
}

SPLITS: tuple[str, ...] = tuple(SPLIT_FAMILIES)


def family(name: str) -> FamilySpec:
    """Return the spec named ``name`` or raise, so a typo fails at the call rather than in a later lookup."""
    try:
        return FAMILY_SPECS[name]
    except KeyError:
        raise KeyError(f"unknown table family {name!r}; known: {', '.join(sorted(FAMILY_SPECS))}") from None


def tables_for_split(split: str) -> dict[str, dict[str, Any]]:
    """Build the tables of one split, keyed by family then table.

    The result is fresh on every call and safe for a read-only tool to hold. A family's ``value_column`` totals
    differ across its three tables for every key, so a value read from the wrong table is visibly wrong.
    """
    if split not in SPLIT_FAMILIES:
        raise KeyError(f"unknown split {split!r}; known: {', '.join(SPLITS)}")
    built: dict[str, dict[str, Any]] = {}
    for family_index, family_name in enumerate(SPLIT_FAMILIES[split]):
        spec = FAMILY_SPECS[family_name]
        rng = random.Random(SEED_BASE + 100 * SPLITS.index(split) + 10 * family_index)
        table_rows: dict[str, list[dict[str, Any]]] = {}
        for table_index, table in enumerate(spec.tables):
            rows = []
            for item_index, item in enumerate(spec.items):
                for row_index in range(2):
                    row: dict[str, Any] = {spec.key_column: item, spec.value_column: rng.randint(1, 40)}
                    for column in table.columns:
                        if column.name in (spec.key_column, spec.value_column):
                            continue
                        if column.kind == "string":
                            row[column.name] = f"{family_name[:3]}-{table_index}-{item_index}-{row_index}"
                        else:
                            row[column.name] = rng.randint(100, 900)
                    rows.append(row)
            table_rows[table.name] = rows
        _separate_value_totals(spec, table_rows)
        built[family_name] = {
            table.name: {
                "description": table.description,
                "columns": [{"name": column.name, "type": column.kind} for column in table.columns],
                "rows": table_rows[table.name],
            }
            for table in spec.tables
        }
    return built


def _separate_value_totals(spec: FamilySpec, table_rows: Mapping[str, list[dict[str, Any]]]) -> None:
    """Keep the three per-key totals distinct; a shared total would erase the value conflict under test."""
    for item in spec.items:
        for _ in range(12):
            totals = {
                table: sum(row[spec.value_column] for row in rows if row[spec.key_column] == item)
                for table, rows in table_rows.items()
            }
            if len(set(totals.values())) == len(totals):
                break
            # Nudge the table whose total collides with an earlier one, staying inside the generator's range.
            seen: set[int] = set()
            for table, rows in table_rows.items():
                total = totals[table]
                if total in seen:
                    row = next(row for row in rows if row[spec.key_column] == item)
                    row[spec.value_column] = row[spec.value_column] + 1 if row[spec.value_column] < 40 else 39
                    break
                seen.add(total)
        else:
            raise RuntimeError(f"could not separate {spec.name} totals for {item!r}")


def build_all_tables() -> dict[str, dict[str, dict[str, Any]]]:
    """Build every split's tables, in split order."""
    return {split: tables_for_split(split) for split in SPLITS}


def canonical_json(value: Any) -> str:
    """One stable serialization for digests and for the tool's JSON observations."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def tables_digest() -> str:
    """SHA-256 over every split's generated tables, so a changed seed or row fails the manifest check."""
    return hashlib.sha256(canonical_json(build_all_tables()).encode("utf-8")).hexdigest()


def column_names(table: Mapping[str, Any]) -> tuple[str, ...]:
    """The table's column names in declaration order."""
    return tuple(column["name"] for column in table["columns"])


def value_totals(spec: FamilySpec, tables: Mapping[str, Mapping[str, Any]]) -> dict[str, dict[str, int]]:
    """Per table and key, the sum of the family's value column."""
    totals: dict[str, dict[str, int]] = {}
    for table_name, table in tables.items():
        keyed: dict[str, int] = {}
        for row in table["rows"]:
            key = row[spec.key_column]
            keyed[key] = keyed.get(key, 0) + int(row[spec.value_column])
        totals[table_name] = keyed
    return totals


def family_operations(spec: FamilySpec) -> Sequence[OperationSpec]:
    """The operations a family's questions draw from."""
    return spec.operations
