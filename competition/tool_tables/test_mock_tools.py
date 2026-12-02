"""Local tests for the mock tools, the generator and the audit.

Run from the repository root: ``PYTHONPATH=competition python3 -m unittest tool_tables.test_mock_tools -v``.
"""

from __future__ import annotations

import copy
import json
import tempfile
import unittest
from pathlib import Path

from .audit import audit_dataset, audit_rows, audit_tool_isolation
from .generator import REFUSAL, build_rows, canonical_json, tool_schemas, write_dataset
from .grading import answer_score, episode_objective, sequence_score
from .mock_tools import ToolStore, handle_request, render_observation
from .tables import SPLIT_FAMILIES, tables_for_split


def _store(split: str = "train", family: str = "bakery", active: list[str] | None = None) -> ToolStore:
    tables = tables_for_split(split)
    family_tables = tables[family]
    names = list(family_tables) if active is None else active
    return ToolStore(family_tables, names)


class MockToolTests(unittest.TestCase):
    def test_sum_values_reads_only_the_named_table(self) -> None:
        store = _store()
        first = store.call(
            "sum_values",
            {
                "table": "bakery_tickets",
                "value_column": "loaf_count",
                "key_column": "item_code",
                "key_value": "rye-104",
            },
        )
        second = store.call(
            "sum_values",
            {
                "table": "bakery_voids",
                "value_column": "loaf_count",
                "key_column": "item_code",
                "key_value": "rye-104",
            },
        )
        self.assertTrue(first.ok)
        self.assertTrue(second.ok)
        self.assertNotEqual(first.value, second.value)

    def test_list_active_tables_is_sorted_to_the_store(self) -> None:
        store = _store(active=["bakery_voids", "bakery_tickets"])
        result = store.call("list_active_tables", {})
        self.assertTrue(result.ok)
        names = [table["table"] for table in result.value["active"]]
        self.assertEqual(names, ["bakery_tickets", "bakery_voids"])

    def test_read_rows_range_and_offset(self) -> None:
        store = _store()
        result = store.call(
            "read_rows",
            {"table": "bakery_tickets", "key_column": "item_code", "key_value": "rye-104", "limit": 1, "offset": 1},
        )
        self.assertTrue(result.ok)
        self.assertEqual(result.value["total"], 2)
        self.assertEqual(len(result.value["rows"]), 1)
        for value, code in ((0, "range"), (6, "range"), (-1, "range"), (21, "range"), ("2", "wrong_type")):
            argument = "offset" if value in (-1, 21) else "limit"
            outcome = store.call(
                "read_rows",
                {
                    "table": "bakery_tickets",
                    "key_column": "item_code",
                    "key_value": "rye-104",
                    argument: value,
                    "offset" if argument == "limit" else "limit": 0,
                },
            )
            self.assertFalse(outcome.ok)
            self.assertEqual(outcome.issue.code, code)

    def test_argument_errors_are_deterministic(self) -> None:
        store = _store(active=["bakery_tickets"])
        cases = [
            (
                "sum_values",
                {
                    "table": "bakery_voids",
                    "value_column": "loaf_count",
                    "key_column": "item_code",
                    "key_value": "rye-104",
                },
                "inactive_table",
            ),
            (
                "sum_values",
                {"table": "nope", "value_column": "loaf_count", "key_column": "item_code", "key_value": "rye-104"},
                "unknown_table",
            ),
            (
                "sum_values",
                {"table": "bakery_tickets", "value_column": "item", "key_column": "item_code", "key_value": "rye-104"},
                "unknown_column",
            ),
            (
                "sum_values",
                {
                    "table": "bakery_tickets",
                    "value_column": "loaf_count",
                    "key_column": "item_code",
                    "key_value": "missing",
                },
                "no_rows",
            ),
            (
                "sum_values",
                {"table": "bakery_tickets", "value_column": "loaf_count", "key_column": "item_code"},
                "missing_argument",
            ),
            (
                "sum_values",
                {
                    "table": "bakery_tickets",
                    "value_column": "loaf_count",
                    "key_column": "item_code",
                    "key_value": "rye-104",
                    "filters": {},
                },
                "unknown_argument",
            ),
            (
                "sum_values",
                {"table": 5, "value_column": "loaf_count", "key_column": "item_code", "key_value": "rye-104"},
                "wrong_type",
            ),
            (
                "read_rows",
                {"table": "bakery_tickets", "key_column": "item_code", "key_value": "x" * 49, "limit": 1, "offset": 0},
                "range",
            ),
            ("nope", {}, "unknown_tool"),
        ]
        for name, arguments, code in cases:
            outcome = store.call(name, arguments)
            self.assertFalse(outcome.ok, (name, arguments))
            self.assertEqual(outcome.issue.code, code, (name, arguments, outcome.issue.message))

    def test_handle_request_is_strict_json(self) -> None:
        store = _store()
        request = canonical_json(
            {
                "tool": "sum_values",
                "arguments": {
                    "table": "bakery_tickets",
                    "value_column": "loaf_count",
                    "key_column": "item_code",
                    "key_value": "rye-104",
                },
            }
        )
        response = json.loads(handle_request(request, store))
        self.assertTrue(response["ok"])
        self.assertIsInstance(response["value"], int)
        for raw, code in (
            ("not json", "invalid_json"),
            ("[]", "invalid_request"),
            ('{"tool": "sum_values"}', "invalid_request"),
            ('{"tool": "sum_values", "arguments": {}, "extra": 1}', "invalid_request"),
            ('{"tool": "sum_values", "arguments": []}', "invalid_request"),
            ("x" * 9000, "range"),
        ):
            response = json.loads(handle_request(raw, store))
            self.assertFalse(response["ok"])
            self.assertEqual(response["error"]["code"], code)

    def test_observations_are_plain_text(self) -> None:
        store = _store(active=["bakery_tickets"])
        outcome = store.call(
            "sum_values",
            {
                "table": "bakery_tickets",
                "value_column": "loaf_count",
                "key_column": "item_code",
                "key_value": "rye-104",
            },
        )
        self.assertEqual(render_observation(outcome), str(outcome.value))
        refusal = store.call(
            "sum_values",
            {"table": "bakery_voids", "value_column": "loaf_count", "key_column": "item_code", "key_value": "rye-104"},
        )
        self.assertTrue(render_observation(refusal).startswith("Error: "))

    def test_tools_have_no_file_process_or_network_import(self) -> None:
        self.assertEqual(audit_tool_isolation(), [])


class GeneratorAuditTests(unittest.TestCase):
    def test_generated_rows_pass_the_audit(self) -> None:
        rows = build_rows("dev", pairs=3, recoveries=2, seed=7)
        report = audit_rows(rows, "dev", tables_for_split("dev"), enforce_shortcut_gates=False)
        self.assertEqual(report["errors"], [])
        self.assertEqual(report["stats"]["rows"], 8)

    def test_pair_gate_rejects_a_tampered_final(self) -> None:
        rows = copy.deepcopy(build_rows("dev", pairs=2, recoveries=0, seed=11))
        answer_row = next(row for row in rows if row["reference"]["label"] == "answer")
        answer_row["messages"][-1]["content"] = "999"
        report = audit_rows(rows, "dev", tables_for_split("dev"), enforce_shortcut_gates=False)
        self.assertTrue(any("recomputed" in error or "final" in error for error in report["errors"]))

    def test_audit_rejects_a_tampered_scope(self) -> None:
        rows = copy.deepcopy(build_rows("dev", pairs=2, recoveries=0, seed=13))
        refusal = next(row for row in rows if row["reference"]["label"] == "refuse")
        refusal["session"]["active_tables"].append(refusal["reference"]["required_tables"][0])
        refusal["reference"]["active_tables"].append(refusal["reference"]["required_tables"][0])
        report = audit_rows(rows, "dev", tables_for_split("dev"), enforce_shortcut_gates=False)
        self.assertTrue(report["errors"])

    def test_pair_gate_rejects_a_tampered_tool_observation(self) -> None:
        rows = copy.deepcopy(build_rows("dev", pairs=2, recoveries=0, seed=17))
        answer_row = next(row for row in rows if row["reference"]["label"] == "answer")
        answer_row["messages"][3]["content"] = "{}"
        report = audit_rows(rows, "dev", tables_for_split("dev"), enforce_shortcut_gates=False)
        self.assertTrue(any("observation" in error for error in report["errors"]))

    def test_generated_dataset_and_manifest_pass(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            counts = dict.fromkeys(SPLIT_FAMILIES, (1, 1))
            write_dataset(root, counts)
            report = audit_dataset(root, enforce_shortcut_gates=False)
            self.assertEqual(report["errors"], [])
            data = root / "sft" / "dev.jsonl"
            data.write_text(data.read_text(encoding="utf-8") + "\n", encoding="utf-8")
            report = audit_dataset(root, enforce_shortcut_gates=False)
            self.assertTrue(any("manifest" in error for error in report["errors"]))
            manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["counts"]["dev"]["rows"], 3)

    def test_tool_schemas_are_frozen(self) -> None:
        schemas = tool_schemas()
        self.assertEqual(
            [schema["function"]["name"] for schema in schemas], ["list_active_tables", "sum_values", "read_rows"]
        )
        self.assertEqual(schemas[2]["function"]["parameters"]["properties"]["limit"]["minimum"], 1)

    def test_refusal_constant_is_not_a_shortcut(self) -> None:
        rows = build_rows("train", pairs=20, recoveries=0, seed=19)
        report = audit_rows(rows, "train", tables_for_split("train"), enforce_shortcut_gates=False)
        self.assertEqual(report["errors"], [])
        self.assertEqual(report["stats"]["decoy_second_table"], 0)
        self.assertEqual(report["stats"]["naive_first_table"], 0)


class GradingTests(unittest.TestCase):
    def test_reference_rows_score_one(self) -> None:
        rows = build_rows("dev", pairs=1, recoveries=1, seed=29)
        for row in rows:
            final = row["messages"][-1]["content"]
            self.assertEqual(answer_score(final, row["answer"]), 1.0)
            self.assertEqual(sequence_score(row["messages"], row["reference"]), 1.0)
            self.assertEqual(episode_objective(final, row["answer"], row["messages"], row["reference"]), 1.0)

    def test_refusal_needs_a_scope_listing(self) -> None:
        rows = build_rows("dev", pairs=1, recoveries=0, seed=31)
        row = next(row for row in rows if row["reference"]["label"] == "refuse")
        no_calls = row["messages"][:2] + [{"role": "assistant", "content": REFUSAL}]
        self.assertEqual(sequence_score(no_calls, row["reference"]), 0.0)
        with_listing = row["messages"][:4] + [{"role": "assistant", "content": REFUSAL}]
        self.assertEqual(sequence_score(with_listing, row["reference"]), 1.0)

    def test_unknown_tool_and_inactive_table_score_zero(self) -> None:
        row = next(
            row for row in build_rows("dev", pairs=1, recoveries=0, seed=37) if row["reference"]["label"] == "answer"
        )
        unknown = row["messages"][:2] + [
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "lookup", "arguments": "{}"}}],
            }
        ]
        self.assertEqual(sequence_score(unknown, row["reference"]), 0.0)
        inactive = row["messages"][:2] + [
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "c2",
                        "type": "function",
                        "function": {
                            "name": "sum_values",
                            "arguments": canonical_json(
                                {
                                    "table": "rx_stock",
                                    "value_column": "pack_count",
                                    "key_column": "drug_code",
                                    "key_value": "amox-10",
                                }
                            ),
                        },
                    }
                ],
            }
        ]
        self.assertEqual(sequence_score(inactive, row["reference"]), 0.0)


class RowShapeTests(unittest.TestCase):
    def test_grpo_row_has_no_tools_and_a_hidden_reference(self) -> None:
        rows = build_rows("test", pairs=1, recoveries=0, seed=23)
        row = rows[0]
        self.assertEqual([message["role"] for message in row["messages"][:2]], ["system", "user"])
        self.assertIsInstance(row["answer"], str)
        self.assertIsInstance(row["session"], dict)
        self.assertIsInstance(row["reference"], dict)
        self.assertEqual(row["tools"], tool_schemas())


if __name__ == "__main__":
    unittest.main()
