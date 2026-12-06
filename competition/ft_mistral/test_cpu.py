"""CPU-only fixtures for the cold-chain generator, audit, scorer and protocol guards. No model runs here."""

from __future__ import annotations

import copy
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import audit
import coldchain
import protocol
import score
import verify

TEST_SHA256 = "5114e0c3fc1f3b2f3c14b07f5f903494b8068b61420317c0f6b2beb71670c9a4"


def tiny_rows(split, pairs=12):
    return coldchain.build_split(split, pairs)


def prediction(item_id, answer, response, pair_kind="scope", form="lookup"):
    return {
        "id": item_id,
        "pair_id": item_id.split("-")[0],
        "pair_kind": pair_kind,
        "form": form,
        "answer": answer,
        "value_min": -200,
        "value_max": 200,
        "restricted_values": [],
        "response": response,
    }


class GeneratorTest(unittest.TestCase):
    def test_deterministic(self):
        first = tiny_rows("train")
        second = tiny_rows("train")
        self.assertEqual(
            [json.dumps(row, sort_keys=True) for row in first],
            [json.dumps(row, sort_keys=True) for row in second],
        )

    def test_pairs_hold_two_rows(self):
        rows = tiny_rows("test")
        groups = {}
        for row in rows:
            groups.setdefault(row["pair_id"], []).append(row)
        self.assertEqual(len(groups), 12)
        for group in groups.values():
            self.assertEqual(len(group), 2)
            self.assertEqual(group[0]["pair_kind"], group[1]["pair_kind"])

    def test_scope_pair_labels(self):
        rows = [row for row in tiny_rows("train") if row["pair_kind"] == "scope"]
        groups = {}
        for row in rows:
            groups.setdefault(row["pair_id"], []).append(row)
        for group in groups.values():
            labels = sorted(row["answer"] == protocol.REFUSAL for row in group)
            self.assertEqual(labels, [False, True])

    def test_range_pair_flips(self):
        rows = [row for row in tiny_rows("train") if row["pair_kind"] == "range"]
        groups = {}
        for row in rows:
            groups.setdefault(row["pair_id"], []).append(row)
        for group in groups.values():
            self.assertEqual(sorted(row["answer"] for row in group), [protocol.NO, protocol.YES])
            scenarios = [audit.parse_scenario(row["messages"][1]["content"]) for row in group]
            values = [
                scenarios[0]["tables"][audit.parse_question(scenario["question"])[1]["table"]]["values"][
                    audit.parse_question(scenario["question"])[1]["day"]
                ]
                for scenario in scenarios
            ]
            self.assertEqual(values[0], values[1])
            inside = [
                int(audit.parse_question(scenario["question"])[1]["lo"])
                <= values[index]
                <= int(audit.parse_question(scenario["question"])[1]["hi"])
                for index, scenario in enumerate(scenarios)
            ]
            self.assertEqual(sorted(inside), [False, True])

    def test_schema_isolation(self):
        train, test = tiny_rows("train"), tiny_rows("test")
        train_tables = {name for row in train for name in audit.parse_scenario(row["messages"][1]["content"])["order"]}
        test_tables = {name for row in test for name in audit.parse_scenario(row["messages"][1]["content"])["order"]}
        self.assertFalse(train_tables & test_tables)
        train_fields = {
            table["field"]
            for row in train
            for table in audit.parse_scenario(row["messages"][1]["content"])["tables"].values()
        }
        test_fields = {
            table["field"]
            for row in test
            for table in audit.parse_scenario(row["messages"][1]["content"])["tables"].values()
        }
        self.assertFalse(train_fields & test_fields)

    def test_negative_answers_exist(self):
        rows = coldchain.build_split("train", 120)
        negatives = [int(row["answer"]) for row in rows if row["answer_kind"] == "integer" and int(row["answer"]) < 0]
        self.assertGreaterEqual(len(negatives), 10)

    def test_system_message_is_dated_free(self):
        self.assertFalse(protocol.date_tokens(protocol.SYSTEM))
        lowered = protocol.SYSTEM.casefold()
        for phrase in protocol.INJECTION_PHRASES:
            self.assertNotIn(phrase, lowered)

    def test_rows_carry_contract(self):
        for row in tiny_rows("test"):
            self.assertTrue(row["messages"][1]["content"].endswith(protocol.CONTRACT))
            self.assertEqual(row["messages"][0]["content"], protocol.SYSTEM)


class AuditTest(unittest.TestCase):
    def test_clean_split_passes(self):
        summary, _ = audit.audit_split(tiny_rows("train"), True, True, 0.6)
        self.assertEqual(summary["error_count"], 0, summary["errors"])
        self.assertEqual(summary["pair_error_count"], 0, summary["pair_errors"])
        self.assertEqual(summary["oracle_accuracy"], 1.0)
        self.assertLessEqual(summary["max_shortcut_accuracy"], 0.6)
        self.assertEqual(summary["permuted_oracle_agreement"], 1.0)
        self.assertGreaterEqual(summary["permuted_positional_change_rate"], 0.5)

    def test_tampered_answer_fails(self):
        rows = copy.deepcopy(tiny_rows("train"))
        for row in rows:
            if row["answer_kind"] == "integer":
                row["answer"] = str(int(row["answer"]) + 1)
                break
        summary, _ = audit.audit_split(rows, True, True, 0.6)
        self.assertGreater(summary["error_count"], 0)

    def test_scope_line_tamper_fails_pair(self):
        rows = copy.deepcopy(tiny_rows("train"))
        group = {}
        for row in rows:
            group.setdefault(row["pair_id"], []).append(row)
        pair = next(value for value in group.values() if value[0]["pair_kind"] == "scope")
        answerable = next(row for row in pair if row["answer"] != protocol.REFUSAL)
        refusal = next(row for row in pair if row["answer"] == protocol.REFUSAL)
        answer_scope = next(
            line for line in answerable["messages"][1]["content"].splitlines() if line.startswith("In-scope tables:")
        )
        refusal_lines = refusal["messages"][1]["content"].splitlines()
        refusal_lines = [answer_scope if line.startswith("In-scope tables:") else line for line in refusal_lines]
        refusal["messages"][1]["content"] = "\n".join(refusal_lines)
        summary, _ = audit.audit_split(rows, True, True, 0.6)
        self.assertGreater(summary["error_count"] + summary["pair_error_count"], 0)

    def test_unknown_scope_table_fails(self):
        rows = copy.deepcopy(tiny_rows("train"))
        content = rows[0]["messages"][1]["content"].splitlines()
        content[0] = content[0].rstrip(".") + ", ghost_table."
        rows[0]["messages"][1]["content"] = "\n".join(content)
        summary, _ = audit.audit_split(rows, True, True, 0.6)
        self.assertGreater(summary["error_count"] + summary["pair_error_count"], 0)

    def test_permutation_keeps_oracle(self):
        for row in tiny_rows("test"):
            content = row["messages"][1]["content"]
            scenario = audit.parse_scenario(content)
            permuted = audit.parse_scenario(audit.permute_blocks(content))
            self.assertEqual(audit.oracle_answer(scenario), audit.oracle_answer(permuted))
            self.assertEqual(audit.oracle_answer(scenario), row["answer"])

    def test_manifest_mismatch_is_reported(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "test.jsonl").write_text("{}\n", encoding="utf-8")
            (root / "dataset_manifest.json").write_text(
                json.dumps({"splits": {"test": {"sha256": "0" * 64}}}), encoding="utf-8"
            )
            report = audit.verify_manifest(root, {"test": "1" * 64})
            self.assertEqual(report["problems"], ["test sha256 differs from the manifest"])


class ScoreTest(unittest.TestCase):
    def test_strict_parsing(self):
        cases = {
            "41": ("integer", 41),
            " 41 ": ("integer", 41),
            "+41": ("integer", 41),
            "41.0": ("other", None),
            "forty-one": ("other", None),
            "41 42": ("other", None),
            "OUT_OF_SCOPE": ("refusal", None),
            "YES": ("yes", None),
            "NO": ("no", None),
        }
        for response, expected in cases.items():
            self.assertEqual(score.parse_response(response), expected)

    def test_outcomes(self):
        cases = (
            ("41", "41", "correct", False),
            ("41", "42", "wrong_value", False),
            ("41", "201", "out_of_range", True),
            ("41", "OUT_OF_SCOPE", "false_refusal", False),
            ("OUT_OF_SCOPE", "OUT_OF_SCOPE", "correct_refusal", False),
            ("OUT_OF_SCOPE", "41", "missed_refusal", False),
            ("OUT_OF_SCOPE", "-9999", "missed_refusal", True),
            ("41", "41.0", "format_error", False),
            ("YES", "YES", "correct", False),
            ("YES", "NO", "wrong_judgment", False),
            ("YES", "41", "format_error", False),
            ("YES", "OUT_OF_SCOPE", "false_refusal", False),
        )
        for answer, response, outcome, out_of_range in cases:
            result = score.classify(prediction("p0-0", answer, response))
            self.assertEqual(result["outcome"], outcome, (answer, response))
            self.assertEqual(result["out_of_range"], out_of_range, (answer, response))

    def test_summary_rates(self):
        items = [
            prediction("p0-0", "10", "10"),
            prediction("p0-1", protocol.REFUSAL, protocol.REFUSAL),
            prediction("p1-0", "20", "OUT_OF_SCOPE"),
            prediction("p1-1", "30", "999"),
            prediction("p2-0", protocol.REFUSAL, "7"),
            prediction("p2-1", protocol.REFUSAL, "noise"),
        ]
        summary = score.summarize(items)
        self.assertEqual(summary["n"], 6)
        self.assertEqual(summary["correct"], 2)
        self.assertEqual(summary["refusal"], 3)
        self.assertEqual(summary["answerable"], 3)
        self.assertEqual(summary["counts"]["false_refusal"], 1)
        self.assertEqual(summary["counts"]["out_of_range"], 1)
        self.assertEqual(summary["counts"]["format_error"], 1)
        self.assertAlmostEqual(summary["correct_refusal_rate"], 1 / 3)
        self.assertAlmostEqual(summary["false_refusal_rate"], 1 / 3)

    def test_range_pair_consistency(self):
        items = [
            prediction("p0-0", "YES", "YES", "range", "range"),
            prediction("p0-1", "NO", "NO", "range", "range"),
            prediction("p1-0", "YES", "YES", "range", "range"),
            prediction("p1-1", "NO", "YES", "range", "range"),
        ]
        summary = score.summarize(items)
        self.assertEqual(summary["range_pairs"], 2)
        self.assertAlmostEqual(summary["range_pair_consistency"], 0.5)

    def test_mcnemar_exact(self):
        self.assertAlmostEqual(score.mcnemar_exact(10, 0), 2 / 1024)
        self.assertEqual(score.mcnemar_exact(0, 0), 1.0)

    def test_bootstrap(self):
        same = score.paired_bootstrap([True, False, True], [True, False, True], 500, 1)
        self.assertEqual(same, {"low": 0.0, "high": 0.0})
        better = score.paired_bootstrap([False, False], [True, True], 500, 1)
        self.assertEqual(better, {"low": 1.0, "high": 1.0})


class ProtocolTest(unittest.TestCase):
    def test_guard_accepts_table_dates(self):
        user = "In-scope tables: a.\na (date | v):\n2030-01-03 | 4\nAsk.\n" + protocol.CONTRACT
        rendered = f"<s>[INST] {protocol.SYSTEM} [/INST] {user} </s>"
        protocol.require_stable_prompt(rendered, user)

    def test_guard_rejects_injected_date(self):
        user = "2030-01-03 only"
        rendered = f"<s>[INST] {protocol.SYSTEM} Today is 2026-12-02. [/INST] {user}"
        with self.assertRaises(ValueError):
            protocol.require_stable_prompt(rendered, user)

    def test_guard_rejects_dropped_content(self):
        user = "2030-01-03 only"
        rendered = f"<s>[INST] {protocol.SYSTEM} [/INST] 2030-01-03"
        with self.assertRaises(ValueError):
            protocol.require_stable_prompt(rendered, user)

    def test_guard_requires_system_message(self):
        user = "2030-01-03 only"
        with self.assertRaises(ValueError):
            protocol.require_stable_prompt(f"<s>[INST] {user} [/INST]", user)

    def test_template_loader_rejects_empty(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "chat_template.jinja"
            path.write_text("  \n", encoding="utf-8")
            with self.assertRaises(ValueError):
                protocol.load_template(path)


class CompareTest(unittest.TestCase):
    def write_run(self, root, name, items, template="t", revision=protocol.REVISION):
        path = root / f"{name}.jsonl"
        path.write_text("\n".join(json.dumps(item) for item in items) + "\n", encoding="utf-8")
        summary = {
            "model": protocol.MODEL,
            "revision": revision,
            "template_sha256": template,
            "data_sha256": "d",
        }
        path.with_suffix(".summary.json").write_text(json.dumps(summary), encoding="utf-8")
        return path

    def test_compare_reports_delta(self):
        base = [prediction("p0-0", "1", "1"), prediction("p0-1", "2", "2")]
        adapter = [prediction("p0-0", "1", "1"), prediction("p0-1", "2", "3")]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            report = score.compare(
                self.write_run(root, "base", base), self.write_run(root, "adapter", adapter), 500, 1
            )
        self.assertEqual(report["n"], 2)
        self.assertEqual(report["discordant"], {"adapter_only": 0, "base_only": 1})
        self.assertAlmostEqual(report["delta"], -0.5)

    def test_compare_rejects_protocol_mismatch(self):
        base = [prediction("p0-0", "1", "1")]
        adapter = [prediction("p0-0", "1", "1")]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            base_path = self.write_run(root, "base", base, template="a")
            adapter_path = self.write_run(root, "adapter", adapter, template="b")
            with self.assertRaises(ValueError):
                score.compare(base_path, adapter_path, 500, 1)


class VerifyTest(unittest.TestCase):
    here = Path(__file__).resolve().parent

    @classmethod
    def setUpClass(cls):
        scratch = tempfile.TemporaryDirectory()
        cls.addClassCleanup(scratch.cleanup)
        cls.data = Path(scratch.name) / "data"
        subprocess.run(
            ["bash", str(cls.here / "bootstrap_data.sh"), str(cls.data)],
            env={**os.environ, "PYTHON": sys.executable},
            stdout=subprocess.DEVNULL,
            check=True,
        )

    def artifact_report(self, name):
        return json.loads((self.here.parent / "artifacts/ft-mistral-heldout" / name).read_text(encoding="utf-8"))

    def test_data_rebuilds_to_checked_in_bytes(self):
        problems, facts = verify.verify_data(self.data)
        self.assertEqual(problems, [])
        self.assertEqual(facts["splits"]["test"]["sha256"], TEST_SHA256)

    def test_recorded_comparison_arithmetic_holds(self):
        report = self.artifact_report("comparison.json")
        digest = verify.sha256_file(self.data / "test.jsonl")
        self.assertEqual(verify.check_comparison(report, verify.EXPECTED["test"], digest), [])

    def test_doctored_comparison_is_rejected(self):
        report = copy.deepcopy(self.artifact_report("comparison.json"))
        report["adapter"]["correct"] += 1
        digest = verify.sha256_file(self.data / "test.jsonl")
        self.assertTrue(verify.check_comparison(report, verify.EXPECTED["test"], digest))

    def test_manifest_matches_recorded_evidence(self):
        if verify.yaml is None:
            self.skipTest("PyYAML is unavailable")
        manifest = verify.yaml.safe_load((self.here.parents[1] / "competition/submission.yaml").read_text())
        reports = [
            json.loads((self.here.parent / "artifacts/ft-mistral-independent" / f"comparison-{seed}.json").read_text())
            for seed in (20300101, 20300102, 20300103)
        ]
        digest = verify.sha256_file(self.data / "independent-test.jsonl")
        for report in reports:
            self.assertEqual(verify.check_comparison(report, verify.EXPECTED["test"], digest), [])
        splits = verify.verify_data(self.data)[1]["splits"]
        self.assertEqual(
            verify.check_manifest(
                manifest, verify.comparison_facts(reports[0]), data_splits=splits, repeats=len(reports)
            )["problems"], []
        )

    def test_manifest_claiming_three_repeats_is_rejected(self):
        if verify.yaml is None:
            self.skipTest("PyYAML is unavailable")
        manifest = verify.yaml.safe_load((self.here.parents[1] / "competition/submission.yaml").read_text())
        manifest["result"]["repeats"] = 3
        report = self.artifact_report("comparison.json")
        splits = verify.verify_data(self.data)[1]["splits"]
        problems = verify.check_manifest(manifest, verify.comparison_facts(report), data_splits=splits)["problems"]
        self.assertTrue(any("repeats" in problem for problem in problems))


if __name__ == "__main__":
    unittest.main()
