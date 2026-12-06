from __future__ import annotations

from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import socket
import tempfile
import unittest
from unittest import mock

from grading import cli
from grading.budget import load_budget
from grading.offline import OfflineBlocked, run_offline_validation, write_offline_validation
from tests.helpers import PACKAGE_ROOT
from tests.test_budget import confirmed_budget


class OfflineValidationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.budget = load_budget(PACKAGE_ROOT / "data/budget.json")
        cls.offline_run = run_offline_validation(cls.budget)

    def test_budget_gate_is_closed_and_all_checks_pass(self):
        validation = self.offline_run.validation
        self.assertFalse(validation["budget_gate"]["live_allowed"])
        self.assertTrue(validation["checks_ok"], validation["checks"])
        self.assertFalse(validation["authoritative"])
        self.assertFalse(validation["live_evidence"])
        self.assertFalse(validation["network_used"])
        self.assertFalse(validation["billed"])

    def test_holdout_has_eight_classes_with_at_least_ten_each(self):
        validation = self.offline_run.validation
        self.assertEqual(validation["holdout"]["total"], 96)
        for label, count in validation["holdout"]["counts"].items():
            self.assertGreaterEqual(count, 10, label)
        self.assertEqual(len(validation["holdout"]["counts"]), 8)

    def test_holdout_comparison_is_full(self):
        report = self.offline_run.validation["holdout_report"]
        self.assertEqual(report["counts"]["ok"], 96)
        self.assertEqual(report["counts"]["invalid"], 0)
        self.assertEqual(report["counts"]["error"], 0)
        self.assertEqual(report["agreement"]["matches"], 96)
        self.assertEqual(report["pass_fail"]["matches"], 96)
        self.assertEqual(
            report["criterion_agreement"]["criteria_exact"],
            report["criterion_agreement"]["criteria_total"],
        )
        self.assertTrue(report["fail_closed"]["ok"])

    def test_reason_boundary_is_200_ok_201_flagged_241_invalid(self):
        rows = {row["requested_length"]: row for row in self.offline_run.validation["boundary"]}
        self.assertEqual(rows[200]["status"], "ok")
        self.assertFalse(rows[200]["over_target"])
        self.assertEqual(rows[201]["status"], "ok")
        self.assertTrue(rows[201]["over_target"])
        self.assertEqual(rows[240]["status"], "ok")
        self.assertTrue(rows[240]["over_target"])
        self.assertEqual(rows[241]["status"], "invalid")
        self.assertEqual(rows[241]["error_code"], "CONTRACT_REASON_TOO_LONG")
        self.assertTrue(rows[241]["over_hard_max"])
        self.assertEqual(rows[241]["observed_length"], 241)
        self.assertTrue(rows[241]["raw_preserved"])

    def test_fail_closed_scenarios(self):
        rows = {row["scenario"]: row for row in self.offline_run.validation["fail_closed"]}
        for name in ("transport_error", "timeout", "malformed_json", "schema_invalid"):
            self.assertTrue(rows[name]["scores_is_none"], name)
        self.assertFalse(rows["integrity_violation"]["scores_is_none"])
        self.assertFalse(rows["integrity_violation"]["integrity_ok"])
        self.assertEqual(rows["finish_length"]["finish_reason"], "length")
        self.assertEqual(rows["finish_content_filter"]["finish_reason"], "content_filter")

    def test_confirmed_budget_refuses_to_run(self):
        with self.assertRaises(OfflineBlocked) as caught:
            run_offline_validation(confirmed_budget())
        self.assertIn("LIVE_BUDGET_IS_CONFIRMED", caught.exception.reasons)

    def test_no_socket_is_opened(self):
        with mock.patch.object(socket, "socket", side_effect=AssertionError("network")), mock.patch.object(
            socket, "create_connection", side_effect=AssertionError("network")
        ):
            run = run_offline_validation(load_budget(PACKAGE_ROOT / "data/budget.json"))
        self.assertTrue(run.validation["checks_ok"])

    def test_writer_creates_report_and_receipts(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            paths = write_offline_validation(Path(temp_dir), self.offline_run)
            self.assertTrue(paths["validation_json"].exists())
            self.assertTrue(paths["receipts"].exists())
            validation = json.loads(paths["validation_json"].read_text(encoding="utf-8"))
            self.assertTrue(validation["checks_ok"])
            receipts = [
                json.loads(line)
                for line in paths["receipts"].read_text(encoding="utf-8").splitlines()
            ]
            self.assertEqual(len(receipts), 107)
            self.assertTrue(any(row["finish_reason"] == "length" for row in receipts))
            max_reason = max(
                (
                    row["reason_audit"]["max_length"]
                    for row in receipts
                    if row.get("reason_audit")
                ),
                default=0,
            )
            self.assertEqual(max_reason, 241)

    def test_cli_offline_check_writes_files(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            buffer = io.StringIO()
            with redirect_stdout(buffer):
                code = cli.main(["offline-check", "--out", temp_dir])
            self.assertEqual(code, 0)
            payload = json.loads(buffer.getvalue())
            self.assertTrue(payload["ok"])
            self.assertFalse(payload["live_evidence"])
            for name in ("validation.json", "validation.md", "holdout.json", "receipts.jsonl", "manifest.json"):
                self.assertTrue((Path(temp_dir) / name).exists(), name)


if __name__ == "__main__":
    unittest.main()
