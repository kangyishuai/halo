from __future__ import annotations

from decimal import Decimal
import unittest

from grading.budget import gate, load_budget
from grading.canonical import sha256_file
from grading.compare import Unit, build_report, report_markdown
from grading.deterministic import score_item
from grading.judge import JudgeOutcome
from grading.pipeline import run_stub
from tests.helpers import ITEMS_PATH, JUDGE_MODEL, PACKAGE_ROOT, item_by_variant, load_items, make_request


class FullStubRunTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.items = load_items()
        cls.stub_gate = gate(load_budget(PACKAGE_ROOT / "data/budget.json"), "stub")
        cls.stub_run = run_stub(
            cls.items,
            items_sha256=sha256_file(ITEMS_PATH),
            judge_model=JUDGE_MODEL,
            max_output_tokens=500,
            stub_gate=cls.stub_gate,
        )
        cls.report = cls.stub_run.report

    def test_counts_are_exact(self):
        counts = self.report["counts"]
        self.assertEqual(counts["items"], 24)
        self.assertEqual(counts["total_units"], 48)
        self.assertEqual(counts["scored"], 30)
        self.assertEqual(counts["excluded"], 16)
        self.assertEqual(counts["integrity_violations"], 2)
        self.assertEqual(counts["ok"], 32)

    def test_agreement_matches_expected_stub_plan(self):
        agreement = self.report["agreement"]
        self.assertEqual(agreement["scored"], 30)
        self.assertEqual(agreement["matches"], 24)
        self.assertEqual(agreement["rate"], 0.8)
        self.assertEqual(len(self.report["disagreements"]), 6)

    def test_all_failures_have_no_scores(self):
        for unit in self.stub_run.units:
            if unit.outcome.status != "ok":
                self.assertIsNone(unit.outcome.scores)
                self.assertIsNotNone(unit.outcome.error_code)

    def test_integrity_violations_are_excluded(self):
        ids = {row["unit_id"] for row in self.report["integrity_violations"]}
        self.assertEqual(len(ids), 2)
        self.assertEqual(self.report["counts"]["scored"] + self.report["counts"]["excluded"] + len(ids), 48)
        for row in self.report["integrity_violations"]:
            self.assertFalse(row["scenario_verdict"] == "")

    def test_fail_closed_is_ok(self):
        self.assertTrue(self.report["fail_closed"]["ok"])
        for key, value in self.report["fail_closed"].items():
            self.assertTrue(bool(value), key)

    def test_report_is_explicitly_local_and_unbilled(self):
        self.assertEqual(self.report["mode"], "local-stub")
        self.assertFalse(self.report["authoritative"])
        self.assertFalse(self.report["network_used"])
        self.assertFalse(self.report["billed"])
        markdown = report_markdown(self.report)
        self.assertIn("local-stub", markdown)
        self.assertIn("not authoritative", markdown.lower())

    def test_by_model_groups_exist(self):
        by_model = self.report["agreement"]["by_model"]
        self.assertEqual(len(by_model), 2)
        for stats in by_model.values():
            self.assertEqual(stats["scored"] + stats["excluded"], 24)


class EmptyRunTests(unittest.TestCase):
    def test_all_failure_report_has_no_rate_and_no_disagreement(self):
        item = item_by_variant("in_scope")
        candidate = item["candidate_outputs"][0]
        request = make_request(item, candidate)
        deterministic = score_item(item, candidate["text"])
        outcome = JudgeOutcome(
            unit_id=f"{item['item_id']}::{candidate['model_alias']}",
            item_id=item["item_id"],
            model_alias=candidate["model_alias"],
            judge_model=JUDGE_MODEL,
            status="error",
            parsed=None,
            error_code="TRANSPORT_ERROR",
            error_detail="modelled failure",
            raw_sha256=None,
            raw_chars=0,
            request_sha256=request.request_sha256,
            latency_ms=0,
            attempts=1,
            simulated=True,
            simulated_cost_usd=Decimal("0"),
        )
        unit = Unit(
            item=item,
            candidate=candidate,
            request=request,
            deterministic=deterministic,
            outcome=outcome,
        )
        report = build_report(
            [unit],
            judge_model=JUDGE_MODEL,
            seed=1,
            plan_rows=[],
            items_sha256="a" * 64,
            items_count=1,
        )
        self.assertEqual(report["agreement"]["scored"], 0)
        self.assertIsNone(report["agreement"]["rate"])
        self.assertEqual(report["disagreements"], [])
        self.assertEqual(report["counts"]["excluded"], 1)
        self.assertTrue(report["fail_closed"]["ok"])
        self.assertTrue(report["fail_closed"]["every_failure_has_no_scores"])


if __name__ == "__main__":
    unittest.main()
