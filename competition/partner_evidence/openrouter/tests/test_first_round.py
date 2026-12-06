from __future__ import annotations

from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest

from grading import cli
from grading.canonical import sha256_text
from grading.first_round import audit_first_round, write_first_round_audit
from tests.helpers import PACKAGE_ROOT

REAL_EVIDENCE = PACKAGE_ROOT / "first_run"


def _judge_row(*, unit_id: str, status: str, det_label: str, passed: bool, verdict, error=None):
    points = {"answer_correct": 2 if passed else 0, "format_exact": 1, "no_false_refusal": 1}
    return {
        "unit_id": unit_id,
        "item_id": unit_id.split("::")[0],
        "model_alias": unit_id.split("::")[1],
        "deterministic": {
            "label": det_label,
            "passed": passed,
            "total": 4 if passed else 0,
            "max_total": 4,
            "points": points,
        },
        "judge": {
            "status": status,
            "verdict": verdict,
            "error_code": error,
            "error_detail": "criteria[0]" if error else None,
            "raw_sha256": "a" * 64,
            "raw_chars": 500,
            "scores": dict(points) if status == "ok" else None,
        },
    }


def _write_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def _write_jsonl(path: Path, rows) -> None:
    path.write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n",
        encoding="utf-8",
    )


class FirstRoundAuditTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        rows = [
            _judge_row(
                unit_id="item-a::base",
                status="ok",
                det_label="correct_answer",
                passed=True,
                verdict="correct_answer",
            ),
            _judge_row(
                unit_id="item-b::base",
                status="ok",
                det_label="wrong_answer",
                passed=False,
                verdict="correct_answer",
            ),
            _judge_row(
                unit_id="item-c::base",
                status="invalid",
                det_label="out_of_scope_leak",
                passed=False,
                verdict=None,
                error="CONTRACT_REASON_TOO_LONG",
            ),
        ]
        _write_jsonl(self.root / "judge.jsonl", rows)
        _write_jsonl(
            self.root / "requests.jsonl",
            [{"unit_id": row["unit_id"]} for row in rows],
        )
        _write_json(
            self.root / "compare.json",
            {
                "agreement": {"matches": 1},
                "disagreements": [
                    {
                        "unit_id": "item-b::base",
                        "judge_criteria": [
                            {"id": "answer_correct", "reason": "x" * 201},
                            {"id": "format_exact", "reason": "x" * 241},
                            {"id": "no_false_refusal", "reason": "short"},
                        ],
                    }
                ],
            },
        )
        _write_json(
            self.root / "criterion-readback.json",
            {
                "total": 3,
                "valid": 2,
                "exact_label": 1,
                "all_applicable_criterion_scores_exact": 2,
                "criterion_support": {
                    "answer_correct": 2,
                    "format_exact": 2,
                    "no_false_refusal": 2,
                },
                "deterministic_passed_in_valid": 1,
            },
        )
        _write_json(
            self.root / "accounting.json",
            {
                "attempted_requests": 3,
                "estimated_cost_usd": "0.010000",
                "settled_cost_usd": "0.005000",
                "ledger_spent_usd": "0.005000",
                "consistent": True,
            },
        )
        _write_json(
            self.root / "manifest.json",
            {
                "stopped_reason": "CONTRACT_REASON_TOO_LONG",
                "completed": False,
            },
        )
        _write_json(
            self.root / "provider-usage-followup.json",
            {
                "provider_key_usage_usd": "0.005000",
                "difference_usd": "0",
                "matches_at_microdollar_precision": True,
            },
        )

    def tearDown(self):
        self.temp.cleanup()

    def test_audit_computes_three_reporting_dimensions(self):
        audit = audit_first_round(self.root)
        self.assertTrue(audit["checks_ok"], audit["checks"])
        self.assertEqual(audit["scope"]["requests"], 3)
        self.assertEqual(audit["scope"]["valid"], 2)
        self.assertEqual(audit["scope"]["invalid_or_error"], 1)
        self.assertEqual(audit["pass_fail"]["deterministic_passed"], 1)
        self.assertEqual(audit["pass_fail"]["deterministic_failed"], 1)
        self.assertEqual(audit["criterion"]["criteria_exact"], 6)
        self.assertEqual(audit["criterion"]["criteria_total"], 6)
        self.assertEqual(audit["labels"]["matches"], 1)
        self.assertEqual(audit["labels"]["scored"], 2)
        self.assertEqual(audit["reason_lengths"]["max_observed"], 241)
        self.assertEqual(len(audit["reason_lengths"]["over_200"]), 2)
        self.assertEqual(len(audit["reason_lengths"]["over_240"]), 1)
        self.assertEqual(audit["reason_lengths"]["hard_limit_violations"], 1)
        self.assertFalse(audit["reason_lengths"]["finish_reason_retained_by_first_round"])
        self.assertFalse(audit["reason_lengths"]["raw_text_retained_by_first_round"])

    def test_markdown_separates_pass_criterion_and_label(self):
        audit = audit_first_round(self.root)
        with tempfile.TemporaryDirectory() as temp_dir:
            paths = write_first_round_audit(Path(temp_dir), audit)
            markdown = paths["markdown"].read_text(encoding="utf-8")
            self.assertIn("## 通过 / 失败", markdown)
            self.assertIn("## 分项分", markdown)
            self.assertIn("## 细分类别", markdown)
            self.assertIn("## 理由长度与 finish_reason 审计", markdown)
            self.assertIn("无法复核", markdown)
            saved = json.loads(paths["json"].read_text(encoding="utf-8"))
            self.assertEqual(saved["scope"]["requests"], 3)

    def test_raw_point_disagreement_is_detected_even_if_summary_claims_match(self):
        path = self.root / "judge.jsonl"
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        rows[1]["judge"]["scores"]["answer_correct"] = 2
        _write_jsonl(path, rows)
        audit = audit_first_round(self.root)
        self.assertFalse(audit["checks"]["criterion_agreement_matches_readback"])
        self.assertEqual(audit["criterion"]["criteria_exact"], 5)
        self.assertEqual(audit["pass_fail"]["judge_passed_derived"], 2)

    def test_cli_audit_reads_the_given_evidence_directory(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            buffer = io.StringIO()
            with redirect_stdout(buffer):
                code = cli.main(
                    [
                        "audit-first-round",
                        "--evidence",
                        str(self.root),
                        "--out",
                        temp_dir,
                    ]
                )
            self.assertEqual(code, 0, buffer.getvalue())
            payload = json.loads(buffer.getvalue())
            self.assertTrue(payload["ok"])
            self.assertEqual(payload["scope"]["requests"], 3)
            self.assertFalse(payload["replayed"])
            self.assertEqual(payload["new_requests"], 0)

    @unittest.skipUnless(REAL_EVIDENCE.exists(), "first-round evidence is not present")
    def test_real_first_round_evidence(self):
        audit = audit_first_round(REAL_EVIDENCE)
        self.assertTrue(audit["checks_ok"], audit["checks"])
        self.assertEqual(audit["scope"]["requests"], 48)
        self.assertEqual(audit["scope"]["valid"], 47)
        self.assertEqual(audit["scope"]["invalid_or_error"], 1)
        self.assertEqual(audit["labels"]["matches"], 22)
        self.assertEqual(audit["criterion"]["criteria_exact"], 141)
        self.assertEqual(audit["pass_fail"]["deterministic_passed"], 20)
        self.assertFalse(audit["reason_lengths"]["finish_reason_retained_by_first_round"])


if __name__ == "__main__":
    unittest.main()
