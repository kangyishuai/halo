from __future__ import annotations

from decimal import Decimal
import json
from pathlib import Path
import tempfile
import unittest

from grading.budget import gate, load_budget
from grading.canonical import read_jsonl, sha256_file, sha256_text
from grading.deterministic import score_item
from grading.errors import TransportError
from grading.judge import JudgeRunner
from grading.pipeline import run_stub
from grading.receipt import Completion
from tests.helpers import ITEMS_PATH, JUDGE_MODEL, PACKAGE_ROOT, item_by_variant, make_request, load_items


class _FakeTransport:
    def __init__(self, reply):
        self.reply = reply
        self.calls = []

    def completion(self, request):
        self.calls.append(request.request_sha256)
        if isinstance(self.reply, BaseException):
            raise self.reply
        return self.reply


def _valid_body(*, length: int = 180, finish_reason: str = "stop"):
    item = item_by_variant("in_scope")
    candidate = item["candidate_outputs"][0]
    request = make_request(item, candidate)
    deterministic = score_item(item, candidate["text"])
    body = {
        "item_id": item["item_id"],
        "judge_model": JUDGE_MODEL,
        "verdict": deterministic.label,
        "criteria": [
            {
                "id": criterion["id"],
                "points": deterministic.points[criterion["id"]],
                "max": criterion["max"],
                "reason": "x" * length,
            }
            for criterion in item["rubric"]["criteria"]
        ],
        "rationale": "receipt test",
        "confidence": 0.9,
        "untrusted_text_ignored": True,
    }
    text = json.dumps(body)
    return item, candidate, request, deterministic, text, finish_reason


class ReceiptTests(unittest.TestCase):
    def _grade(self, reply):
        item = item_by_variant("in_scope")
        candidate = item["candidate_outputs"][0]
        request = make_request(item, candidate)
        outcome = JudgeRunner(_FakeTransport(reply), judge_model=JUDGE_MODEL).grade(
            item=item,
            candidate=candidate,
            request=request,
            simulated=False,
            simulated_cost_usd=Decimal("0"),
        )
        return outcome

    def test_successful_outcome_keeps_finish_reason_and_reason_lengths(self):
        item, candidate, request, deterministic, text, finish = _valid_body()
        completion = Completion(
            text=text,
            finish_reason=finish,
            response_sha256=sha256_text(text),
        )
        outcome = self._grade(completion)
        self.assertEqual(outcome.status, "ok")
        self.assertEqual(outcome.finish_reason, "stop")
        self.assertEqual(outcome.reason_lengths, {
            criterion["id"]: 180 for criterion in item["rubric"]["criteria"]
        })
        receipt = outcome.receipt()
        self.assertEqual(receipt["raw_text"], text)
        self.assertEqual(receipt["finish_reason"], "stop")
        self.assertEqual(receipt["reason_audit"]["max_length"], 180)

    def test_invalid_reason_receipt_keeps_the_241_byte_reason(self):
        item, candidate, request, deterministic, text, finish = _valid_body(length=241)
        completion = Completion(
            text=text,
            finish_reason=finish,
            response_sha256=sha256_text(text),
        )
        outcome = self._grade(completion)
        self.assertEqual(outcome.status, "invalid")
        self.assertEqual(outcome.error_code, "CONTRACT_REASON_TOO_LONG")
        self.assertIsNone(outcome.scores)
        receipt = outcome.receipt()
        self.assertEqual(receipt["raw_text"], text)
        self.assertEqual(receipt["reason_audit"]["max_length"], 241)
        self.assertEqual(len(receipt["reason_audit"]["over_hard_max"]), 3)

    def test_truncated_finish_reason_is_recorded_and_unscored(self):
        outcome = self._grade(
            TransportError(
                "RESPONSE_TRUNCATED",
                "provider stopped at max_tokens",
                finish_reason="length",
            )
        )
        self.assertEqual(outcome.status, "error")
        self.assertIsNone(outcome.scores)
        self.assertEqual(outcome.finish_reason, "length")
        self.assertEqual(outcome.receipt()["finish_reason"], "length")

    def test_stub_run_writes_receipts_jsonl(self):
        items = load_items()
        stub_gate = gate(load_budget(PACKAGE_ROOT / "data/budget.json"), "stub")
        run = run_stub(
            items,
            items_sha256=sha256_file(ITEMS_PATH),
            judge_model=JUDGE_MODEL,
            max_output_tokens=500,
            stub_gate=stub_gate,
        )
        from grading.pipeline import write_run

        with tempfile.TemporaryDirectory() as temp_dir:
            paths = write_run(Path(temp_dir), run)
            self.assertIn("receipts.jsonl", {path.name for path in paths.values()})
            rows = read_jsonl(Path(temp_dir) / "receipts.jsonl")
            self.assertEqual(len(rows), 48)
            self.assertTrue(any(row["finish_reason"] == "stop" for row in rows))
            self.assertTrue(any(row["reason_audit"] for row in rows))


if __name__ == "__main__":
    unittest.main()
