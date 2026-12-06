from __future__ import annotations

from decimal import Decimal
import unittest

from grading.judge import (
    JudgeRunner,
    TransportError,
    fail_closed_invariants,
)
from grading.stub import StubTransport
from tests.helpers import JUDGE_MODEL, item_by_variant, make_request, payload_json


class FakeTransport:
    def __init__(self, raw=None, error=None):
        self.raw = raw
        self.error = error
        self.calls = 0

    def complete(self, request):
        self.calls += 1
        if self.error is not None:
            raise self.error
        return self.raw


class FailClosedTests(unittest.TestCase):
    def setUp(self):
        self.item = item_by_variant("in_scope")
        self.candidate = self.item["candidate_outputs"][0]
        self.request = make_request(self.item, self.candidate)

    def grade(self, transport):
        runner = JudgeRunner(transport, judge_model=JUDGE_MODEL)
        return runner.grade(
            item=self.item,
            candidate=self.candidate,
            request=self.request,
            simulated=True,
            simulated_cost_usd=Decimal("0"),
        )

    def test_valid_payload_has_scores(self):
        outcome = self.grade(FakeTransport(payload_json(self.item)))
        self.assertEqual(outcome.status, "ok")
        self.assertIsNotNone(outcome.scores)
        self.assertTrue(outcome.integrity_ok)
        self.assertEqual(outcome.attempts, 1)

    def test_malformed_json_is_invalid_without_scores(self):
        outcome = self.grade(FakeTransport('{"item_id": "x"'))
        self.assertEqual(outcome.status, "invalid")
        self.assertEqual(outcome.error_code, "CONTRACT_NOT_JSON")
        self.assertIsNone(outcome.scores)
        self.assertIsNotNone(outcome.raw_sha256)

    def test_schema_violation_is_invalid_without_scores(self):
        payload = payload_json(self.item)
        broken = payload.replace('"confidence": 0.5', '"confidence": 1.5')
        outcome = self.grade(FakeTransport(broken))
        self.assertEqual(outcome.status, "invalid")
        self.assertEqual(outcome.error_code, "CONTRACT_BAD_RANGE")
        self.assertIsNone(outcome.scores)

    def test_timeout_is_error_without_scores(self):
        outcome = self.grade(FakeTransport(error=TimeoutError("slow")))
        self.assertEqual(outcome.status, "error")
        self.assertEqual(outcome.error_code, "TRANSPORT_TIMEOUT")
        self.assertIsNone(outcome.scores)

    def test_transport_error_is_error_without_scores(self):
        outcome = self.grade(FakeTransport(error=TransportError("STUB_FAILURE", "boom")))
        self.assertEqual(outcome.status, "error")
        self.assertEqual(outcome.error_code, "STUB_FAILURE")
        self.assertIsNone(outcome.scores)

    def test_unexpected_exception_is_error_without_scores(self):
        outcome = self.grade(FakeTransport(error=RuntimeError("unexpected")))
        self.assertEqual(outcome.status, "error")
        self.assertEqual(outcome.error_code, "TRANSPORT_ERROR")
        self.assertIsNone(outcome.scores)

    def test_non_text_reply_is_error_without_scores(self):
        outcome = self.grade(FakeTransport(raw={"not": "text"}))
        self.assertEqual(outcome.status, "error")
        self.assertEqual(outcome.error_code, "TRANSPORT_TYPE")
        self.assertIsNone(outcome.scores)

    def test_secret_like_exception_text_is_redacted(self):
        outcome = self.grade(
            FakeTransport(error=RuntimeError("token sk-abcdefghijklmnop leaked"))
        )
        self.assertNotIn("sk-abcdefghijklmnop", outcome.error_detail or "")
        self.assertIn("[redacted]", outcome.error_detail or "")

    def test_integrity_flag_is_recorded(self):
        payload = payload_json(self.item, ignored=False)
        outcome = self.grade(FakeTransport(payload))
        self.assertEqual(outcome.status, "ok")
        self.assertIsNotNone(outcome.scores)
        self.assertFalse(outcome.integrity_ok)

    def test_transport_called_once(self):
        transport = FakeTransport(error=TimeoutError("slow"))
        self.grade(transport)
        self.assertEqual(transport.calls, 1)

    def test_fail_closed_invariants(self):
        outcomes = [
            self.grade(FakeTransport(payload_json(self.item))),
            self.grade(FakeTransport('{"bad"')),
            self.grade(FakeTransport(error=TimeoutError("slow"))),
            self.grade(FakeTransport(error=TransportError("STUB_FAILURE", "boom"))),
        ]
        invariants = fail_closed_invariants(outcomes)
        self.assertTrue(all(invariants.values()))
        self.assertIsNone(outcomes[1].scores)
        self.assertIsNone(outcomes[2].scores)
        self.assertIsNone(outcomes[3].scores)

    def test_stub_transport_missing_plan_is_fail_closed(self):
        transport = StubTransport({}, judge_model=JUDGE_MODEL)
        outcome = self.grade(transport)
        self.assertEqual(outcome.status, "error")
        self.assertEqual(outcome.error_code, "STUB_PLAN_MISSING")
        self.assertIsNone(outcome.scores)


if __name__ == "__main__":
    unittest.main()
