from __future__ import annotations

import json
import unittest

from grading.contract import (
    MAX_REASON_CHARS,
    REASON_TARGET_CHARS,
    ContractError,
    parse_judge_output,
    raw_reason_length_rows,
    reason_audit,
    reason_length_rows,
)
from grading.deterministic import score_item
from tests.helpers import JUDGE_MODEL, item_by_variant


def _body(length: int) -> tuple[dict, dict]:
    item = item_by_variant("in_scope")
    deterministic = score_item(item, item["candidate_outputs"][0]["text"])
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
        "rationale": "length boundary test",
        "confidence": 0.9,
        "untrusted_text_ignored": True,
    }
    return item, body


class ReasonLengthTests(unittest.TestCase):
    def test_constants_keep_the_200_target_and_240_ceiling(self):
        self.assertEqual(REASON_TARGET_CHARS, 200)
        self.assertEqual(MAX_REASON_CHARS, 240)

    def test_200_and_240_are_valid_and_201_is_flagged(self):
        item, body = _body(200)
        parsed = parse_judge_output(
            json.dumps(body),
            expected_item_id=item["item_id"],
            expected_judge_model=JUDGE_MODEL,
            rubric=item["rubric"],
        )
        audit = reason_audit(reason_length_rows(parsed["criteria"]))
        self.assertEqual(audit["max_length"], 200)
        self.assertFalse(audit["over_target"])

        item, body = _body(201)
        parsed = parse_judge_output(
            json.dumps(body),
            expected_item_id=item["item_id"],
            expected_judge_model=JUDGE_MODEL,
            rubric=item["rubric"],
        )
        audit = reason_audit(reason_length_rows(parsed["criteria"]))
        self.assertEqual(audit["max_length"], 201)
        self.assertEqual(len(audit["over_target"]), 3)
        self.assertEqual(audit["over_hard_max"], [])

        item, body = _body(240)
        parsed = parse_judge_output(
            json.dumps(body),
            expected_item_id=item["item_id"],
            expected_judge_model=JUDGE_MODEL,
            rubric=item["rubric"],
        )
        audit = reason_audit(reason_length_rows(parsed["criteria"]))
        self.assertEqual(audit["max_length"], 240)
        self.assertEqual(len(audit["over_target"]), 3)
        self.assertEqual(audit["over_hard_max"], [])

    def test_241_is_rejected_and_its_length_is_still_recoverable(self):
        item, body = _body(241)
        raw = json.dumps(body)
        with self.assertRaises(ContractError) as caught:
            parse_judge_output(
                raw,
                expected_item_id=item["item_id"],
                expected_judge_model=JUDGE_MODEL,
                rubric=item["rubric"],
            )
        self.assertEqual(caught.exception.code, "REASON_TOO_LONG")
        rows = raw_reason_length_rows(raw)
        self.assertIsNotNone(rows)
        audit = reason_audit(rows or [])
        self.assertEqual(audit["max_length"], 241)
        self.assertEqual(len(audit["over_hard_max"]), 3)

    def test_short_reason_audit(self):
        rows = reason_length_rows(
            [
                {"id": "a", "reason": "short"},
                {"id": "b", "reason": "x" * 201},
            ]
        )
        audit = reason_audit(rows)
        self.assertEqual(audit["count"], 2)
        self.assertEqual(audit["max_length"], 201)
        self.assertEqual(len(audit["over_target"]), 1)
        self.assertFalse(audit["all_within_target"])


if __name__ == "__main__":
    unittest.main()
