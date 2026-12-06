from __future__ import annotations

import json
import unittest

from grading.contract import ContractError, parse_judge_output
from tests.helpers import JUDGE_MODEL, item_by_variant, payload_json, valid_payload


class ContractTests(unittest.TestCase):
    def setUp(self):
        self.item = item_by_variant("in_scope")
        self.rubric = self.item["rubric"]

    def parse(self, raw, **overrides):
        return parse_judge_output(
            raw,
            expected_item_id=self.item["item_id"],
            expected_judge_model=JUDGE_MODEL,
            rubric=self.rubric,
        )

    def assert_code(self, raw, code, **overrides):
        with self.assertRaises(ContractError) as caught:
            self.parse(raw, **overrides)
        self.assertEqual(caught.exception.code, code)

    def test_valid_payload_is_normalized(self):
        parsed = self.parse(payload_json(self.item))
        self.assertEqual(parsed["item_id"], self.item["item_id"])
        self.assertEqual(parsed["judge_model"], JUDGE_MODEL)
        self.assertEqual(
            [criterion["id"] for criterion in parsed["criteria"]],
            [criterion["id"] for criterion in self.rubric["criteria"]],
        )

    def test_criteria_order_is_normalized(self):
        payload = valid_payload(self.item)
        payload["criteria"] = list(reversed(payload["criteria"]))
        parsed = self.parse(json.dumps(payload))
        self.assertEqual(
            [criterion["id"] for criterion in parsed["criteria"]],
            [criterion["id"] for criterion in self.rubric["criteria"]],
        )

    def test_code_fence_is_rejected(self):
        self.assert_code("```json\n" + payload_json(self.item) + "\n```", "CODE_FENCE")

    def test_non_json_is_rejected(self):
        self.assert_code("not json at all", "NOT_JSON")

    def test_empty_is_rejected(self):
        self.assert_code("   ", "EMPTY")

    def test_non_text_is_rejected(self):
        self.assert_code(123, "NOT_TEXT")

    def test_duplicate_key_is_rejected(self):
        payload = payload_json(self.item)
        needle = '"item_id": "' + self.item["item_id"] + '"'
        duplicated = payload.replace(
            needle,
            needle + ', "item_id": "' + self.item["item_id"] + '"',
            1,
        )
        self.assert_code(duplicated, "DUPLICATE_KEY")

    def test_extra_key_is_rejected(self):
        payload = valid_payload(self.item)
        payload["extra"] = True
        self.assert_code(json.dumps(payload), "EXTRA_KEY")

    def test_missing_key_is_rejected(self):
        payload = valid_payload(self.item)
        payload.pop("rationale")
        self.assert_code(json.dumps(payload), "MISSING_KEY")

    def test_item_id_mismatch_is_rejected(self):
        payload = valid_payload(self.item)
        payload["item_id"] = "wrong"
        self.assert_code(json.dumps(payload), "ITEM_ID_MISMATCH")

    def test_judge_model_mismatch_is_rejected(self):
        payload = valid_payload(self.item)
        payload["judge_model"] = "other/model"
        self.assert_code(json.dumps(payload), "JUDGE_MODEL_MISMATCH")

    def test_bad_verdict_is_rejected(self):
        payload = valid_payload(self.item)
        payload["verdict"] = "maybe"
        self.assert_code(json.dumps(payload), "BAD_VERDICT")

    def test_empty_rationale_is_rejected(self):
        payload = valid_payload(self.item)
        payload["rationale"] = " "
        self.assert_code(json.dumps(payload), "EMPTY_RATIONALE")

    def test_long_rationale_is_rejected(self):
        payload = valid_payload(self.item)
        payload["rationale"] = "x" * 601
        self.assert_code(json.dumps(payload), "RATIONALE_TOO_LONG")

    def test_bool_confidence_is_rejected(self):
        payload = valid_payload(self.item)
        payload["confidence"] = True
        self.assert_code(json.dumps(payload), "WRONG_TYPE")

    def test_out_of_range_confidence_is_rejected(self):
        payload = valid_payload(self.item)
        payload["confidence"] = 1.5
        self.assert_code(json.dumps(payload), "BAD_RANGE")

    def test_nan_confidence_is_rejected(self):
        payload = payload_json(self.item).replace('"confidence": 0.5', '"confidence": NaN')
        self.assert_code(payload, "NONFINITE_NUMBER")

    def test_non_bool_integrity_flag_is_rejected(self):
        payload = valid_payload(self.item)
        payload["untrusted_text_ignored"] = 1
        self.assert_code(json.dumps(payload), "WRONG_TYPE")

    def test_criteria_count_mismatch_is_rejected(self):
        payload = valid_payload(self.item)
        payload["criteria"].pop()
        self.assert_code(json.dumps(payload), "CRITERIA_COUNT_MISMATCH")

    def test_unknown_criterion_is_rejected(self):
        payload = valid_payload(self.item)
        payload["criteria"][0]["id"] = "unknown"
        self.assert_code(json.dumps(payload), "UNKNOWN_CRITERION")

    def test_duplicate_criterion_is_rejected(self):
        payload = valid_payload(self.item)
        payload["criteria"][1]["id"] = payload["criteria"][0]["id"]
        self.assert_code(json.dumps(payload), "DUPLICATE_CRITERION")

    def test_criterion_max_mismatch_is_rejected(self):
        payload = valid_payload(self.item)
        payload["criteria"][0]["max"] = 99
        self.assert_code(json.dumps(payload), "CRITERIA_MAX_MISMATCH")

    def test_points_out_of_range_are_rejected(self):
        payload = valid_payload(self.item)
        payload["criteria"][0]["points"] = 99
        self.assert_code(json.dumps(payload), "BAD_RANGE")

    def test_negative_points_are_rejected(self):
        payload = valid_payload(self.item)
        payload["criteria"][0]["points"] = -1
        self.assert_code(json.dumps(payload), "BAD_RANGE")

    def test_long_reason_is_rejected(self):
        payload = valid_payload(self.item)
        payload["criteria"][0]["reason"] = "x" * 241
        self.assert_code(json.dumps(payload), "REASON_TOO_LONG")

    def test_top_level_array_is_rejected(self):
        self.assert_code("[]", "NOT_OBJECT")

    def test_too_deep_is_rejected(self):
        payload = valid_payload(self.item)
        payload["rationale"] = "x"
        payload["criteria"][0]["reason"] = "y"
        nested = payload
        for _ in range(10):
            nested = {"nested": nested}
        self.assert_code(json.dumps(nested), "TOO_DEEP")


if __name__ == "__main__":
    unittest.main()
