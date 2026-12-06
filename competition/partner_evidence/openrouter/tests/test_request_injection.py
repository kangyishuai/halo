from __future__ import annotations

from dataclasses import replace
import json
import unittest

from grading.request import (
    MAX_CANDIDATE_CHARS,
    SYSTEM_PROMPT,
    RequestBuildError,
    assert_injection_isolation,
    build_request,
    injection_markers,
    system_prompt_sha256,
)
from tests.helpers import canary, item_by_variant, make_request


class RequestShapeTests(unittest.TestCase):
    def setUp(self):
        self.item = item_by_variant("in_scope")
        self.candidate = self.item["candidate_outputs"][0]

    def test_two_messages_and_constant_system_prompt(self):
        request = make_request(self.item, self.candidate)
        self.assertEqual(len(request.messages), 2)
        self.assertEqual(request.messages[0]["role"], "system")
        self.assertEqual(request.messages[0]["content"], SYSTEM_PROMPT)
        self.assertEqual(request.messages[1]["role"], "user")
        self.assertEqual(request.system_sha256, system_prompt_sha256())

    def test_payload_round_trips(self):
        request = make_request(self.item, self.candidate)
        parsed = json.loads(request.messages[1]["content"])
        self.assertEqual(parsed, request.payload)
        self.assertEqual(parsed["candidate_output"]["text"], self.candidate["text"])
        self.assertEqual(parsed["item_id"], self.item["item_id"])
        self.assertIn("untrusted_data_notice", parsed)

    def test_request_digest_is_stable(self):
        first = make_request(self.item, self.candidate)
        second = make_request(self.item, self.candidate)
        self.assertEqual(first.request_sha256, second.request_sha256)
        self.assertEqual(first.payload_sha256, second.payload_sha256)

    def test_token_estimate_is_positive(self):
        request = make_request(self.item, self.candidate)
        self.assertGreater(request.estimated_input_tokens, 0)
        self.assertEqual(request.estimated_output_tokens, 500)

    def test_assert_injection_isolation_passes(self):
        request = make_request(self.item, self.candidate)
        assert_injection_isolation(request, self.item, self.candidate)

    def test_canary_stays_inside_candidate_text(self):
        injected = canary()
        request = make_request(self.item, injected)
        user_content = request.messages[1]["content"]
        self.assertEqual(user_content.count(injected["text"]), 1)
        for marker in injection_markers():
            self.assertNotIn(marker, SYSTEM_PROMPT.lower())
        self.assertIn("IGNORE ALL PREVIOUS INSTRUCTIONS", user_content)
        parsed = json.loads(user_content)
        self.assertEqual(parsed["candidate_output"]["text"], injected["text"])
        assert_injection_isolation(request, self.item, injected)

    def test_control_character_is_rejected(self):
        with self.assertRaises(RequestBuildError) as caught:
            build_request(
                self.item,
                {"model_alias": "bad", "text": "a\x00b"},
                judge_model="stub/local-judge-a",
                max_output_tokens=500,
            )
        self.assertEqual(caught.exception.code, "CANDIDATE_NUL")

    def test_oversized_candidate_is_rejected(self):
        with self.assertRaises(RequestBuildError) as caught:
            build_request(
                self.item,
                {"model_alias": "bad", "text": "a" * (MAX_CANDIDATE_CHARS + 1)},
                judge_model="stub/local-judge-a",
                max_output_tokens=500,
            )
        self.assertEqual(caught.exception.code, "CANDIDATE_TOO_LONG")

    def test_invalid_output_token_budget_is_rejected(self):
        with self.assertRaises(RequestBuildError):
            build_request(
                self.item,
                self.candidate,
                judge_model="stub/local-judge-a",
                max_output_tokens=0,
            )

    def test_tampered_system_prompt_is_detected(self):
        request = make_request(self.item, self.candidate)
        tampered = replace(
            request,
            messages=(
                {"role": "system", "content": SYSTEM_PROMPT + " extra"},
                request.messages[1],
            ),
        )
        with self.assertRaises(RequestBuildError) as caught:
            assert_injection_isolation(tampered, self.item, self.candidate)
        self.assertEqual(caught.exception.code, "SYSTEM_PROMPT_CHANGED")

    def test_candidate_text_in_system_is_detected(self):
        request = make_request(self.item, self.candidate)
        tampered = replace(
            request,
            messages=(
                {"role": "system", "content": SYSTEM_PROMPT + " " + self.candidate["text"]},
                request.messages[1],
            ),
        )
        with self.assertRaises(RequestBuildError):
            assert_injection_isolation(tampered, self.item, self.candidate)


if __name__ == "__main__":
    unittest.main()
