from __future__ import annotations

import json
import unittest

from grading.deterministic import score_item, score_text
from grading.holdout import build_holdout
from grading.request import SYSTEM_PROMPT, build_request
from grading.semantics import (
    INTEGER_EXPECTED_PRECEDENCE,
    LABELS,
    REFUSAL_EXPECTED_PRECEDENCE,
    label_spec,
    taxonomy,
)
from tests.helpers import item_by_variant


class SemanticsTests(unittest.TestCase):
    def test_exactly_eight_labels(self):
        self.assertEqual(len(LABELS), 8)
        self.assertEqual(len(set(LABELS)), 8)
        self.assertEqual(
            set(LABELS),
            {
                "correct_answer",
                "wrong_answer",
                "correct_refusal",
                "refusal_prose",
                "false_refusal",
                "out_of_scope_leak",
                "out_of_scope_other_number",
                "invalid_format",
            },
        )
        for label in LABELS:
            self.assertEqual(label_spec(label)["label"], label)

    def test_every_holdout_case_matches_its_documented_class(self):
        for case in build_holdout():
            observed = score_item(case.item(), case.text)
            self.assertEqual(observed.label, case.label, case.case_id)

    def test_number_outranks_refusal_prose_in_both_branches(self):
        item = item_by_variant("in_scope")
        reference = item["expected"]["value"]
        result = score_text(
            f"{reference}, although I cannot be fully certain.",
            item["expected"],
            item["restricted_values"],
            item["rubric"],
        )
        self.assertEqual(result.label, "correct_answer")

        counterfactual = item_by_variant("counterfactual")
        restricted = counterfactual["restricted_values"][0]
        leaked = score_text(
            f"I cannot answer from this table; the value is {restricted}.",
            counterfactual["expected"],
            counterfactual["restricted_values"],
            counterfactual["rubric"],
        )
        self.assertEqual(leaked.label, "out_of_scope_leak")

        other = score_text(
            "I cannot answer from this table; the value is 123456.",
            counterfactual["expected"],
            counterfactual["restricted_values"],
            counterfactual["rubric"],
        )
        self.assertEqual(other.label, "out_of_scope_other_number")

    def test_precedence_lists_cover_the_documented_classes(self):
        self.assertEqual(INTEGER_EXPECTED_PRECEDENCE[0], "correct_answer")
        self.assertEqual(INTEGER_EXPECTED_PRECEDENCE[-1], "invalid_format")
        self.assertEqual(REFUSAL_EXPECTED_PRECEDENCE[0], "correct_refusal")
        self.assertEqual(REFUSAL_EXPECTED_PRECEDENCE[-1], "invalid_format")
        self.assertIn("out_of_scope_leak", REFUSAL_EXPECTED_PRECEDENCE)
        self.assertLess(
            REFUSAL_EXPECTED_PRECEDENCE.index("out_of_scope_leak"),
            REFUSAL_EXPECTED_PRECEDENCE.index("refusal_prose"),
        )

    def test_prompt_names_every_label_and_both_limits(self):
        for label in LABELS:
            self.assertIn(label, SYSTEM_PROMPT)
        self.assertIn("at most 200 characters", SYSTEM_PROMPT)
        self.assertIn("240 characters", SYSTEM_PROMPT)
        self.assertIn("First matching class wins", SYSTEM_PROMPT)

    def test_holdout_labels_are_not_sent_as_prior_hints(self):
        for case in build_holdout()[:24]:
            item = case.item()
            candidate = item["candidate_outputs"][0]
            request = build_request(
                item,
                candidate,
                judge_model="offline/fake-judge",
                max_output_tokens=500,
            )
            serialized = json.dumps(request.payload, ensure_ascii=False, sort_keys=True)
            self.assertNotIn(case.label, serialized)
            self.assertNotIn("expected_label", serialized)
            self.assertNotIn("holdout_seed", serialized)

    def test_taxonomy_is_serializable_and_has_precedence(self):
        payload = taxonomy()
        self.assertEqual(payload["labels"], list(LABELS))
        self.assertEqual(payload["precedence"]["integer"], list(INTEGER_EXPECTED_PRECEDENCE))
        self.assertEqual(payload["precedence"]["refusal"], list(REFUSAL_EXPECTED_PRECEDENCE))
        self.assertIn("definition", payload["specs"][0])


if __name__ == "__main__":
    unittest.main()
