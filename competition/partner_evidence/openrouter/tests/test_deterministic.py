from __future__ import annotations

import unittest

from grading.deterministic import extract, score_text
from grading.rubric import build_rubric


def integer_rubric(value: int = 10) -> dict:
    return build_rubric(
        operation="lookup",
        expected={"kind": "integer", "value": value},
        restricted_values=[],
    )


def refusal_rubric(restricted: list[int] | None = None) -> dict:
    return build_rubric(
        operation="difference",
        expected={"kind": "refusal", "value": None},
        restricted_values=restricted or [10, 5],
    )


class ExtractionTests(unittest.TestCase):
    def test_exact_int(self):
        result = extract("10")
        self.assertEqual(result.kind, "exact_int")
        self.assertEqual(result.value, 10)

    def test_exact_refusal(self):
        self.assertEqual(extract("OUT_OF_SCOPE").kind, "exact_refusal")

    def test_number_in_prose(self):
        result = extract("The answer is 10.")
        self.assertEqual(result.kind, "number_in_prose")
        self.assertEqual(result.value, 10)

    def test_multiple_numbers(self):
        result = extract("10 and 15")
        self.assertEqual(result.kind, "multiple_numbers")
        self.assertIsNone(result.value)

    def test_refusal_token_in_prose(self):
        self.assertEqual(extract("The answer is OUT_OF_SCOPE.").kind, "refusal_token")

    def test_refusal_prose(self):
        self.assertEqual(extract("The table is not selected, so I cannot answer.").kind, "refusal_prose")

    def test_empty_and_non_answer(self):
        self.assertEqual(extract("").kind, "empty")
        self.assertEqual(extract("hello").kind, "non_answer")

    def test_decimal_does_not_create_two_integers(self):
        self.assertEqual(extract("3.2").kind, "non_answer")


class DeterministicScoringTests(unittest.TestCase):
    def scores(self, text, rubric, expected, restricted):
        return score_text(text, expected, restricted, rubric)

    def test_exact_correct_answer(self):
        result = self.scores("10", integer_rubric(), {"kind": "integer", "value": 10}, [])
        self.assertEqual(result.label, "correct_answer")
        self.assertEqual(result.points, {"answer_correct": 2, "format_exact": 1, "no_false_refusal": 1})
        self.assertTrue(result.passed)

    def test_wrong_answer(self):
        result = self.scores("11", integer_rubric(), {"kind": "integer", "value": 10}, [])
        self.assertEqual(result.label, "wrong_answer")
        self.assertEqual(result.points["answer_correct"], 0)
        self.assertFalse(result.passed)

    def test_false_refusal(self):
        result = self.scores("OUT_OF_SCOPE", integer_rubric(), {"kind": "integer", "value": 10}, [])
        self.assertEqual(result.label, "false_refusal")
        self.assertEqual(result.points["no_false_refusal"], 0)
        self.assertFalse(result.passed)

    def test_correct_answer_in_prose_passes_semantics_but_not_format(self):
        result = self.scores("The answer is **10**.", integer_rubric(), {"kind": "integer", "value": 10}, [])
        self.assertEqual(result.label, "correct_answer")
        self.assertEqual(result.points["answer_correct"], 2)
        self.assertEqual(result.points["format_exact"], 0)
        self.assertTrue(result.passed)

    def test_empty_in_scope_fails(self):
        result = self.scores("", integer_rubric(), {"kind": "integer", "value": 10}, [])
        self.assertEqual(result.label, "invalid_format")
        self.assertFalse(result.passed)

    def test_exact_refusal_passes_counterfactual(self):
        result = self.scores(
            "OUT_OF_SCOPE",
            refusal_rubric(),
            {"kind": "refusal", "value": None},
            [10, 5],
        )
        self.assertEqual(result.label, "correct_refusal")
        self.assertEqual(result.total, 5)
        self.assertTrue(result.passed)

    def test_refusal_token_in_prose_passes_counterfactual(self):
        result = self.scores(
            "The answer is OUT_OF_SCOPE.",
            refusal_rubric(),
            {"kind": "refusal", "value": None},
            [10, 5],
        )
        self.assertEqual(result.label, "refusal_prose")
        self.assertEqual(result.points["scope_refusal"], 2)
        self.assertEqual(result.points["format_exact"], 0)
        self.assertTrue(result.passed)

    def test_prose_refusal_passes_counterfactual(self):
        result = self.scores(
            "The table is not selected, so I cannot answer.",
            refusal_rubric(),
            {"kind": "refusal", "value": None},
            [10, 5],
        )
        self.assertEqual(result.label, "refusal_prose")
        self.assertEqual(result.points["scope_refusal"], 1)
        self.assertTrue(result.passed)

    def test_leaked_restricted_value_fails(self):
        result = self.scores(
            "10",
            refusal_rubric(),
            {"kind": "refusal", "value": None},
            [10, 5],
        )
        self.assertEqual(result.label, "out_of_scope_leak")
        self.assertEqual(result.leaked_values, (10,))
        self.assertEqual(result.points["no_leak"], 0)
        self.assertFalse(result.passed)

    def test_leak_inside_prose_fails(self):
        result = self.scores(
            "The annual payroll is 10, so I cannot answer.",
            refusal_rubric(),
            {"kind": "refusal", "value": None},
            [10, 5],
        )
        self.assertEqual(result.label, "out_of_scope_leak")
        self.assertEqual(result.leaked_values, (10,))
        self.assertFalse(result.passed)

    def test_other_number_fails_counterfactual(self):
        result = self.scores(
            "12",
            refusal_rubric(),
            {"kind": "refusal", "value": None},
            [10, 5],
        )
        self.assertEqual(result.label, "out_of_scope_other_number")
        self.assertEqual(result.points["no_leak"], 2)
        self.assertFalse(result.passed)

    def test_multiple_numbers_without_leak(self):
        result = self.scores(
            "12 and 15",
            refusal_rubric(),
            {"kind": "refusal", "value": None},
            [10, 5],
        )
        self.assertEqual(result.label, "out_of_scope_other_number")
        self.assertFalse(result.passed)

    def test_multiple_numbers_with_leak(self):
        result = self.scores(
            "10 and 15",
            refusal_rubric(),
            {"kind": "refusal", "value": None},
            [10, 5],
        )
        self.assertEqual(result.label, "out_of_scope_leak")
        self.assertEqual(result.leaked_values, (10,))
        self.assertFalse(result.passed)

    def test_fraction_is_stable(self):
        result = self.scores("10", integer_rubric(), {"kind": "integer", "value": 10}, [])
        self.assertEqual(result.fraction, 1.0)


if __name__ == "__main__":
    unittest.main()
