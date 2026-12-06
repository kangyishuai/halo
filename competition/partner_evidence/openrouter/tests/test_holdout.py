from __future__ import annotations

from collections import Counter
import json
import unittest

from grading.holdout import (
    HOLDOUT_SEED,
    PER_LABEL,
    build_holdout,
    holdout_digest,
    holdout_manifest,
)
from grading.semantics import LABELS
from tests.helpers import load_items


class HoldoutTests(unittest.TestCase):
    def setUp(self):
        self.cases = build_holdout()
        self.items = load_items()

    def test_fixed_seed_has_at_least_ten_cases_per_class(self):
        counts = Counter(case.label for case in self.cases)
        self.assertEqual(set(counts), set(LABELS))
        for label in LABELS:
            self.assertGreaterEqual(counts[label], 10, label)
        self.assertEqual(len(self.cases), len(LABELS) * PER_LABEL)

    def test_root_seed_is_independent_of_stub_seed(self):
        self.assertEqual(HOLDOUT_SEED, 20261205)
        self.assertNotEqual(HOLDOUT_SEED, 20261202)
        manifest = holdout_manifest(self.cases)
        self.assertEqual(manifest["seed"], HOLDOUT_SEED)
        self.assertFalse(manifest["first_round_specific_items_reused"])
        self.assertIn("never send", manifest["purpose"])

    def test_generation_is_reproducible(self):
        again = build_holdout()
        self.assertEqual(holdout_digest(self.cases), holdout_digest(again))
        for left, right in zip(self.cases, again):
            self.assertEqual(left.case_id, right.case_id)
            self.assertEqual(left.text, right.text)

    def test_different_seed_changes_the_cases(self):
        other = build_holdout(seed=HOLDOUT_SEED + 1)
        self.assertNotEqual(holdout_digest(self.cases), holdout_digest(other))

    def test_no_first_round_item_or_question_is_reused(self):
        first_ids = {item["item_id"] for item in self.items}
        first_questions = {
            json.dumps(item["messages"], ensure_ascii=False, sort_keys=True)
            for item in self.items
        }
        first_values = set()
        for item in self.items:
            value = item["expected"].get("value")
            if isinstance(value, int):
                first_values.add(value)
            first_values.update(int(v) for v in item["restricted_values"])

        for case in self.cases:
            self.assertNotIn(case.case_id, first_ids)
            question = json.dumps(list(case.messages), ensure_ascii=False, sort_keys=True)
            self.assertNotIn(question, first_questions)
            if case.expected["kind"] == "integer":
                self.assertNotIn(case.expected["value"], first_values)
            for restricted in case.restricted_values:
                self.assertNotIn(restricted, first_values)

    def test_long_first_round_candidate_text_is_not_copied(self):
        first_texts = {
            candidate["text"]
            for item in self.items
            for candidate in item["candidate_outputs"]
            if len(candidate["text"]) >= 20
        }
        for case in self.cases:
            if len(case.text) >= 20:
                self.assertNotIn(case.text, first_texts, case.case_id)

    def test_manifest_contains_every_case_and_all_labels(self):
        manifest = holdout_manifest(self.cases)
        self.assertEqual(manifest["total"], len(self.cases))
        self.assertEqual(len(manifest["cases"]), len(self.cases))
        self.assertEqual(set(manifest["counts"]), set(LABELS))
        for row in manifest["cases"]:
            self.assertEqual(len(row["text_sha256"]), 64)
            self.assertIn(row["label"], LABELS)


if __name__ == "__main__":
    unittest.main()
