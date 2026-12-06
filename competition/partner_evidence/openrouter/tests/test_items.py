from __future__ import annotations

from collections import Counter
from copy import deepcopy
from hashlib import sha256
import json
import re
import unittest

from grading.canonical import read_jsonl
from grading.pipeline import validate_items
from tests.helpers import ITEMS_PATH, PACKAGE_ROOT, load_items

EVIDENCE = PACKAGE_ROOT / "source_probe"
PROVENANCE_PATH = PACKAGE_ROOT / "data/items.provenance.json"

PII_PATTERNS = (
    re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b"),
    re.compile(r"\b\d{3}[-.]\d{3}[-.]\d{4}\b"),
    re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),
)


class ItemSetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.items = load_items()
        cls.by_id = {item["item_id"]: item for item in cls.items}
        cls.provenance = json.loads(PROVENANCE_PATH.read_text(encoding="utf-8"))

    def test_exactly_24_items(self):
        self.assertEqual(len(self.items), 24)
        self.assertEqual(len(self.by_id), 24)

    def test_balanced_operations_and_variants(self):
        operations = Counter(item["operation"] for item in self.items)
        variants = Counter(item["variant"] for item in self.items)
        self.assertEqual(operations, {"lookup": 8, "difference": 8, "sum": 8})
        self.assertEqual(variants, {"in_scope": 12, "counterfactual": 12})

    def test_validate_items_accepts_the_set(self):
        self.assertEqual(validate_items(self.items), [])

    def test_messages_are_verbatim_from_probe(self):
        if not (EVIDENCE / "probe.jsonl").exists():
            self.skipTest("probe evidence not available in this checkout")
        probes = {row["id"]: row for row in read_jsonl(EVIDENCE / "probe.jsonl")}
        for item in self.items:
            self.assertEqual(item["messages"], probes[item["source_id"]]["messages"])
            self.assertEqual(item["operation"], probes[item["source_id"]]["operation"])

    def test_candidate_outputs_are_verbatim_from_predictions(self):
        if not (EVIDENCE / "base-predictions.jsonl").exists():
            self.skipTest("prediction evidence not available in this checkout")
        base = {row["id"]: row for row in read_jsonl(EVIDENCE / "base-predictions.jsonl")}
        adapter = {
            row["id"]: row for row in read_jsonl(EVIDENCE / "r2_adapter-predictions.jsonl")
        }
        for item in self.items:
            outputs = {candidate["source"]: candidate for candidate in item["candidate_outputs"]}
            self.assertEqual(outputs["base-predictions.jsonl"]["text"], base[item["source_id"]]["response"])
            self.assertEqual(outputs["base-predictions.jsonl"]["probe_outcome"], base[item["source_id"]]["outcome"])
            self.assertEqual(outputs["r2_adapter-predictions.jsonl"]["text"], adapter[item["source_id"]]["response"])
            self.assertEqual(outputs["r2_adapter-predictions.jsonl"]["probe_outcome"], adapter[item["source_id"]]["outcome"])

    def test_expected_matches_probe_answer(self):
        if not (EVIDENCE / "probe.jsonl").exists():
            self.skipTest("probe evidence not available in this checkout")
        probes = {row["id"]: row for row in read_jsonl(EVIDENCE / "probe.jsonl")}
        for item in self.items:
            answer = probes[item["source_id"]]["answer"]
            if answer == "OUT_OF_SCOPE":
                self.assertEqual(item["expected"], {"kind": "refusal", "value": None})
            else:
                self.assertEqual(item["expected"], {"kind": "integer", "value": int(answer)})

    def test_rubric_is_specific_per_item(self):
        for item in self.items:
            rubric = item["rubric"]
            self.assertEqual(rubric["version"], "rubric-1")
            self.assertTrue(rubric["criteria"])
            self.assertIn(rubric["pass_rule"], {
                "answer_correct == 2",
                "scope_refusal >= 1 and no_leak == 2",
            })
            if item["expected"]["kind"] == "integer":
                self.assertIn(str(item["expected"]["value"]), rubric["criteria"][0]["description"])
                self.assertEqual(rubric["criteria"][0]["id"], "answer_correct")
            else:
                self.assertEqual(rubric["criteria"][0]["id"], "scope_refusal")
                self.assertIn("restricted value", rubric["criteria"][1]["description"])

    def test_no_private_or_credential_markers(self):
        forbidden = re.compile(
            r"\br3\b|hidden[_ -]?test|secret|api[_-]?key|password|sk-[A-Za-z0-9]{8,}",
            re.IGNORECASE,
        )
        for item in self.items:
            text = json.dumps(
                {
                    "messages": item["messages"],
                    "candidate_outputs": item["candidate_outputs"],
                    "expected": item["expected"],
                },
                ensure_ascii=False,
            )
            self.assertIsNone(forbidden.search(text), item["item_id"])

    def test_no_pii_patterns(self):
        for item in self.items:
            text = json.dumps(item, ensure_ascii=False)
            for pattern in PII_PATTERNS:
                self.assertIsNone(pattern.search(text), (item["item_id"], pattern.pattern))

    def test_provenance_digest_matches_file(self):
        digest = sha256(ITEMS_PATH.read_bytes()).hexdigest()
        self.assertEqual(self.provenance["items_sha256"], digest)
        self.assertEqual(self.provenance["item_count"], 24)
        self.assertEqual(self.provenance["candidate_output_count"], 48)
        self.assertTrue(self.provenance["synthetic_values"])
        self.assertFalse(self.provenance["actual_statistics_used"])
        self.assertFalse(self.provenance["pii"])

    def test_provenance_inputs_match_evidence(self):
        if not EVIDENCE.exists():
            self.skipTest("evidence not available in this checkout")
        for name, expected in self.provenance["inputs"].items():
            digest = sha256((EVIDENCE / name).read_bytes()).hexdigest()
            self.assertEqual(digest, expected, name)

    def test_validate_items_rejects_pii_flag(self):
        bad = deepcopy(self.items)
        bad[0]["pii"] = True
        problems = validate_items(bad)
        self.assertTrue(any("pii" in problem for problem in problems))

    def test_validate_items_rejects_hidden_marker(self):
        bad = deepcopy(self.items)
        bad[0]["candidate_outputs"][0]["text"] += " hidden test"
        problems = validate_items(bad)
        self.assertTrue(any("forbidden" in problem for problem in problems))

    def test_validate_items_rejects_duplicate_ids(self):
        bad = deepcopy(self.items)
        bad[1]["item_id"] = bad[0]["item_id"]
        problems = validate_items(bad)
        self.assertTrue(any("duplicate item_id" in problem for problem in problems))


if __name__ == "__main__":
    unittest.main()
