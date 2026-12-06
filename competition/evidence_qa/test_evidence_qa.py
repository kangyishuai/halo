"""Deterministic tests for the evidence-QA generator, audit and scorer."""

from __future__ import annotations

import copy
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import corpus
import generate
import score

ROWS = 48
SCRIPT_DIR = Path(__file__).resolve().parent


class CorpusTests(unittest.TestCase):
    """Generation, audit and counterfactual invariants."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.rows = {split: corpus.generate_split(split, ROWS, corpus.DEFAULT_SEED) for split in corpus.SPLIT_FAMILIES}

    def test_generation_is_reproducible(self) -> None:
        again = corpus.generate_split("test", ROWS, corpus.DEFAULT_SEED)
        self.assertEqual(generate.render_jsonl(self.rows["test"]), generate.render_jsonl(again))
        shifted = corpus.generate_split("test", ROWS, corpus.DEFAULT_SEED + 1)
        self.assertNotEqual(generate.render_jsonl(self.rows["test"]), generate.render_jsonl(shifted))

    def test_audit_is_clean(self) -> None:
        audit = corpus.audit_rows(self.rows)
        self.assertTrue(audit["ok"], audit["errors"])
        self.assertTrue(all(check["ok"] for check in audit["checks"]))
        self.assertEqual(audit["stats"]["rows"], 3 * ROWS)

    def test_families_are_split_isolated(self) -> None:
        families = {split: {row["family"] for row in rows} for split, rows in self.rows.items()}
        self.assertEqual(families["train"], {"ledger", "manifest"})
        self.assertEqual(families["dev"], {"roster", "sections"})
        self.assertEqual(families["test"], {"signal", "pairwise"})
        self.assertEqual(len(set().union(*families.values())), 6)

    def test_labels_and_targets_match(self) -> None:
        for rows in self.rows.values():
            for row in rows:
                family = corpus.FAMILIES_BY_NAME[row["family"]]
                label = corpus.solve(family, row["records"], corpus.query_from_dict(row["query"]))
                self.assertEqual(corpus.label_to_dict(label), row["label"])
                self.assertEqual(row["messages"][2]["content"], corpus.target_from_label(label))

    def test_tampered_label_is_detected(self) -> None:
        rows = copy.deepcopy(self.rows)
        row = next(row for row in rows["test"] if row["label"]["status"] == "answer")
        row["label"]["answer"] += 1
        self.assertFalse(corpus.audit_rows(rows)["ok"])

    def test_tampered_edit_is_detected(self) -> None:
        rows = copy.deepcopy(self.rows)
        row = next(row for row in rows["test"] if row["edit"] and row["edit"].get("kind") == "shift_value")
        row["edit"]["delta"] += 1
        self.assertFalse(corpus.audit_rows(rows)["ok"])

    def test_tampered_record_is_detected(self) -> None:
        rows = copy.deepcopy(self.rows)
        row = next(row for row in rows["test"] if row["family"] == "signal")
        record = next(record for record in row["records"] if "samples" in record)
        record["samples"][0]["level"] += 1
        self.assertFalse(corpus.audit_rows(rows)["ok"])

    def test_every_counterfactual_is_one_edit(self) -> None:
        for rows in self.rows.values():
            by_pair: dict[str, list[dict]] = {}
            for row in rows:
                by_pair.setdefault(row["pair_id"], []).append(row)
            for pair in by_pair.values():
                self.assertEqual(len(pair), 2)
                family = corpus.FAMILIES_BY_NAME[pair[0]["family"]]
                answer = next((row for row in pair if row["label"]["status"] == "answer"), None)
                if answer is not None and pair[0]["pair_kind"] in ("sufficiency", "restore"):
                    negative = next(row for row in pair if row is not answer)
                    diff = corpus.record_diff(family, answer["records"], negative["records"])
                else:
                    diff = corpus.record_diff(family, pair[0]["records"], pair[1]["records"])
                self.assertNotIn(diff["kind"], {"none", "multiple_record_changes"})
                if diff["kind"] == "record":
                    self.assertNotIn(diff["change"], {"none", "multiple_slot_changes"})

    def test_pair_kind_plan_balances_classes(self) -> None:
        for count in (2, 3, 4, 10, 24, 120):
            kinds = corpus.pair_kind_plan(count)
            self.assertEqual(len(kinds), count)
            negatives = sum(
                1
                for kind in kinds
                for _ in range(2 if kind == "conflict_shift" else 1 if kind in ("sufficiency", "restore") else 0)
            )
            self.assertEqual(negatives, count, (count, kinds))


class ScorerTests(unittest.TestCase):
    """Prediction parsing, metrics and anti-shortcut baselines."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.rows = corpus.generate_split("test", ROWS, corpus.DEFAULT_SEED)

    def test_parse_response(self) -> None:
        parsed = score.parse_response("CITE: G-00001, G-00002\nANSWER: 12")
        self.assertEqual(parsed["citations"], ("G-00001", "G-00002"))
        self.assertEqual(parsed["answer"], 12)
        self.assertFalse(parsed["insufficient"])
        refusal = score.parse_response("CITE: NONE\nANSWER: INSUFFICIENT")
        self.assertTrue(refusal["insufficient"])
        self.assertEqual(refusal["citations"], ())
        punctuated = score.parse_response("CITE: `G-00001`, `G-00002`.\nANSWER: 12.")
        self.assertEqual(punctuated["citations"], ("G-00001", "G-00002"))
        self.assertEqual(punctuated["answer"], 12)
        self.assertIsNotNone(score.parse_response("ANSWER: 3")["error"])
        self.assertIsNotNone(score.parse_response("CITE: NONE\nANSWER: three")["error"])
        inline = score.parse_response("Reasoning...\nCITE: G-00001\nANSWER: -4\n")
        self.assertEqual(inline["answer"], -4)

    def test_oracle_scores_one(self) -> None:
        report = score.evaluate(self.rows, score.oracle_predictions(self.rows))
        self.assertEqual(report["metrics"]["joint_exact"], 1.0)
        self.assertEqual(report["metrics"]["balanced_joint"], 1.0)
        self.assertEqual(report["metrics"]["answerability_mcc"], 1.0)
        self.assertFalse(report["metrics"]["degenerate_constant"])

    def test_constant_policies_do_not_win(self) -> None:
        check = score.gaming_check(self.rows)
        self.assertTrue(check["pass"], check["checks"])
        refusal = check["scores"]["always_insufficient"]
        self.assertFalse(refusal["valid"])
        self.assertEqual(refusal["answerable_joint_exact"], 0.0)
        self.assertEqual(refusal["answerability_mcc"], 0.0)
        self.assertLess(check["scores"]["cite_first"]["answerable_joint_exact"], 0.05)
        self.assertEqual(check["scores"]["cite_all"]["citation_set_exact"], 0.0)
        self.assertFalse(score.quality_gate(refusal)["pass"])
        self.assertTrue(score.quality_gate(check["scores"]["oracle"])["pass"])

    def test_prediction_alignment_is_strict(self) -> None:
        predictions = score.oracle_predictions(self.rows)
        with self.assertRaises(ValueError):
            score.evaluate(self.rows, predictions[:-1])
        with self.assertRaises(ValueError):
            score.evaluate(self.rows, [*predictions, predictions[0]])

    def test_wrong_citation_is_not_joint_correct(self) -> None:
        predictions = copy.deepcopy(score.oracle_predictions(self.rows))
        answerable = next(
            row for row, prediction in zip(self.rows, predictions, strict=True) if row["label"]["status"] == "answer"
        )
        prediction = predictions[self.rows.index(answerable)]
        record_ids = [record["id"] for record in answerable["records"]]
        wrong = next(record_id for record_id in record_ids if record_id not in answerable["label"]["citations"])
        prediction["response"] = f"CITE: {wrong}\nANSWER: {answerable['label']['answer']}"
        report = score.evaluate(self.rows, predictions)
        self.assertLess(report["metrics"]["joint_exact"], 1.0)
        self.assertEqual(report["metrics"]["answer_value_accuracy"], 1.0)
        self.assertLess(report["metrics"]["citation_set_exact"], 1.0)


class EndToEndTests(unittest.TestCase):
    """The documented CLI writes the contract and is byte-reproducible."""

    def test_cli_writes_and_rechecks(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            command = [
                sys.executable,
                str(SCRIPT_DIR / "generate.py"),
                "--out-dir",
                directory,
                "--train",
                str(ROWS),
                "--dev",
                str(ROWS),
                "--test",
                str(ROWS),
            ]
            subprocess.run(command, cwd=SCRIPT_DIR, check=True, capture_output=True, text=True)
            contract = json.loads((Path(directory) / "contract.json").read_text())
            self.assertEqual(contract["seed"], corpus.DEFAULT_SEED)
            self.assertTrue(contract["synthetic"])
            self.assertFalse(contract["personal_data"])
            self.assertEqual(contract["license"], "Apache-2.0")
            self.assertEqual(contract["splits"]["test"]["rows"], ROWS)
            self.assertEqual(contract["sft"]["conversation_field"], "messages")
            self.assertTrue((Path(directory) / "test.oracle.jsonl").is_file())
            subprocess.run(
                [*command, "--check"],
                cwd=SCRIPT_DIR,
                check=True,
                capture_output=True,
                text=True,
            )
            audit_command = [
                sys.executable,
                str(SCRIPT_DIR / "audit.py"),
                "--data-dir",
                directory,
            ]
            subprocess.run(audit_command, cwd=SCRIPT_DIR, check=True, capture_output=True, text=True)
            test_path = Path(directory) / "test.jsonl"
            rows = [json.loads(line) for line in test_path.read_text().splitlines()]
            rows[0]["records"][0]["kind"] = "tampered"
            test_path.write_text("".join(json.dumps(row) + "\n" for row in rows))
            rejected = subprocess.run(audit_command, cwd=SCRIPT_DIR, capture_output=True, text=True)
            self.assertNotEqual(rejected.returncode, 0)


if __name__ == "__main__":
    unittest.main()
