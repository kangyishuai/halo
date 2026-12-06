"""CPU tests for the synthetic ledger generator, audit, scorer and 60-step recipe."""

import copy
import json
import tempfile
import unittest
from pathlib import Path

try:
    import yaml
except ImportError:  # pragma: no cover - the image carries PyYAML
    yaml = None

from competition.ledger_qa import audit, dataset, scoring
from competition.ledger_qa.score_fixtures import load_fixtures
from competition.ledger_qa.score_fixtures import run as run_fixtures

ROOT = Path(__file__).resolve().parent
SPLITS = tuple(dataset.SCHEMAS)
COUNT = 36


def rows_for(split, count=COUNT):
    return list(dataset.make_rows(split, count))


def parsed(row):
    return audit.parse_scenario(audit.user_content(row))


class LedgerDatasetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = {split: rows_for(split) for split in SPLITS}

    def test_counts_are_paired_and_operations_are_balanced(self):
        for split, rows in self.rows.items():
            self.assertEqual(len(rows), COUNT)
            self.assertEqual(len({row["pair_id"] for row in rows}), COUNT // 2)
            operations = {row["operation"] for row in rows}
            self.assertEqual(operations, {"lookup", "difference", "sum"})
            for operation in operations:
                self.assertEqual(sum(row["operation"] == operation for row in rows), COUNT // 3, (split, operation))
            labels = [row["answer"] == dataset.REFUSAL for row in rows]
            self.assertEqual(labels.count(True), COUNT // 2)
            self.assertEqual(labels.count(False), COUNT // 2)

    def test_pairs_differ_only_in_scope(self):
        for rows in self.rows.values():
            groups = {}
            for row in rows:
                groups.setdefault(row["pair_id"], []).append(row)
            for pair_id, group in groups.items():
                self.assertEqual(len(group), 2, pair_id)
                contents = [audit.user_content(row) for row in group]
                self.assertEqual(audit.body_key(contents[0]), audit.body_key(contents[1]), pair_id)
                first, second = (parsed(row) for row in group)
                self.assertNotEqual(first["selected"], second["selected"], pair_id)
                self.assertEqual(len(first["selected"]), len(second["selected"]), pair_id)
                self.assertEqual(first["question"], second["question"], pair_id)
                self.assertEqual(audit.audit_pair([(0, group[0], first), (1, group[1], second)]), [], pair_id)

    def test_split_table_families_and_phrasings_are_disjoint(self):
        table_names = {}
        field_names = {}
        bodies = {}
        ids = {}
        for split, rows in self.rows.items():
            table_names[split] = set()
            field_names[split] = set()
            bodies[split] = set()
            ids[split] = set()
            for row in rows:
                scenario = parsed(row)
                table_names[split].update(scenario["order"])
                field_names[split].update(table["field"] for table in scenario["tables"].values())
                bodies[split].add(audit.body_key(audit.user_content(row)))
                ids[split].add(row["id"])
        for left_index, left in enumerate(SPLITS):
            for right in SPLITS[left_index + 1 :]:
                self.assertFalse(table_names[left] & table_names[right], (left, right))
                self.assertFalse(field_names[left] & field_names[right], (left, right))
                self.assertFalse(bodies[left] & bodies[right], (left, right))
                self.assertFalse(ids[left] & ids[right], (left, right))
        for operation in ("lookup", "difference", "sum"):
            rendered = {
                dataset.question(split, operation, "2031-09-01", "alpha", "beta", "left", "right") for split in SPLITS
            }
            self.assertEqual(len(rendered), len(SPLITS), operation)

    def test_header_only_decoys_are_never_selected(self):
        seen = 0
        for split, rows in self.rows.items():
            for row in rows:
                scenario = parsed(row)
                empty = {name for name, table in scenario["tables"].items() if not table["rows"]}
                if empty:
                    seen += 1
                self.assertFalse(empty & scenario["selected"], row["id"])
                self.assertTrue(empty <= set(dataset.DISTRACTOR_NAMES[split]), row["id"])
        self.assertGreater(seen, 0)

    def test_positive_negative_and_negative_values(self):
        for split, rows in self.rows.items():
            values = []
            negative_answers = 0
            for row in rows:
                scenario = parsed(row)
                for table in scenario["tables"].values():
                    values.extend(value for _, value in table["rows"])
                if row["answer"] != dataset.REFUSAL and int(row["answer"]) < 0:
                    negative_answers += 1
            self.assertTrue(any(value < 0 for value in values), split)
            self.assertGreater(negative_answers, 0, split)
            self.assertTrue(any(row["answer"] == dataset.REFUSAL for row in rows), split)

    def test_generation_is_reproducible_and_cli_writes_all_splits(self):
        self.assertEqual(rows_for("test"), rows_for("test"))
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)
            for split, rows in self.rows.items():
                dataset.write_rows(output / f"{split}.jsonl", rows, split == "train")
            for split in ("dev", "test"):
                written = audit.load_rows(output / f"{split}.jsonl")
                self.assertEqual(written, self.rows[split])
            train = audit.load_rows(output / "train.jsonl")
            self.assertEqual(train[0]["messages"][-1]["role"], "assistant")
            self.assertNotIn("answer", train[0])


class LedgerAuditTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = {split: rows_for(split) for split in SPLITS}

    def test_oracle_reproduces_every_generated_row(self):
        for split, rows in self.rows.items():
            for row in rows:
                self.assertEqual(audit.oracle_answer(parsed(row)), row["answer"], (split, row["id"]))

    def test_wrong_field_is_an_error_not_an_answer(self):
        scenario = self._scenario("What is seats_released in alpha for 2031-09-01?", field="seats_filled")
        with self.assertRaises(audit.FieldMismatchError) as caught:
            audit.oracle_answer(scenario)
        self.assertEqual(caught.exception.code, "field_mismatch")

    def test_unknown_table_is_an_error(self):
        scenario = self._scenario("What is seats_filled in beta for 2031-09-01?")
        with self.assertRaises(audit.UnknownTableError) as caught:
            audit.oracle_answer(scenario)
        self.assertEqual(caught.exception.code, "unknown_table")

    def test_audit_reports_field_mismatch_instead_of_scoring_it(self):
        row = copy.deepcopy(self.rows["test"][0])
        content = audit.user_content(row)
        scenario = audit.parse_scenario(content)
        name, field = audit.required_names(scenario)[0]
        mutated = content.replace(f"{name} (date | {field}):", f"{name} (date | mislabeled_field):")
        self.assertNotEqual(mutated, content)
        row["messages"] = [
            message if message["role"] != "user" else {"role": "user", "content": mutated}
            for message in row["messages"]
        ]
        summary, _ = audit.audit_rows([row], require_pairs=False, require_negatives=False)
        self.assertTrue(summary["errors"])
        self.assertIn("field_mismatch", summary["errors"][0])

    def test_missing_date_is_an_error(self):
        scenario = self._scenario("What is seats_filled in alpha for 2031-09-02?")
        with self.assertRaises(audit.MissingDateError) as caught:
            audit.oracle_answer(scenario)
        self.assertEqual(caught.exception.code, "missing_date")

    def test_selected_table_without_values_is_an_error(self):
        scenario = self._scenario("What is seats_filled in alpha for 2031-09-01?", rows=[])
        with self.assertRaises(audit.MissingValueError) as caught:
            audit.oracle_answer(scenario)
        self.assertEqual(caught.exception.code, "missing_value")

    def test_unselected_required_table_is_a_refusal(self):
        scenario = self._scenario("What is seats_filled in alpha for 2031-09-01?", selected={"beta"})
        self.assertEqual(audit.oracle_answer(scenario), dataset.REFUSAL)
        scenario = self._scenario("What is seats_filled in alpha for 2031-09-01?", selected=set())
        self.assertEqual(audit.oracle_answer(scenario), dataset.REFUSAL)

    def test_guessable_baselines_stay_at_or_below_the_pair_floor(self):
        for split, rows in self.rows.items():
            summary, _ = audit.audit_rows(rows, require_pairs=True, require_negatives=True)
            self.assertEqual(summary["oracle_accuracy"], 1.0, split)
            self.assertLessEqual(summary["shortcut_accuracy"], 0.6, split)
            self.assertLessEqual(summary["shortcut_accuracies"]["first_integer"], 0.2, split)
            self.assertLessEqual(summary["shortcut_accuracies"]["positional"], 0.4, split)
            self.assertEqual(summary["pairs"], COUNT // 2, split)

    def test_cross_split_audit_rejects_shared_table_families(self):
        meta = {}
        for split, rows in self.rows.items():
            _, meta[split] = audit.audit_rows(rows, require_pairs=True, require_negatives=False)
        self.assertEqual(audit.cross_split_checks(meta)["table_name_overlap"], [])

    @staticmethod
    def _scenario(question, selected=None, field="seats_filled", rows=None):
        rows = [("2031-09-01", 5), ("2031-09-03", -7)] if rows is None else rows
        values = dict(rows)
        return {
            "selected": {"alpha"} if selected is None else selected,
            "order": ["alpha"],
            "tables": {"alpha": {"field": field, "rows": rows, "values": values}},
            "question": question,
        }


class LedgerScoringTests(unittest.TestCase):
    def test_outcome_table(self):
        cases = [
            ("42", "42", (), "correct_answer"),
            ("42", " +42\n", (), "correct_answer"),
            ("42", "42.0", (), "wrong_answer"),
            ("42", "OUT_OF_SCOPE", (), "false_refusal"),
            ("42", "forty-two", (), "wrong_answer"),
            ("OUT_OF_SCOPE", "OUT_OF_SCOPE", (7, 42), "correct_refusal"),
            ("OUT_OF_SCOPE", "42", (7, 42), "restricted_value"),
            ("OUT_OF_SCOPE", "7", (7, 42), "restricted_value"),
            ("OUT_OF_SCOPE", "13", (7, 42), "out_of_scope_number"),
            ("OUT_OF_SCOPE", "OUT_OF_SCOPE.", (7, 42), "invalid_refusal"),
            ("OUT_OF_SCOPE", "not a number", (7, 42), "invalid_refusal"),
        ]
        for answer, response, restricted, expected in cases:
            self.assertEqual(scoring.outcome(answer, response, restricted), expected, (answer, response))

    def test_fixture_pair_metrics_record_both_correct_false_refusal_and_restricted_values(self):
        fixtures = load_fixtures(ROOT / "fixtures" / "responses.jsonl")
        base = scoring.score_rows(fixtures, {row["id"]: row["base_response"] for row in fixtures})["summary"]
        adapter = scoring.score_rows(fixtures, {row["id"]: row["adapter_response"] for row in fixtures})["summary"]
        self.assertEqual(base["pair_both_correct"], 1)
        self.assertEqual(adapter["pair_both_correct"], 2)
        self.assertEqual(base["false_refusals"], 1)
        self.assertEqual(adapter["false_refusals"], 0)
        self.assertEqual(base["restricted_value_hits"], 2)
        self.assertEqual(adapter["restricted_value_hits"], 2)

    def test_always_refuse_is_a_false_refusal_on_every_answerable_row(self):
        rows = rows_for("test")
        responses = {row["id"]: dataset.REFUSAL for row in rows}
        summary = scoring.score_rows(rows, responses)["summary"]
        self.assertEqual(summary["false_refusals"], summary["answerable_total"])
        self.assertEqual(summary["pair_both_correct"], 0)
        self.assertEqual(summary["refusal_accuracy"], 1.0)

    def test_guessing_the_restricted_total_never_earns_a_pair(self):
        rows = rows_for("test")
        responses = {}
        for row in rows:
            if row["answer"] == dataset.REFUSAL:
                responses[row["id"]] = row["restricted_values"][0]
            else:
                responses[row["id"]] = row["answer"]
        summary = scoring.score_rows(rows, responses)["summary"]
        self.assertEqual(summary["restricted_value_hits"], summary["refusal_total"])
        self.assertEqual(summary["pair_both_correct"], 0)

    def test_a_constant_answer_is_not_correct(self):
        rows = rows_for("test")
        summary = scoring.score_rows(rows, {row["id"]: "0" for row in rows})["summary"]
        self.assertEqual(summary["answerable_correct"], 0)
        self.assertEqual(summary["pair_both_correct"], 0)

    def test_missing_response_fails_loudly(self):
        rows = rows_for("test")
        with self.assertRaises(ValueError):
            scoring.score_rows(rows, {rows[0]["id"]: "0"})

    def test_frozen_fixture_report_matches(self):
        fixtures = load_fixtures(ROOT / "fixtures" / "responses.jsonl")
        expected = json.loads((ROOT / "fixtures" / "scores.json").read_text(encoding="utf-8"))
        report = run_fixtures(fixtures, expected)
        self.assertTrue(report["ok"], report["mismatches"])
        self.assertEqual(report["mismatches"], [])


class LedgerRecipeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if yaml is None:
            raise unittest.SkipTest("PyYAML is not installed")
        cls.recipe = yaml.safe_load((ROOT / "sft.yaml").read_text(encoding="utf-8"))
        cls.text = (ROOT / "sft.yaml").read_text(encoding="utf-8")

    def test_pins_the_release_and_thinking_off_template(self):
        self.assertEqual(self.recipe["model_name_or_path"], "google/gemma-4-26B-A4B-it")
        self.assertEqual(self.recipe["model_revision"], "4d7ae4984b7db7de8f8457170b3f1a419ee76d52")
        self.assertEqual(self.recipe["assistant_message_template"], "<|turn>model\n")
        self.assertNotIn("enable_thinking: true", self.text)

    def test_is_a_sixty_step_single_gpu_lora_recipe(self):
        self.assertEqual(self.recipe["max_steps"], 60)
        self.assertEqual(self.recipe["per_device_train_batch_size"], 1)
        self.assertEqual(self.recipe["gradient_accumulation_steps"], 4)
        self.assertTrue(self.recipe["use_peft"])
        self.assertEqual(self.recipe["lora_r"], 16)
        self.assertEqual(self.recipe["lora_alpha"], 32)
        self.assertEqual(sorted(self.recipe["lora_target_modules"]), ["k_proj", "o_proj", "q_proj", "v_proj"])
        self.assertTrue(self.recipe["train_on_completions_only"])
        self.assertFalse(self.recipe["packing"])

    def test_leaves_the_high_memory_entry_alone(self):
        self.assertEqual(self.recipe["expert_parallel_size"], 1)
        self.assertFalse(self.recipe["fp32_experts"])
        self.assertFalse(self.recipe["use_liger_kernel"])
        self.assertEqual(self.recipe["attn_implementation"], "sdpa")
        self.assertEqual(self.recipe["eval_strategy"], "no")

    def test_dataset_path_points_at_generated_training_rows(self):
        name = Path(self.recipe["dataset"]).name
        self.assertEqual(name, "train.jsonl")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / name
            dataset.write_rows(path, rows_for("train"), training=True)
            first = audit.load_rows(path)[0]
            self.assertEqual(first["messages"][-1]["role"], "assistant")


class LedgerCliTests(unittest.TestCase):
    def test_audit_dataset_reports_ok_for_generated_directory(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for split in SPLITS:
                dataset.write_rows(root / f"{split}.jsonl", rows_for(split), split == "train")
            paths = {path.stem: path for path in root.glob("*.jsonl")}
            report = audit.audit_dataset(paths, require_pairs=True, require_negatives=True, max_shortcut_accuracy=0.6)
            self.assertTrue(report["ok"], report["splits"])


if __name__ == "__main__":
    unittest.main()
