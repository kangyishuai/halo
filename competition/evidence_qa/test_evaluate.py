"""CPU tests for the evidence-QA SFT/evaluation contract, parser fixtures and arm comparison."""

from __future__ import annotations

import argparse
import copy
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import corpus
import evaluate
import score

SCRIPT_DIR = Path(__file__).resolve().parent
DATA_DIR = SCRIPT_DIR / "data"
RECIPE = SCRIPT_DIR / "sft" / "nemotron-3.5-lightning-evidence-qa-60.yaml"
FIXTURES = SCRIPT_DIR / "fixtures" / "parser_cases.json"


def read_recipe_scalars(path: Path) -> dict:
    """Read the flat scalar keys of the recipe; nested lists and mappings stay out of this check."""
    values: dict[str, object] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line or line[0].isspace() or line.startswith(("#", "-")):
            continue
        key, separator, raw = line.partition(":")
        if not separator or not raw.strip():
            continue
        value = raw.strip()
        if value.startswith('"'):
            values[key] = json.loads(value)
            continue
        value = value.split(" #", 1)[0].strip()
        if not value:
            continue
        elif value in ("true", "false"):
            values[key] = value == "true"
        elif value == "none":
            values[key] = None
        elif value.lstrip("-").isdigit():
            values[key] = int(value)
        else:
            try:
                values[key] = float(value)
            except ValueError:
                values[key] = value
    return values


def load_rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def namespace(**overrides) -> argparse.Namespace:
    values = {
        "model": evaluate.DEFAULT_MODEL,
        "revision": evaluate.DEFAULT_REVISION,
        "data": DATA_DIR,
        "split": evaluate.DEFAULT_SPLIT,
        "dtype": evaluate.DEFAULT_DTYPE,
        "attn_implementation": evaluate.DEFAULT_ATTN_IMPLEMENTATION,
        "device": "auto",
        "max_length": evaluate.DEFAULT_MAX_LENGTH,
        "max_new_tokens": evaluate.DEFAULT_MAX_NEW_TOKENS,
        "seed": evaluate.DEFAULT_SEED,
    }
    values.update(overrides)
    return argparse.Namespace(**values)


class DatasetContractTests(unittest.TestCase):
    """The committed split, the recipe and the evaluation defaults must describe one run."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.contract = json.loads((DATA_DIR / "contract.json").read_text(encoding="utf-8"))
        cls.test_rows = load_rows(DATA_DIR / "test.jsonl")
        cls.recipe = read_recipe_scalars(RECIPE)

    def test_committed_data_regenerates_byte_for_byte(self) -> None:
        result = subprocess.run(
            [sys.executable, str(SCRIPT_DIR / "generate.py"), "--out-dir", str(DATA_DIR), "--check"],
            cwd=SCRIPT_DIR,
            capture_output=True,
            text=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_committed_data_passes_its_audit(self) -> None:
        result = subprocess.run(
            [sys.executable, str(SCRIPT_DIR / "audit.py"), "--data-dir", str(DATA_DIR)],
            cwd=SCRIPT_DIR,
            capture_output=True,
            text=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_contract_matches_the_evaluation(self) -> None:
        self.assertEqual(self.contract["name"], "halo-evidence-qa")
        self.assertEqual(self.contract["license"], "Apache-2.0")
        self.assertTrue(self.contract["synthetic"])
        self.assertFalse(self.contract["personal_data"])
        self.assertEqual(self.contract["splits"]["test"]["rows"], len(self.test_rows))
        self.assertEqual(self.contract["sft"]["assistant_message_template"], "<|im_start|>assistant\n")
        report = score.evaluate(self.test_rows, score.oracle_predictions(self.test_rows))
        self.assertEqual(report["metrics"]["joint_exact"], 1.0)

    def test_recipe_matches_the_evaluation_contract(self) -> None:
        self.assertEqual(self.recipe["model_name_or_path"], evaluate.DEFAULT_MODEL)
        self.assertEqual(self.recipe["model_revision"], evaluate.DEFAULT_REVISION)
        self.assertEqual(self.recipe["dataset"], "competition/evidence_qa/data/train.jsonl")
        self.assertEqual(self.recipe["assistant_message_template"], self.contract["sft"]["assistant_message_template"])
        self.assertEqual(self.recipe["max_length"], evaluate.DEFAULT_MAX_LENGTH)
        self.assertEqual(self.recipe["max_steps"], 60)
        self.assertEqual(self.recipe["save_steps"], 60)
        self.assertTrue(self.recipe["save_only_model"])
        self.assertTrue(self.recipe["use_peft"])
        self.assertIsNone(self.recipe["moe_balancing"])
        self.assertFalse(self.recipe["packing"])
        self.assertEqual(self.recipe["expert_parallel_size"], 1)
        self.assertEqual(self.recipe["seed"], evaluate.DEFAULT_SEED)
        self.assertEqual(self.recipe["data_seed"], evaluate.DEFAULT_SEED)
        self.assertTrue(str(self.recipe["output_dir"]).startswith("/tmp/"))

    def test_recipe_keeps_expert_adapters_out_of_the_evaluated_adapter(self) -> None:
        text = RECIPE.read_text(encoding="utf-8")
        for target in ("q_proj", "k_proj", "v_proj", "o_proj", "in_proj", "out_proj"):
            self.assertIn(f"- {target}", text)
        self.assertNotIn("up_proj", text)
        self.assertNotIn("down_proj", text)
        self.assertIn("use_reentrant: false", text)

    def test_committed_data_stays_small(self) -> None:
        total = sum(path.stat().st_size for path in DATA_DIR.iterdir() if path.is_file())
        self.assertLess(total, 5_000_000)


class ParserFixtureTests(unittest.TestCase):
    """Model-shaped responses must map to the expected citation/value outcome."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.fixture = json.loads(FIXTURES.read_text(encoding="utf-8"))
        cls.rows = {row["id"]: row for row in load_rows(DATA_DIR / "test.jsonl")}

    def test_fixture_rows_exist(self) -> None:
        for key in ("answerable_row", "insufficient_row"):
            self.assertIn(self.fixture[key], self.rows)

    def test_every_parser_case(self) -> None:
        for case in self.fixture["cases"]:
            with self.subTest(case=case["name"]):
                row = self.rows[self.fixture[case["row"]]]
                parsed = score.parse_response(case["response"])
                self.assertEqual(list(parsed["citations"]), case["citations"])
                self.assertEqual(parsed["answer"], case["answer"])
                self.assertEqual(parsed["insufficient"], case["insufficient"])
                report = score.evaluate([row], [{"id": row["id"], "response": case["response"]}])
                self.assertEqual(report["rows"][0]["outcome"], case["outcome"])

    def test_malformed_response_is_not_silently_a_refusal(self) -> None:
        parsed = score.parse_response("I cannot answer that.")
        self.assertIsNotNone(parsed["error"])
        self.assertFalse(parsed["insufficient"])


class ArmConsistencyTests(unittest.TestCase):
    """The two arms may differ only by the adapter, and the plan path must stay CPU-only."""

    def test_shared_settings_produce_one_arm_difference(self) -> None:
        settings = evaluate.shared_settings(namespace())
        base, adapter = evaluate.make_arms(settings, "/tmp/example-adapter")
        self.assertEqual(evaluate.arm_differences(base, adapter), [])
        self.assertEqual(base["adapter"], None)
        self.assertTrue(adapter["adapter"].endswith("example-adapter"))
        for key in settings:
            self.assertEqual(base[key], adapter[key])

    def test_a_loaded_model_must_expose_the_pinned_floor(self) -> None:
        class FakeModel:
            def __init__(self, modules):
                self._modules = modules

            def modules(self):
                return self._modules

        evaluate.verify_time_step_limit(FakeModel([SimpleNamespace(time_step_limit=(0.0, float("inf")))]))
        with self.assertRaises(ValueError):
            evaluate.verify_time_step_limit(FakeModel([SimpleNamespace(time_step_limit=(0.001, float("inf")))]))
        with self.assertRaises(ValueError):
            evaluate.verify_time_step_limit(FakeModel([SimpleNamespace()]))

    def test_time_step_limit_is_pinned_before_the_load(self) -> None:
        unset = SimpleNamespace(time_step_limit=None)
        evaluate.pin_time_step_limit(unset)
        self.assertEqual(unset.time_step_limit, evaluate.PINNED_TIME_STEP_LIMIT)
        declared = SimpleNamespace(time_step_limit=[0.0, float("inf")])
        evaluate.pin_time_step_limit(declared)
        self.assertEqual(declared.time_step_limit, (0.0, float("inf")))
        with self.assertRaises(ValueError):
            evaluate.pin_time_step_limit(SimpleNamespace(time_step_limit=[0.001, float("inf")]))

    def test_a_changed_backend_is_an_arm_difference(self) -> None:
        settings = evaluate.shared_settings(namespace())
        base, adapter = evaluate.make_arms(settings, "/tmp/example-adapter")
        adapter["attn_implementation"] = "flash_attention_3"
        self.assertEqual(evaluate.arm_differences(base, adapter), ["attn_implementation"])

    def test_plan_cli_needs_no_torch_and_lists_only_the_adapter(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            adapter = Path(directory) / "checkpoint-60"
            adapter.mkdir()
            (adapter / "adapter_config.json").write_text(
                json.dumps({"base_model_name_or_path": evaluate.DEFAULT_MODEL, "peft_type": "LORA"}),
                encoding="utf-8",
            )
            (adapter / "adapter_model.safetensors").write_bytes(b"")
            result = subprocess.run(
                [
                    sys.executable,
                    str(SCRIPT_DIR / "evaluate.py"),
                    "--plan",
                    "--adapter",
                    str(adapter),
                ],
                cwd=SCRIPT_DIR,
                capture_output=True,
                text=True,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            plan = json.loads(result.stdout)
        self.assertEqual(plan["rows"], 192)
        self.assertEqual(plan["arm_differences"], [])
        self.assertEqual(plan["arms"]["base"]["model"], evaluate.DEFAULT_MODEL)
        self.assertEqual(plan["arms"]["base"]["revision"], evaluate.DEFAULT_REVISION)
        self.assertEqual(plan["arms"]["base"]["attn_implementation"], "sdpa")
        self.assertEqual(plan["arms"]["adapter"]["attn_implementation"], "sdpa")
        self.assertEqual(plan["arms"]["base"]["max_length"], evaluate.DEFAULT_MAX_LENGTH)
        self.assertIsNone(plan["arms"]["base"]["adapter"])
        self.assertEqual(plan["adapter_config"]["peft_type"], "LORA")

    def test_plan_rejects_an_adapter_for_another_base(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            adapter = Path(directory)
            (adapter / "adapter_config.json").write_text(
                json.dumps({"base_model_name_or_path": "nvidia/another-model"}),
                encoding="utf-8",
            )
            (adapter / "adapter_model.safetensors").write_bytes(b"")
            result = subprocess.run(
                [
                    sys.executable,
                    str(SCRIPT_DIR / "evaluate.py"),
                    "--plan",
                    "--adapter",
                    str(adapter),
                ],
                cwd=SCRIPT_DIR,
                capture_output=True,
                text=True,
            )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("names base_model_name_or_path", result.stderr)

    def test_adapter_config_is_required(self) -> None:
        with tempfile.TemporaryDirectory() as directory, self.assertRaises(ValueError):
            evaluate.validate_adapter(Path(directory), evaluate.DEFAULT_MODEL)

    def test_adapter_weights_are_required(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            adapter = Path(directory)
            (adapter / "adapter_config.json").write_text(
                json.dumps({"base_model_name_or_path": evaluate.DEFAULT_MODEL}),
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                evaluate.validate_adapter(adapter, evaluate.DEFAULT_MODEL)

    def test_adapter_revision_must_match(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            adapter = Path(directory)
            (adapter / "adapter_config.json").write_text(
                json.dumps(
                    {
                        "base_model_name_or_path": evaluate.DEFAULT_MODEL,
                        "revision": "0000000000000000000000000000000000000000",
                    }
                ),
                encoding="utf-8",
            )
            (adapter / "adapter_model.safetensors").write_bytes(b"")
            with self.assertRaises(ValueError):
                evaluate.validate_adapter(adapter, evaluate.DEFAULT_MODEL, evaluate.DEFAULT_REVISION)


class ComparisonTests(unittest.TestCase):
    """The comparison must separate a value gain from a citation gain."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.rows = corpus.generate_split("test", 48, corpus.DEFAULT_SEED)
        cls.base = score.oracle_predictions(cls.rows)
        cls.adapter = copy.deepcopy(cls.base)
        answerable = [(index, row) for index, row in enumerate(cls.rows) if row["label"]["status"] == "answer"]
        value_index, value_row = answerable[0]
        citation_index, citation_row = answerable[1]
        cls.adapter[value_index]["response"] = (
            f"CITE: {', '.join(value_row['label']['citations'])}\nANSWER: {value_row['label']['answer'] + 1}"
        )
        cls.adapter[citation_index]["response"] = f"CITE: NONE\nANSWER: {citation_row['label']['answer']}"
        for predictions in (cls.base, cls.adapter):
            for prediction in predictions:
                prediction["prompt_sha256"] = "same"
        cls.base_report = score.evaluate(cls.rows, cls.base)
        cls.adapter_report = score.evaluate(cls.rows, cls.adapter)

    def test_value_and_citation_deltas_are_both_visible(self) -> None:
        comparison = evaluate.compare_reports(
            self.base_report,
            self.adapter_report,
            base_predictions=self.base,
            adapter_predictions=self.adapter,
            differences=[],
        )
        self.assertEqual(comparison["metrics"]["base"]["answer_value_accuracy"], 1.0)
        self.assertEqual(comparison["metrics"]["base"]["citation_set_exact"], 1.0)
        self.assertLess(comparison["metrics"]["adapter"]["answer_value_accuracy"], 1.0)
        self.assertLess(comparison["metrics"]["adapter"]["citation_set_exact"], 1.0)
        self.assertLess(comparison["metrics"]["delta"]["answer_value_accuracy"], 0.0)
        self.assertLess(comparison["metrics"]["delta"]["citation_set_exact"], 0.0)
        self.assertEqual(comparison["value_fixes"], 0)
        self.assertEqual(comparison["citation_fixes"], 0)
        self.assertEqual(comparison["base_only_correct"], 2)
        self.assertEqual(comparison["changed_row_count"], 2)

    def test_fixes_are_counted_per_field(self) -> None:
        comparison = evaluate.compare_reports(
            self.adapter_report,
            self.base_report,
            base_predictions=self.adapter,
            adapter_predictions=self.base,
            differences=[],
        )
        self.assertEqual(comparison["value_fixes"], 1)
        self.assertEqual(comparison["citation_fixes"], 1)
        self.assertEqual(comparison["adapter_only_correct"], 2)
        self.assertEqual(comparison["base_only_correct"], 0)

    def test_same_prompts_is_false_when_one_hash_differs(self) -> None:
        changed = copy.deepcopy(self.adapter)
        changed[0]["prompt_sha256"] = "different"
        self.assertFalse(evaluate.same_prompts(self.base, changed))
        self.assertTrue(evaluate.same_prompts(self.base, self.adapter))

    def test_quality_gate_rejects_a_constant_refusal(self) -> None:
        refusal = [{"id": row["id"], "response": "CITE: NONE\nANSWER: INSUFFICIENT"} for row in self.rows]
        report = score.evaluate(self.rows, refusal)
        self.assertFalse(score.quality_gate(report["metrics"])["pass"])
        self.assertTrue(score.quality_gate(self.base_report["metrics"])["pass"])


if __name__ == "__main__":
    unittest.main()
