"""CPU fixtures for the pinned comparison: config pins, official token normalization, the loop and the report."""

from __future__ import annotations

import copy
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import yaml

from . import cuda_compare
from .generator import build_rows
from .local_inference import (
    AssistantTurn,
    InferenceError,
    ToolCall,
    adapter_digest,
    assistant_turn_from_parsed,
    normalize_tool_arguments,
)
from .pins import (
    CHAT_TEMPLATE_SHA256,
    EVAL_DATASET,
    MAX_NEW_TOKENS,
    MAX_SEQUENCE_TOKENS,
    MAX_TOOL_CALLS_PER_TURN,
    MAX_TOOL_RESULT_CHARS,
    MAX_TURNS,
    MODEL_ID,
    MODEL_REVISION,
    REASONING_EFFORT,
    RESPONSE_TEMPLATE_SHA256,
    SFT_CONFIG,
    SFT_SMOKE_CONFIG,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


class PinsTests(unittest.TestCase):
    def test_the_two_training_configs_pin_the_same_checkpoint(self) -> None:
        for path in (SFT_CONFIG, SFT_SMOKE_CONFIG):
            config = yaml.safe_load(path.read_text(encoding="utf-8"))
            self.assertEqual(config["model_name_or_path"], MODEL_ID, path.name)
            self.assertEqual(config["model_revision"], MODEL_REVISION, path.name)
            self.assertEqual(config["assistant_message_template"], "<|message_model|>", path.name)
            self.assertEqual(config["tools_field"], "tools", path.name)
            self.assertEqual(config["max_length"], MAX_SEQUENCE_TOKENS, path.name)
            self.assertTrue((REPO_ROOT / config["dataset"]).is_file(), path.name)

    def test_the_smoke_saves_the_checkpoint_the_script_compares(self) -> None:
        smoke = yaml.safe_load(SFT_SMOKE_CONFIG.read_text(encoding="utf-8"))
        self.assertEqual(smoke["max_steps"], 2)
        self.assertEqual(smoke["save_steps"], 2)
        self.assertEqual(smoke["save_strategy"], "steps")
        self.assertEqual(smoke["output_dir"], "checkpoints/tool-tables-inkling2-smoke")
        full = yaml.safe_load(SFT_CONFIG.read_text(encoding="utf-8"))
        self.assertEqual(full["save_steps"], 30)
        self.assertEqual(full["model_revision"], MODEL_REVISION)

    def test_the_template_and_parser_digests_are_pinned(self) -> None:
        self.assertEqual(len(CHAT_TEMPLATE_SHA256), 64)
        self.assertEqual(len(RESPONSE_TEMPLATE_SHA256), 64)
        self.assertEqual(MAX_NEW_TOKENS, 1024)
        self.assertEqual(MAX_TURNS, 6)
        self.assertEqual(MAX_TOOL_CALLS_PER_TURN, 3)
        self.assertEqual(MAX_TOOL_RESULT_CHARS, 8192)
        self.assertEqual(REASONING_EFFORT, "low")

    def test_the_tool_shape_digest_is_stable(self) -> None:
        self.assertEqual(
            cuda_compare.tool_schema_sha256(), "8964d2176d65b738ed6e437175e1f915c7be237ced7eecf35dd8d2067be7375a"
        )


class NormalizationTests(unittest.TestCase):
    def _answer_row(self) -> dict:
        return next(
            row for row in build_rows("dev", pairs=1, recoveries=0, seed=1) if row["reference"]["label"] == "answer"
        )

    def test_wire_form_arguments_become_mappings_without_changing_the_input(self) -> None:
        row = self._answer_row()
        assistant = next(message for message in row["messages"] if message.get("tool_calls"))
        original = assistant["tool_calls"][0]["function"]["arguments"]
        self.assertIsInstance(original, str)
        normalized = normalize_tool_arguments([assistant])
        self.assertEqual(normalized[0]["tool_calls"][0]["function"]["arguments"], json.loads(original))
        self.assertIsInstance(assistant["tool_calls"][0]["function"]["arguments"], str)

    def test_non_object_arguments_are_refused_at_render_time(self) -> None:
        message = {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"type": "function", "function": {"name": "sum_values", "arguments": "[]"}}],
        }
        with self.assertRaises(InferenceError):
            normalize_tool_arguments([message])
        broken = {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"type": "function", "function": {"name": "sum_values", "arguments": "{"}}],
        }
        with self.assertRaises(InferenceError):
            normalize_tool_arguments([broken])

    def test_parsed_tool_calls_keep_a_malformed_argument_string_visible(self) -> None:
        parsed = {
            "role": "assistant",
            "tool_calls": [{"type": "function", "function": {"name": "sum_values", "arguments": "{"}}],
        }
        turn = assistant_turn_from_parsed(parsed, "raw", False)
        self.assertEqual(turn.tool_calls[0].name, "sum_values")
        self.assertEqual(turn.tool_calls[0].arguments, "{")

    def test_parsed_turn_reads_content_reasoning_and_valid_calls(self) -> None:
        parsed = {
            "content": "49",
            "reasoning_content": "thinking",
            "tool_calls": [
                {
                    "type": "function",
                    "function": {"name": "sum_values", "arguments": '{"table": "bakery_tickets"}'},
                }
            ],
        }
        turn = assistant_turn_from_parsed(parsed, "raw", False)
        self.assertEqual(turn.content, "49")
        self.assertEqual(turn.reasoning, "thinking")
        self.assertEqual(turn.tool_calls[0].arguments, {"table": "bakery_tickets"})

    def test_a_parsed_call_without_a_name_is_refused(self) -> None:
        parsed = {"tool_calls": [{"type": "function", "function": {"arguments": {}}}]}
        with self.assertRaises(InferenceError):
            assistant_turn_from_parsed(parsed, "raw", False)

    def test_adapter_digest_names_the_files_it_hashes(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            with self.assertRaises(InferenceError):
                adapter_digest(path)
            (path / "adapter_config.json").write_text("{}", encoding="utf-8")
            (path / "adapter_model.safetensors").write_bytes(b"x")
            digest = adapter_digest(path)
            self.assertEqual(len(digest), 64)


class ScriptedBackend:
    template_sha256 = CHAT_TEMPLATE_SHA256

    def __init__(self, turns: list[AssistantTurn], *, side: str = "base") -> None:
        self.turns = list(turns)
        self.side = side
        self.calls = 0

    def complete(self, messages, tools) -> AssistantTurn:
        if self.calls >= len(self.turns):
            raise InferenceError("scripted backend ran out of turns")
        turn = self.turns[self.calls]
        self.calls += 1
        return turn

    def provenance(self) -> dict:
        return {
            "model": MODEL_ID,
            "revision": MODEL_REVISION,
            "side": self.side,
            "adapter": None,
            "adapter_sha256": None,
            "template_sha256": CHAT_TEMPLATE_SHA256,
            "response_template_sha256": RESPONSE_TEMPLATE_SHA256,
            "tool_schema_sha256": cuda_compare.tool_schema_sha256(),
            "reasoning_effort": REASONING_EFFORT,
            "max_new_tokens": MAX_NEW_TOKENS,
            "device": "cpu",
            "dtype": "scripted",
        }

    def close(self) -> None:
        return None


def _turn(content: str | None = None, calls: list[ToolCall] | None = None, *, cap: bool = False) -> AssistantTurn:
    return AssistantTurn(content, None, tuple(calls or ()), "", cap)


def _answer_row(seed: int = 1) -> dict:
    return next(
        row for row in build_rows("dev", pairs=1, recoveries=0, seed=seed) if row["reference"]["label"] == "answer"
    )


def _sum_call(row: dict, table: str, call_id: str) -> ToolCall:
    reference = row["reference"]
    return ToolCall(
        "sum_values",
        {
            "table": table,
            "value_column": reference["value_column"],
            "key_column": reference["key_column"],
            "key_value": reference["key"],
        },
        call_id,
    )


def _reference_turns(row: dict) -> list[AssistantTurn]:
    first, second = row["reference"]["required_tables"]
    return [
        _turn(calls=[ToolCall("list_active_tables", {}, "c0")]),
        _turn(calls=[_sum_call(row, first, "c1")]),
        _turn(calls=[_sum_call(row, second, "c2")]),
        _turn(content=row["answer"]),
    ]


class LoopTests(unittest.TestCase):
    def test_a_reference_free_loop_scores_one(self) -> None:
        row = _answer_row()
        backend = ScriptedBackend(_reference_turns(row))
        result = cuda_compare.run_rows([row], backend, trace="free")[0]
        self.assertEqual(result["objective"], 1.0)
        self.assertEqual(result["sequence_score"], 1.0)
        self.assertTrue(result["answer_correct"])
        self.assertEqual(result["stopped"], "final")
        self.assertEqual(result["tool_errors"], 0)

    def test_max_turns_is_a_boundary_not_a_crash(self) -> None:
        row = _answer_row()
        backend = ScriptedBackend([_turn(calls=[ToolCall("list_active_tables", {}, "c0")])] * MAX_TURNS)
        result = cuda_compare.run_rows([row], backend, trace="free")[0]
        self.assertEqual(result["stopped"], "max_turns")
        self.assertFalse(result["answer_correct"])
        self.assertIsNone(result["final_answer"])
        self.assertEqual(result["turns"], MAX_TURNS)

    def test_invalid_arguments_become_a_tool_error_and_the_loop_continues(self) -> None:
        row = _answer_row()
        backend = ScriptedBackend(
            [
                _turn(calls=[ToolCall("list_active_tables", {}, "c0")]),
                _turn(calls=[ToolCall("sum_values", "{", "c1")]),
                _turn(content=row["answer"]),
            ]
        )
        result = cuda_compare.run_rows([row], backend, trace="free")[0]
        self.assertEqual(result["tool_errors"], 1)
        self.assertEqual(result["error_codes"], ["invalid_arguments"])
        self.assertTrue(result["answer_correct"])
        self.assertEqual(result["objective"], 0.75)
        self.assertTrue(result["messages"][-2]["content"].startswith("Error: "))

    def test_an_output_cap_is_recorded(self) -> None:
        row = _answer_row()
        backend = ScriptedBackend([_turn(cap=True)])
        result = cuda_compare.run_rows([row], backend, trace="free")[0]
        self.assertTrue(result["hit_output_cap"])
        self.assertEqual(result["stopped"], "empty_turn")

    def test_a_row_inference_error_does_not_hide_the_other_rows(self) -> None:
        row = _answer_row()
        backend = ScriptedBackend([])
        results = cuda_compare.run_rows([row], backend, trace="free")
        self.assertEqual(results[0]["stopped"], "inference_error")
        self.assertIn("ran out of turns", results[0]["error"])

    def test_gold_trace_is_labelled_and_omits_sequence_and_objective(self) -> None:
        row = _answer_row()
        backend = ScriptedBackend([_turn(content=row["answer"])])
        results = cuda_compare.run_rows([row], backend, trace="gold")
        self.assertIsNone(results[0]["sequence_score"])
        self.assertIsNone(results[0]["objective"])
        summary = cuda_compare.summarize(
            results,
            metric_scope=cuda_compare.GOLD_TRACE_SCOPE,
            diagnostic=True,
            provenance=backend.provenance(),
            dataset=EVAL_DATASET,
            limit=1,
        )
        self.assertTrue(summary["diagnostic"])
        self.assertFalse(summary["free_call_score"])
        self.assertNotIn("sequence_mean", summary)
        self.assertNotIn("objective_mean", summary)
        self.assertEqual(summary["answer_accuracy"], 1.0)

    def test_gold_requires_the_explicit_diagnostic_flag(self) -> None:
        with self.assertRaises(ValueError):
            cuda_compare.resolve_trace("gold", False)
        self.assertEqual(cuda_compare.resolve_trace("gold", True), (cuda_compare.GOLD_TRACE_SCOPE, True))
        self.assertEqual(cuda_compare.resolve_trace("free", False), (cuda_compare.FREE_CALL_SCOPE, False))

    def test_summary_counts_the_pair_and_the_sequence(self) -> None:
        row = _answer_row()
        results = []
        for item in [row, copy.deepcopy(row)]:
            backend = ScriptedBackend(_reference_turns(item))
            results.extend(cuda_compare.run_rows([item], backend, trace="free"))
        summary = cuda_compare.summarize(
            results,
            metric_scope=cuda_compare.FREE_CALL_SCOPE,
            diagnostic=False,
            provenance=backend.provenance(),
            dataset=EVAL_DATASET,
            limit=2,
        )
        self.assertEqual(summary["answer_accuracy"], 1.0)
        self.assertEqual(summary["sequence_mean"], 1.0)
        self.assertEqual(summary["objective_mean"], 1.0)
        self.assertEqual(summary["objective_exact"], 2)
        self.assertEqual(summary["pairs"], 1)
        self.assertEqual(summary["pair_answer_correct"], 1)
        self.assertEqual(summary["pair_objective_correct"], 1)

    def test_plan_loads_no_model(self) -> None:
        args = SimpleNamespace(
            dataset=EVAL_DATASET,
            limit=2,
            trace="free",
            allow_gold_diagnostic=False,
            adapter=None,
            output=Path("/tmp/plan.jsonl"),
            summary=None,
        )
        plan = cuda_compare._plan(args)
        self.assertFalse(plan["loads_model"])
        self.assertEqual(plan["revision"], MODEL_REVISION)
        self.assertEqual(plan["template_sha256"], CHAT_TEMPLATE_SHA256)
        self.assertEqual(plan["response_template_sha256"], RESPONSE_TEMPLATE_SHA256)
        self.assertEqual(plan["tool_schema_sha256"], cuda_compare.tool_schema_sha256())


class ReportTests(unittest.TestCase):
    def _summary(self, *, side: str, answer_accuracy: float, sequence_mean: float) -> dict:
        return {
            "schema": 1,
            "metric_scope": cuda_compare.FREE_CALL_SCOPE,
            "diagnostic": False,
            "free_call_score": True,
            "model": MODEL_ID,
            "revision": MODEL_REVISION,
            "side": side,
            "adapter": None if side == "base" else "checkpoint-2",
            "adapter_sha256": None if side == "base" else "a" * 64,
            "template_sha256": CHAT_TEMPLATE_SHA256,
            "response_template_sha256": RESPONSE_TEMPLATE_SHA256,
            "tool_schema_sha256": cuda_compare.tool_schema_sha256(),
            "reasoning_effort": REASONING_EFFORT,
            "max_new_tokens": MAX_NEW_TOKENS,
            "max_turns": MAX_TURNS,
            "max_tool_calls_per_turn": MAX_TOOL_CALLS_PER_TURN,
            "max_tool_result_chars": MAX_TOOL_RESULT_CHARS,
            "dataset_sha256": "d" * 64,
            "limit": 1,
            "valid_rows": 1,
            "answer_accuracy": answer_accuracy,
            "by_label": {"answer": {"rows": 1, "correct": int(answer_accuracy)}},
            "pairs": 1,
            "pair_answer_correct": int(answer_accuracy),
            "tool_calls": 1,
            "tool_errors": 0,
            "sequence_mean": sequence_mean,
            "objective_mean": sequence_mean,
            "objective_exact": int(sequence_mean),
            "pair_objective_correct": int(sequence_mean),
        }

    def test_report_reports_the_delta(self) -> None:
        base = self._summary(side="base", answer_accuracy=0.0, sequence_mean=0.0)
        adapter = self._summary(side="adapter", answer_accuracy=1.0, sequence_mean=1.0)
        report = cuda_compare.compare_summaries(base, adapter)
        self.assertEqual(report["delta"]["answer_accuracy"], 1.0)
        self.assertEqual(report["delta"]["objective_mean"], 1.0)
        self.assertTrue(report["free_call_score"])

    def test_report_refuses_a_gold_summary_beside_a_free_summary(self) -> None:
        base = self._summary(side="base", answer_accuracy=1.0, sequence_mean=1.0)
        adapter = self._summary(side="adapter", answer_accuracy=1.0, sequence_mean=1.0)
        adapter["metric_scope"] = cuda_compare.GOLD_TRACE_SCOPE
        with self.assertRaises(ValueError):
            cuda_compare.compare_summaries(base, adapter)

    def test_report_refuses_mismatched_conditions(self) -> None:
        base = self._summary(side="base", answer_accuracy=1.0, sequence_mean=1.0)
        adapter = self._summary(side="adapter", answer_accuracy=1.0, sequence_mean=1.0)
        adapter["dataset_sha256"] = "e" * 64
        with self.assertRaises(ValueError):
            cuda_compare.compare_summaries(base, adapter)

    def test_report_refuses_the_wrong_sides(self) -> None:
        base = self._summary(side="adapter", answer_accuracy=1.0, sequence_mean=1.0)
        adapter = self._summary(side="base", answer_accuracy=1.0, sequence_mean=1.0)
        with self.assertRaises(ValueError):
            cuda_compare.compare_summaries(base, adapter)


if __name__ == "__main__":
    unittest.main()
