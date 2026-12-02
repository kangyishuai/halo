"""CPU fixtures for the ledger's go, stop and inconclusive decisions.

The summaries here are synthetic. They exercise the threshold arithmetic; they are not model scores.
"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from typing import Any

import peak_from_log
from build_panel import RECOVERY_VARIANTS
from ft_common import load_prereg
from ledger import evaluate


def _summary(
    side: str,
    *,
    answer_correct: int,
    refuse_correct: int,
    recovery_correct: int,
    objective: float,
    pairs: int,
    errors: int = 0,
    tool_errors: int = 0,
    dropped: int = 0,
    cap: int = 0,
) -> dict[str, Any]:
    by_label: dict[str, dict[str, int]] = {
        "answer": {"rows": 8, "correct": answer_correct},
        "refuse": {"rows": 8, "correct": refuse_correct},
    }
    remaining = recovery_correct
    for variant in RECOVERY_VARIANTS:
        rows = 2 if variant == "limit_zero" else 1
        correct = min(rows, remaining)
        remaining -= correct
        by_label[variant] = {"rows": rows, "correct": correct}
    total_correct = answer_correct + refuse_correct + recovery_correct
    return {
        "metric_scope": "free-call-tool-loop",
        "free_call_score": True,
        "diagnostic": False,
        "side": side,
        "valid_rows": 24,
        "error_rows": errors,
        "answer_accuracy": total_correct / 24,
        "objective_mean": objective,
        "pair_objective_correct": pairs,
        "by_label": by_label,
        "tool_calls": 40,
        "tool_errors": tool_errors,
        "dropped_calls": dropped,
        "hit_output_cap_rows": cap,
        "dataset_sha256": load_prereg()["panel"]["sha256"],
        "adapter_sha256": "a" * 64 if side == "adapter" else None,
        "adapter": "/tmp/adapter" if side == "adapter" else None,
    }


def _report(base: dict[str, Any], adapter: dict[str, Any]) -> dict[str, Any]:
    prereg = load_prereg()
    return {
        "metric_scope": "free-call-tool-loop",
        "free_call_score": True,
        "diagnostic": False,
        "conditions": {
            "model": prereg["model"]["hub_id"],
            "revision": prereg["model"]["revision"],
            "template_sha256": prereg["model"]["chat_template_sha256"],
            "response_template_sha256": prereg["model"]["response_template_sha256"],
            "dataset_sha256": prereg["panel"]["sha256"],
            "limit": 24,
            "max_new_tokens": prereg["model"]["max_new_tokens"],
            "max_turns": prereg["model"]["max_turns"],
            "max_tool_calls_per_turn": prereg["model"]["max_tool_calls_per_turn"],
            "max_tool_result_chars": prereg["model"]["max_tool_result_chars"],
            "seed": 42,
        },
        "baseline": {
            "answer_accuracy": base["answer_accuracy"],
            "objective_mean": base["objective_mean"],
            "pair_objective_correct": base["pair_objective_correct"],
            "tool_errors": base["tool_errors"],
        },
        "value": {
            "answer_accuracy": adapter["answer_accuracy"],
            "objective_mean": adapter["objective_mean"],
            "pair_objective_correct": adapter["pair_objective_correct"],
            "tool_errors": adapter["tool_errors"],
        },
        "delta": {
            "answer_accuracy": adapter["answer_accuracy"] - base["answer_accuracy"],
            "objective_mean": adapter["objective_mean"] - base["objective_mean"],
            "pair_objective_correct": adapter["pair_objective_correct"] - base["pair_objective_correct"],
            "tool_errors": adapter["tool_errors"] - base["tool_errors"],
        },
    }


def _run(base: dict[str, Any], adapter: dict[str, Any], **budget: int) -> dict[str, Any]:
    return evaluate(
        train_seconds=budget.get("train_seconds", 1200),
        base_seconds=budget.get("base_seconds", 600),
        adapter_seconds=budget.get("adapter_seconds", 600),
        retry_seconds=budget.get("retry_seconds", 0),
        base_summary=base,
        adapter_summary=adapter,
        report=_report(base, adapter),
        peak_used_gib=budget.get("peak_used_gib"),
        peak_allocated_gib=budget.get("peak_allocated_gib"),
    )


class LedgerTests(unittest.TestCase):
    def test_a_clear_gain_goes(self) -> None:
        base = _summary("base", answer_correct=5, refuse_correct=8, recovery_correct=6, objective=0.55, pairs=4)
        adapter = _summary("adapter", answer_correct=6, refuse_correct=8, recovery_correct=7, objective=0.70, pairs=6)
        ledger = _run(base, adapter)
        self.assertEqual(ledger["decision"], "go")
        self.assertAlmostEqual(ledger["budget"]["minimum_h200_card_hours"], 2400 / 3600, places=3)

    def test_a_refusal_regression_stops(self) -> None:
        base = _summary("base", answer_correct=5, refuse_correct=8, recovery_correct=6, objective=0.55, pairs=4)
        adapter = _summary("adapter", answer_correct=6, refuse_correct=7, recovery_correct=7, objective=0.70, pairs=6)
        ledger = _run(base, adapter)
        self.assertEqual(ledger["decision"], "stop")
        self.assertTrue(any("refusal" in reason for reason in ledger["reasons"]))

    def test_a_small_gain_is_inconclusive(self) -> None:
        base = _summary("base", answer_correct=5, refuse_correct=8, recovery_correct=6, objective=0.55, pairs=4)
        adapter = _summary("adapter", answer_correct=5, refuse_correct=8, recovery_correct=7, objective=0.60, pairs=4)
        ledger = _run(base, adapter)
        self.assertEqual(ledger["decision"], "inconclusive")

    def test_an_evaluation_error_stops(self) -> None:
        base = _summary("base", answer_correct=5, refuse_correct=8, recovery_correct=6, objective=0.55, pairs=4)
        adapter = _summary(
            "adapter", answer_correct=6, refuse_correct=8, recovery_correct=7, objective=0.70, pairs=6, errors=1
        )
        ledger = _run(base, adapter)
        self.assertEqual(ledger["decision"], "stop")

    def test_a_budget_overrun_stops(self) -> None:
        base = _summary("base", answer_correct=5, refuse_correct=8, recovery_correct=6, objective=0.55, pairs=4)
        adapter = _summary("adapter", answer_correct=6, refuse_correct=8, recovery_correct=7, objective=0.70, pairs=6)
        ledger = _run(base, adapter, train_seconds=3000)
        self.assertEqual(ledger["decision"], "stop")

    def test_a_peak_overrun_stops(self) -> None:
        base = _summary("base", answer_correct=5, refuse_correct=8, recovery_correct=6, objective=0.55, pairs=4)
        adapter = _summary("adapter", answer_correct=6, refuse_correct=8, recovery_correct=7, objective=0.70, pairs=6)
        ledger = _run(base, adapter, peak_allocated_gib=121.0)
        self.assertEqual(ledger["decision"], "stop")


class PeakLogTests(unittest.TestCase):
    def test_the_reader_takes_the_maximum(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            log = root / "run.log"
            output = root / "peak.txt"
            log.write_text("{'loss': 1.2, 'training_peak_allocated_gb': 67.25}\n{'training_peak_allocated_gb': 68.5}\n")
            peak_from_log.main(["--log", str(log), "--output", str(output)])
            self.assertEqual(output.read_text().strip(), "68.500")

    def test_a_nonfinite_loss_refuses(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            log = root / "run.log"
            output = root / "peak.txt"
            log.write_text("{'loss': nan, 'training_peak_allocated_gb': 67.25}\n")
            with self.assertRaises(SystemExit):
                peak_from_log.main(["--log", str(log), "--output", str(output)])


if __name__ == "__main__":
    unittest.main()
