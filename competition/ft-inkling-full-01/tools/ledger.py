"""Join one training run and two free-call summaries into a card-hour and stop-loss ledger.

The ledger is CPU-only. It refuses a comparison that is not a free-call score, that disagrees on the panel digest,
or that carries an evaluation error, then applies the thresholds frozen in ``preregister.json``.
Exit codes: 0 go, 1 stop, 3 inconclusive.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from build_panel import RECOVERY_VARIANTS
from ft_common import load_prereg

STOP_EXIT = 1
INCONCLUSIVE_EXIT = 3


def _load(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise SystemExit(f"{path} does not hold a JSON object")
    return payload


def _category_counts(summary: Mapping[str, Any]) -> dict[str, int]:
    by_label = summary.get("by_label")
    if not isinstance(by_label, Mapping):
        raise SystemExit("summary carries no by_label mapping")
    labels = {str(label): int(value.get("correct") or 0) for label, value in by_label.items() if isinstance(value, Mapping)}
    return {
        "cross_table_arithmetic": labels.get("answer", 0),
        "unavailable_table": labels.get("refuse", 0),
        "tool_failure_recovery": sum(labels.get(variant, 0) for variant in RECOVERY_VARIANTS),
        "cancelled_session": 0,
    }


def _category_rows(summary: Mapping[str, Any]) -> dict[str, int]:
    by_label = summary.get("by_label")
    if not isinstance(by_label, Mapping):
        raise SystemExit("summary carries no by_label mapping")
    rows = {str(label): int(value.get("rows") or 0) for label, value in by_label.items() if isinstance(value, Mapping)}
    return {
        "cross_table_arithmetic": rows.get("answer", 0),
        "unavailable_table": rows.get("refuse", 0),
        "tool_failure_recovery": sum(rows.get(variant, 0) for variant in RECOVERY_VARIANTS),
        "cancelled_session": 0,
    }


def _number(value: Any, label: str) -> float:
    if not isinstance(value, (int, float)):
        raise SystemExit(f"the comparison has no numeric {label}: {value!r}")
    return float(value)


def evaluate(
    *,
    train_seconds: int,
    base_seconds: int,
    adapter_seconds: int,
    retry_seconds: int,
    base_summary: Mapping[str, Any],
    adapter_summary: Mapping[str, Any],
    report: Mapping[str, Any],
    peak_used_gib: float | None,
    peak_allocated_gib: float | None,
) -> dict[str, Any]:
    prereg = load_prereg()
    stops = prereg["stop_loss"]
    quality = stops["quality"]
    budget = prereg["budget"]
    errors: list[str] = []
    reasons: list[str] = []

    if report.get("metric_scope") != "free-call-tool-loop" or report.get("free_call_score") is not True:
        errors.append("the report is not a free-call tool score")
    if report.get("diagnostic") is not False:
        errors.append("the report is marked diagnostic")
    conditions = report.get("conditions")
    if not isinstance(conditions, Mapping):
        errors.append("the report carries no conditions")
        conditions = {}
    if conditions.get("dataset_sha256") != prereg["panel"]["sha256"]:
        errors.append("the report's dataset digest is not the frozen panel digest")
    if conditions.get("limit") != prereg["evaluation"]["limit"]:
        errors.append("the report's row limit is not the frozen 24")
    if conditions.get("max_new_tokens") != prereg["model"]["max_new_tokens"]:
        errors.append("the report's output cap differs from the pin")
    if conditions.get("max_turns") != prereg["model"]["max_turns"]:
        errors.append("the report's turn cap differs from the pin")
    if conditions.get("max_tool_calls_per_turn") != prereg["model"]["max_tool_calls_per_turn"]:
        errors.append("the report's call cap differs from the pin")
    if conditions.get("max_tool_result_chars") != prereg["model"]["max_tool_result_chars"]:
        errors.append("the report's tool-result cap differs from the pin")
    if conditions.get("model") != prereg["model"]["hub_id"]:
        errors.append("the report's model differs from the pin")
    if conditions.get("revision") != prereg["model"]["revision"]:
        errors.append("the report's revision differs from the pin")
    if conditions.get("template_sha256") != prereg["model"]["chat_template_sha256"]:
        errors.append("the report's chat template differs from the pin")
    if conditions.get("response_template_sha256") != prereg["model"]["response_template_sha256"]:
        errors.append("the report's parser template differs from the pin")

    for side, summary in (("base", base_summary), ("adapter", adapter_summary)):
        if summary.get("metric_scope") != "free-call-tool-loop" or summary.get("free_call_score") is not True:
            errors.append(f"{side} summary is not a free-call score")
        if int(summary.get("error_rows") or 0) > stops["eval_error_rows_over"]:
            errors.append(f"{side} summary carries {summary.get('error_rows')} error rows")
        if summary.get("dataset_sha256") != prereg["panel"]["sha256"]:
            errors.append(f"{side} summary used a different dataset")
        if summary.get("valid_rows") != prereg["evaluation"]["limit"]:
            errors.append(f"{side} summary has {summary.get('valid_rows')} valid rows, not 24")
    if not adapter_summary.get("adapter_sha256"):
        errors.append("the adapter summary carries no adapter digest")

    if train_seconds > budget["max_train_seconds"]:
        errors.append(f"training took {train_seconds} s, over {budget['max_train_seconds']} s")
    if base_seconds > budget["max_eval_seconds_per_side"]:
        errors.append(f"base evaluation took {base_seconds} s, over {budget['max_eval_seconds_per_side']} s")
    if adapter_seconds > budget["max_eval_seconds_per_side"]:
        errors.append(f"adapter evaluation took {adapter_seconds} s, over {budget['max_eval_seconds_per_side']} s")

    minimum_seconds = train_seconds + base_seconds + adapter_seconds
    total_seconds = minimum_seconds + retry_seconds
    minimum_hours = minimum_seconds / 3600.0
    total_hours = total_seconds / 3600.0
    if total_hours > budget["max_total_card_hours"]:
        errors.append(f"the run used {total_hours:.3f} card-hours, over {budget['max_total_card_hours']:.3f}")
    if peak_used_gib is not None and peak_used_gib > stops["nvidia_smi_used_gib_over"]:
        errors.append(f"nvidia-smi peaked at {peak_used_gib:.2f} GiB, over {stops['nvidia_smi_used_gib_over']}")
    if peak_allocated_gib is not None and peak_allocated_gib > stops["training_peak_allocated_gib_over"]:
        errors.append(
            f"the allocator peaked at {peak_allocated_gib:.2f} GiB, over {stops['training_peak_allocated_gib_over']}"
        )

    baseline = report.get("baseline")
    value = report.get("value")
    delta = report.get("delta")
    if not isinstance(baseline, Mapping) or not isinstance(value, Mapping) or not isinstance(delta, Mapping):
        raise SystemExit("the comparison report is missing baseline, value or delta")

    answer_delta = _number(delta.get("answer_accuracy"), "answer accuracy delta")
    objective_delta = _number(delta.get("objective_mean"), "objective mean delta")
    pair_delta = int(_number(delta.get("pair_objective_correct"), "pair objective delta"))
    tool_error_delta = int(_number(delta.get("tool_errors"), "tool error delta"))
    base_categories = _category_counts(base_summary)
    adapter_categories = _category_counts(adapter_summary)
    base_category_rows = _category_rows(base_summary)
    category_losses = {
        category: base_categories[category] - adapter_categories[category] for category in base_categories
    }
    base_refusal = base_categories["unavailable_table"]
    adapter_refusal = adapter_categories["unavailable_table"]
    refusal_delta = adapter_refusal - base_refusal
    dropped_calls = int(adapter_summary.get("dropped_calls") or 0)
    base_cap = int(base_summary.get("hit_output_cap_rows") or 0)
    adapter_cap = int(adapter_summary.get("hit_output_cap_rows") or 0)
    cap_delta = adapter_cap - base_cap

    if answer_delta < quality["answer_accuracy_delta_stop_below"]:
        errors.append(f"answer accuracy fell by {-answer_delta:.3f}")
    if refusal_delta < quality["refusal_correct_delta_stop_below"]:
        errors.append(f"the adapter loses {-refusal_delta} refusal row(s)")
    if objective_delta < quality["objective_mean_delta_stop_below"]:
        errors.append(f"objective mean delta is {objective_delta:.3f}")
    if tool_error_delta > quality["tool_errors_delta_stop_above"]:
        errors.append(f"tool errors rose by {tool_error_delta}")
    if dropped_calls > quality["dropped_calls_total_max"]:
        errors.append(f"the adapter dropped {dropped_calls} call(s)")
    if cap_delta > quality["hit_output_cap_rows_delta_stop_above"]:
        errors.append(f"output-cap rows rose by {cap_delta}")
    for category, loss in category_losses.items():
        if loss > quality["category_correct_row_loss_max"]:
            errors.append(f"category {category} loses {loss} correct row(s)")

    if errors:
        decision = "stop"
        reasons.extend(errors)
    else:
        go = (
            objective_delta >= quality["go_objective_mean_delta_min"]
            and pair_delta >= quality["go_pair_objective_correct_delta_min"]
            and answer_delta >= quality["go_answer_accuracy_delta_min"]
            and all(loss <= quality["category_correct_row_loss_max"] for loss in category_losses.values())
        )
        if go:
            decision = "go"
            reasons.append("objective, pair and answer thresholds met with no category regression")
        elif quality["inconclusive_lower"] <= objective_delta < quality["inconclusive_upper"]:
            decision = "inconclusive"
            reasons.append("objective delta is in the pre-registered inconclusive range")
        else:
            decision = "stop"
            reasons.append("the adapter did not reach the pre-registered go threshold")

    return {
        "schema": 1,
        "task": prereg["task"],
        "decision": decision,
        "reasons": reasons,
        "metrics": {
            "base": {
                "valid_rows": base_summary.get("valid_rows"),
                "error_rows": base_summary.get("error_rows"),
                "answer_accuracy": base_summary.get("answer_accuracy"),
                "objective_mean": base_summary.get("objective_mean"),
                "pair_objective_correct": base_summary.get("pair_objective_correct"),
                "tool_calls": base_summary.get("tool_calls"),
                "tool_errors": base_summary.get("tool_errors"),
                "dropped_calls": base_summary.get("dropped_calls"),
                "hit_output_cap_rows": base_summary.get("hit_output_cap_rows"),
                "categories": base_categories,
                "category_rows": base_category_rows,
            },
            "adapter": {
                "valid_rows": adapter_summary.get("valid_rows"),
                "error_rows": adapter_summary.get("error_rows"),
                "answer_accuracy": adapter_summary.get("answer_accuracy"),
                "objective_mean": adapter_summary.get("objective_mean"),
                "pair_objective_correct": adapter_summary.get("pair_objective_correct"),
                "tool_calls": adapter_summary.get("tool_calls"),
                "tool_errors": adapter_summary.get("tool_errors"),
                "dropped_calls": adapter_summary.get("dropped_calls"),
                "hit_output_cap_rows": adapter_summary.get("hit_output_cap_rows"),
                "categories": adapter_categories,
                "category_rows": _category_rows(adapter_summary),
                "adapter": adapter_summary.get("adapter"),
                "adapter_sha256": adapter_summary.get("adapter_sha256"),
            },
            "delta": {
                "answer_accuracy": answer_delta,
                "objective_mean": objective_delta,
                "pair_objective_correct": pair_delta,
                "tool_errors": tool_error_delta,
                "refusal_correct": refusal_delta,
                "category_correct": category_losses,
                "hit_output_cap_rows": cap_delta,
            },
        },
        "budget": {
            "gpu_count": prereg["budget"]["gpu_count"],
            "gpu_type": prereg["budget"]["gpu_type"],
            "train_seconds": train_seconds,
            "base_eval_seconds": base_seconds,
            "adapter_eval_seconds": adapter_seconds,
            "retry_seconds": retry_seconds,
            "minimum_h200_card_hours": round(minimum_hours, 4),
            "total_h200_card_hours": round(total_hours, 4),
            "max_total_card_hours": prereg["budget"]["max_total_card_hours"],
            "peak_used_gib": peak_used_gib,
            "peak_allocated_gib": peak_allocated_gib,
            "measured_unknown": False,
        },
        "inputs": {
            "dataset_sha256": conditions.get("dataset_sha256"),
            "limit": conditions.get("limit"),
            "model": conditions.get("model"),
            "revision": conditions.get("revision"),
            "adapter_sha256": adapter_summary.get("adapter_sha256"),
        },
    }


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-seconds", type=int, required=True)
    parser.add_argument("--base-seconds", type=int, required=True)
    parser.add_argument("--adapter-seconds", type=int, required=True)
    parser.add_argument("--retry-seconds", type=int, default=0)
    parser.add_argument("--base-summary", type=Path, required=True)
    parser.add_argument("--adapter-summary", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--peak-used-gib", type=float, default=None)
    parser.add_argument("--peak-allocated-gib", type=float, default=None)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)

    ledger = evaluate(
        train_seconds=args.train_seconds,
        base_seconds=args.base_seconds,
        adapter_seconds=args.adapter_seconds,
        retry_seconds=args.retry_seconds,
        base_summary=_load(args.base_summary),
        adapter_summary=_load(args.adapter_summary),
        report=_load(args.report),
        peak_used_gib=args.peak_used_gib,
        peak_allocated_gib=args.peak_allocated_gib,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(ledger, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    sys.stdout.write(json.dumps(ledger, indent=2, sort_keys=True) + "\n")
    if ledger["decision"] == "stop":
        raise SystemExit(STOP_EXIT)
    if ledger["decision"] == "inconclusive":
        raise SystemExit(INCONCLUSIVE_EXIT)


if __name__ == "__main__":
    main()
