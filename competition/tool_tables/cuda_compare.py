"""Base-versus-adapter comparison for the synthetic tool-table task.

The comparison has two modes, and they never share a metric:

- ``--trace free`` starts from the system and user turns, generates each assistant turn, executes the parsed calls
  against the in-process store, and scores the final answer plus the structured trace. This is the only mode that
  reports a free-call score.
- ``--trace gold --allow-gold-diagnostic`` starts from the dataset's gold tool trace and generates only the final
  answer. It is a final-answer diagnostic, never a free-call tool score; the summary omits the sequence and
  objective numbers so they cannot be quoted as one.

The default command prints a plan and loads nothing. ``run`` loads the official transformers path on one CUDA
device, and ``report`` joins the base and adapter summaries.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from tool_tables import grading
from tool_tables.generator import tool_schemas
from tool_tables.local_inference import (
    AssistantTurn,
    Backend,
    InferenceError,
    OfficialBackend,
    ToolCall,
    sha256_file,
)
from tool_tables.mock_tools import ToolStore, render_observation
from tool_tables.pins import (
    CHAT_TEMPLATE_SHA256,
    EVAL_DATASET,
    MAX_NEW_TOKENS,
    MAX_TOOL_CALLS_PER_TURN,
    MAX_TOOL_RESULT_CHARS,
    MAX_TURNS,
    MODEL_ID,
    MODEL_REVISION,
    REASONING_EFFORT,
    RESPONSE_TEMPLATE_SHA256,
    SEED,
)
from tool_tables.tables import tables_for_split

FREE_CALL_SCOPE = "free-call-tool-loop"
GOLD_TRACE_SCOPE = "gold-trace-final-answer-diagnostic"
TRACE_SCOPES = {"free": FREE_CALL_SCOPE, "gold": GOLD_TRACE_SCOPE}
SUMMARY_SCHEMA = 1
DEFAULT_LIMIT = 8
DEFAULT_OUTPUT = Path("/tmp/tool-tables-compare.jsonl")


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def tool_schema_sha256() -> str:
    canonical = json.dumps(tool_schemas(), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def resolve_trace(trace: str, allow_gold_diagnostic: bool) -> tuple[str, bool]:
    """The metric scope and diagnostic flag for a mode, refusing a gold run without its explicit label."""
    scope = TRACE_SCOPES.get(trace)
    if scope is None:
        raise ValueError(f"unknown trace mode {trace!r}; choose free or gold")
    if trace == "gold" and not allow_gold_diagnostic:
        raise ValueError(
            "--trace gold generates only the final answer from the dataset's gold tool trace; pass "
            "--allow-gold-diagnostic to label it as a diagnostic, or use --trace free for a free-call score"
        )
    return scope, trace == "gold"


def _row_parts(row: Mapping[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]], ToolStore, dict, str]:
    messages = row.get("messages")
    if not isinstance(messages, list) or len(messages) < 2:
        raise InferenceError("the row carries no system/user conversation")
    if not all(isinstance(message, Mapping) for message in messages[:2]):
        raise InferenceError("the first two messages are not mappings")
    if messages[0].get("role") != "system" or messages[1].get("role") != "user":
        raise InferenceError("the row does not start with a system turn and a user turn")
    tools = row.get("tools")
    if not isinstance(tools, list) or tools != tool_schemas():
        raise InferenceError("the row's tools do not match the frozen declarations; regenerate the dataset")
    session = row.get("session")
    if not isinstance(session, Mapping):
        raise InferenceError("the row carries no session mapping")
    split, family = session.get("split"), session.get("family")
    if not isinstance(split, str) or not isinstance(family, str):
        raise InferenceError("the session names no split or family")
    active = session.get("active_tables")
    if not isinstance(active, list) or not all(isinstance(name, str) for name in active):
        raise InferenceError("the session's active_tables is not a list of strings")
    try:
        family_tables = tables_for_split(split)[family]
    except KeyError as error:
        raise InferenceError(f"the session names no generated family {family!r} in split {split!r}") from error
    try:
        store = ToolStore(family_tables, active)
    except ValueError as error:
        raise InferenceError(str(error)) from error
    reference = row.get("reference")
    if not isinstance(reference, Mapping):
        raise InferenceError("the row carries no reference mapping")
    if not isinstance(reference.get("required_tables"), list):
        raise InferenceError("the reference names no required_tables")
    answer = row.get("answer")
    if not isinstance(answer, str):
        raise InferenceError("the row's answer is not text")
    return list(messages), tools, store, dict(reference), answer


def _assistant_message(turn: AssistantTurn, calls: Sequence[dict[str, Any]] | None = None) -> dict[str, Any]:
    message: dict[str, Any] = {"role": "assistant", "content": turn.content or ""}
    if turn.reasoning:
        message["reasoning_content"] = turn.reasoning
    if calls is not None:
        message["tool_calls"] = list(calls)
    elif turn.tool_calls:
        message["tool_calls"] = [
            {
                "id": call.id or f"call_{index}",
                "type": "function",
                "function": {"name": call.name, "arguments": call.arguments},
            }
            for index, call in enumerate(turn.tool_calls)
        ]
    return message


def _arguments_are_object(arguments: Any) -> bool:
    return isinstance(arguments, Mapping) and all(isinstance(key, str) for key in arguments)


def _call_text(call: ToolCall) -> str:
    text = json.dumps({"name": call.name, "arguments": call.arguments}, sort_keys=True, default=str)
    return text if len(text) <= 200 else f"{text[:200]}…"


def _invalid_call_note(call: ToolCall) -> str:
    return (
        f"Invalid tool call {call.name!r}: its arguments were {_call_text(call)}; a call must carry a JSON "
        f"object with string keys. The observation below records the refusal."
    )


def _execute_call(store: ToolStore, call: ToolCall) -> tuple[bool, str, str]:
    """Run one parsed call against the episode store; return (ok, observation, error_code)."""
    name = call.name if isinstance(call.name, str) and call.name else str(call.name)
    if not _arguments_are_object(call.arguments):
        message = f"{name}: arguments must be a JSON object with string keys, got {type(call.arguments).__name__}"
        return False, f"Error: {message}", "invalid_arguments"
    outcome = store.call(name, call.arguments)
    observation = render_observation(outcome)
    if len(observation) > MAX_TOOL_RESULT_CHARS:
        raise InferenceError(
            f"tool {name!r} returned {len(observation)} characters, over the fixed {MAX_TOOL_RESULT_CHARS}-character "
            f"boundary; the synthetic tables should stay far below it"
        )
    if outcome.ok:
        return True, observation, ""
    assert outcome.issue is not None
    return False, observation, outcome.issue.code


def _result(
    row: Mapping[str, Any],
    *,
    answer_correct: bool,
    final_answer: str | None,
    sequence_score: float | None,
    objective: float | None,
    turns: int,
    tool_calls: int,
    tool_errors: int,
    error_codes: list[str],
    dropped_calls: int,
    hit_output_cap: bool,
    stopped: str,
    messages: list[dict[str, Any]],
) -> dict[str, Any]:
    reference = row["reference"]
    return {
        "id": row.get("id"),
        "label": reference.get("label"),
        "pair_id": reference.get("pair_id"),
        "expected_answer": row.get("answer"),
        "final_answer": final_answer,
        "answer_correct": answer_correct,
        "sequence_score": sequence_score,
        "objective": objective,
        "turns": turns,
        "tool_calls": tool_calls,
        "tool_errors": tool_errors,
        "error_codes": error_codes,
        "dropped_calls": dropped_calls,
        "hit_output_cap": hit_output_cap,
        "stopped": stopped,
        "messages": messages,
    }


def run_one(
    row: Mapping[str, Any],
    backend: Backend,
    *,
    trace: str,
    max_turns: int = MAX_TURNS,
    max_tool_calls: int = MAX_TOOL_CALLS_PER_TURN,
) -> dict[str, Any]:
    messages, tools, store, reference, expected = _row_parts(row)
    if trace == "gold":
        conversation = list(messages[:-1])
        turn = backend.complete(conversation, tools)
        conversation.append(_assistant_message(turn))
        if turn.tool_calls:
            stopped = "unexpected_tool_call"
        elif turn.content:
            stopped = "final"
        else:
            stopped = "empty_turn"
        final = turn.content
        return _result(
            row,
            answer_correct=grading.answer_score(final, expected) == 1.0,
            final_answer=final,
            sequence_score=None,
            objective=None,
            turns=1,
            tool_calls=len(turn.tool_calls),
            tool_errors=0,
            error_codes=[],
            dropped_calls=0,
            hit_output_cap=turn.hit_output_cap,
            stopped=stopped,
            messages=conversation,
        )

    conversation = list(messages[:2])
    turns = 0
    tool_calls = 0
    tool_errors = 0
    dropped_calls = 0
    error_codes: list[str] = []
    hit_output_cap = False
    stopped = "max_turns"
    for turn_index in range(max_turns):
        turn = backend.complete(conversation, tools)
        turns += 1
        hit_output_cap = hit_output_cap or turn.hit_output_cap
        if turn.tool_calls:
            selected = list(turn.tool_calls[:max_tool_calls])
            dropped_calls += len(turn.tool_calls) - len(selected)
            call_messages: list[dict[str, Any]] = []
            tool_messages: list[dict[str, Any]] = []
            notes: list[str] = []
            for index, call in enumerate(selected):
                call_id = call.id or f"call_{turn_index}_{index}"
                tool_calls += 1
                ok, observation, code = _execute_call(store, call)
                if not ok:
                    tool_errors += 1
                    error_codes.append(code)
                if _arguments_are_object(call.arguments):
                    call_messages.append(
                        {
                            "id": call_id,
                            "type": "function",
                            "function": {"name": call.name, "arguments": call.arguments},
                        }
                    )
                else:
                    notes.append(_invalid_call_note(call))
                tool_messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": call_id,
                        "name": call.name,
                        "content": observation,
                    }
                )
            assistant = _assistant_message(turn, call_messages)
            if notes:
                assistant["content"] = "\n".join([turn.content or "", *notes]).strip()
            conversation.append(assistant)
            conversation.extend(tool_messages)
            continue
        if turn.content:
            conversation.append(_assistant_message(turn))
            stopped = "final"
            break
        stopped = "empty_turn"
        break
    final = grading.final_answer(conversation) if stopped == "final" else None
    sequence = grading.sequence_score(conversation, reference)
    objective = grading.episode_objective(final, expected, conversation, reference)
    return _result(
        row,
        answer_correct=grading.answer_score(final, expected) == 1.0,
        final_answer=final,
        sequence_score=sequence,
        objective=objective,
        turns=turns,
        tool_calls=tool_calls,
        tool_errors=tool_errors,
        error_codes=error_codes,
        dropped_calls=dropped_calls,
        hit_output_cap=hit_output_cap,
        stopped=stopped,
        messages=conversation,
    )


def run_rows(
    rows: Sequence[Mapping[str, Any]],
    backend: Backend,
    *,
    trace: str,
    max_turns: int = MAX_TURNS,
    max_tool_calls: int = MAX_TOOL_CALLS_PER_TURN,
) -> list[dict[str, Any]]:
    """Run each row independently; a row's inference error is recorded, not allowed to hide the others."""
    results = []
    for row in rows:
        try:
            results.append(run_one(row, backend, trace=trace, max_turns=max_turns, max_tool_calls=max_tool_calls))
        except InferenceError as error:
            reference = row.get("reference") if isinstance(row.get("reference"), Mapping) else {}
            results.append(
                {
                    "id": row.get("id"),
                    "label": reference.get("label"),
                    "pair_id": reference.get("pair_id"),
                    "expected_answer": row.get("answer"),
                    "final_answer": None,
                    "answer_correct": False,
                    "sequence_score": None,
                    "objective": None,
                    "turns": 0,
                    "tool_calls": 0,
                    "tool_errors": 0,
                    "error_codes": [],
                    "dropped_calls": 0,
                    "hit_output_cap": False,
                    "stopped": "inference_error",
                    "messages": [],
                    "error": str(error),
                    "error_type": type(error).__name__,
                }
            )
    return results


def summarize(
    results: Sequence[Mapping[str, Any]],
    *,
    metric_scope: str,
    diagnostic: bool,
    provenance: Mapping[str, Any],
    dataset: Path,
    limit: int,
) -> dict[str, Any]:
    valid = [result for result in results if not result.get("error")]
    labels = Counter(result.get("label") or "unknown" for result in valid)
    correct = Counter(result.get("label") or "unknown" for result in valid if result.get("answer_correct"))
    pairs: dict[str, list[Mapping[str, Any]]] = {}
    for result in valid:
        pair_id = result.get("pair_id")
        if isinstance(pair_id, str) and pair_id:
            pairs.setdefault(pair_id, []).append(result)
    complete_pairs = [group for group in pairs.values() if len(group) == 2]
    pair_answer_correct = sum(1 for group in complete_pairs if all(item["answer_correct"] for item in group))
    pair_objective_correct = None
    if not diagnostic:
        pair_objective_correct = sum(
            1 for group in complete_pairs if all(item.get("objective") == 1.0 for item in group)
        )
    stopped = Counter(result.get("stopped") or "unknown" for result in valid)
    error_codes = Counter(code for result in valid for code in result.get("error_codes") or [])
    summary: dict[str, Any] = {
        "schema": SUMMARY_SCHEMA,
        "metric_scope": metric_scope,
        "diagnostic": diagnostic,
        "free_call_score": not diagnostic,
        "model": provenance.get("model"),
        "revision": provenance.get("revision"),
        "side": provenance.get("side"),
        "adapter": provenance.get("adapter"),
        "adapter_sha256": provenance.get("adapter_sha256"),
        "template_sha256": provenance.get("template_sha256"),
        "response_template_sha256": provenance.get("response_template_sha256"),
        "tool_schema_sha256": tool_schema_sha256(),
        "reasoning_effort": REASONING_EFFORT,
        "max_new_tokens": MAX_NEW_TOKENS,
        "max_turns": MAX_TURNS,
        "max_tool_calls_per_turn": MAX_TOOL_CALLS_PER_TURN,
        "max_tool_result_chars": MAX_TOOL_RESULT_CHARS,
        "seed": SEED,
        "dataset": str(dataset),
        "dataset_sha256": sha256_file(dataset),
        "limit": limit,
        "rows": len(results),
        "valid_rows": len(valid),
        "error_rows": len(results) - len(valid),
        "answer_correct": sum(1 for result in valid if result.get("answer_correct")),
        "answer_accuracy": (sum(1 for result in valid if result.get("answer_correct")) / len(valid) if valid else 0.0),
        "by_label": {
            label: {
                "rows": labels[label],
                "correct": correct[label],
            }
            for label in sorted(labels)
        },
        "pairs": len(complete_pairs),
        "pair_answer_correct": pair_answer_correct,
        "tool_calls": sum(int(result.get("tool_calls") or 0) for result in valid),
        "tool_errors": sum(int(result.get("tool_errors") or 0) for result in valid),
        "dropped_calls": sum(int(result.get("dropped_calls") or 0) for result in valid),
        "hit_output_cap_rows": sum(1 for result in valid if result.get("hit_output_cap")),
        "stopped": dict(sorted(stopped.items())),
        "error_codes": dict(sorted(error_codes.items())),
        "errors": [
            {"id": result.get("id"), "type": result.get("error_type"), "message": result.get("error")}
            for result in results
            if result.get("error")
        ],
        "provenance": dict(provenance),
    }
    if not diagnostic:
        summary["sequence_mean"] = (
            sum(float(result.get("sequence_score") or 0.0) for result in valid) / len(valid) if valid else 0.0
        )
        summary["objective_mean"] = (
            sum(float(result.get("objective") or 0.0) for result in valid) / len(valid) if valid else 0.0
        )
        summary["objective_exact"] = sum(1 for result in valid if result.get("objective") == 1.0)
        summary["pair_objective_correct"] = pair_objective_correct
    else:
        summary["note"] = (
            "The tool trace is the dataset's gold trace and only the final answer was generated. This is a "
            "final-answer diagnostic, not a free-call tool score; run --trace free for that."
        )
    return summary


_COMPARABLE_FIELDS = (
    "model",
    "revision",
    "template_sha256",
    "response_template_sha256",
    "tool_schema_sha256",
    "reasoning_effort",
    "max_new_tokens",
    "max_turns",
    "max_tool_calls_per_turn",
    "max_tool_result_chars",
    "dataset_sha256",
    "limit",
)


def compare_summaries(base: Mapping[str, Any], adapter: Mapping[str, Any]) -> dict[str, Any]:
    """Join one base summary and one adapter summary, refusing any mismatch that makes a delta meaningless."""
    if base.get("metric_scope") != adapter.get("metric_scope"):
        raise ValueError(
            f"the summaries use {base.get('metric_scope')!r} and {adapter.get('metric_scope')!r}; a gold-trace "
            f"diagnostic cannot be compared with a free-call score"
        )
    for field in _COMPARABLE_FIELDS:
        if base.get(field) != adapter.get(field):
            raise ValueError(
                f"the summaries disagree on {field}: {base.get(field)!r} vs {adapter.get(field)!r}; run both sides "
                f"with the same pinned model, template, dataset and output cap"
            )
    if base.get("side") != "base":
        raise ValueError(f"the baseline summary is side {base.get('side')!r}, not 'base'")
    if adapter.get("side") != "adapter":
        raise ValueError(f"the adapter summary is side {adapter.get('side')!r}, not 'adapter'")
    diagnostic = bool(base.get("diagnostic"))
    if adapter.get("diagnostic") != diagnostic:
        raise ValueError("one summary is diagnostic and the other is not")
    baseline = {
        "rows": base.get("valid_rows"),
        "answer_accuracy": base.get("answer_accuracy"),
        "by_label": base.get("by_label"),
        "pairs": base.get("pairs"),
        "pair_answer_correct": base.get("pair_answer_correct"),
        "tool_calls": base.get("tool_calls"),
        "tool_errors": base.get("tool_errors"),
    }
    value = {
        "rows": adapter.get("valid_rows"),
        "answer_accuracy": adapter.get("answer_accuracy"),
        "by_label": adapter.get("by_label"),
        "pairs": adapter.get("pairs"),
        "pair_answer_correct": adapter.get("pair_answer_correct"),
        "tool_calls": adapter.get("tool_calls"),
        "tool_errors": adapter.get("tool_errors"),
    }
    report: dict[str, Any] = {
        "schema": SUMMARY_SCHEMA,
        "metric_scope": base.get("metric_scope"),
        "diagnostic": diagnostic,
        "free_call_score": not diagnostic,
        "conditions": {field: base.get(field) for field in _COMPARABLE_FIELDS},
        "baseline": baseline,
        "value": {**value, "adapter": adapter.get("adapter"), "adapter_sha256": adapter.get("adapter_sha256")},
        "delta": {
            "answer_accuracy": float(adapter.get("answer_accuracy") or 0.0)
            - float(base.get("answer_accuracy") or 0.0),
            "pair_answer_correct": int(adapter.get("pair_answer_correct") or 0)
            - int(base.get("pair_answer_correct") or 0),
            "tool_calls": int(adapter.get("tool_calls") or 0) - int(base.get("tool_calls") or 0),
            "tool_errors": int(adapter.get("tool_errors") or 0) - int(base.get("tool_errors") or 0),
        },
    }
    if not diagnostic:
        baseline["sequence_mean"] = base.get("sequence_mean")
        baseline["objective_mean"] = base.get("objective_mean")
        baseline["objective_exact"] = base.get("objective_exact")
        baseline["pair_objective_correct"] = base.get("pair_objective_correct")
        value["sequence_mean"] = adapter.get("sequence_mean")
        value["objective_mean"] = adapter.get("objective_mean")
        value["objective_exact"] = adapter.get("objective_exact")
        value["pair_objective_correct"] = adapter.get("pair_objective_correct")
        report["delta"]["sequence_mean"] = float(adapter.get("sequence_mean") or 0.0) - float(
            base.get("sequence_mean") or 0.0
        )
        report["delta"]["objective_mean"] = float(adapter.get("objective_mean") or 0.0) - float(
            base.get("objective_mean") or 0.0
        )
        report["delta"]["objective_exact"] = int(adapter.get("objective_exact") or 0) - int(
            base.get("objective_exact") or 0
        )
        report["delta"]["pair_objective_correct"] = int(adapter.get("pair_objective_correct") or 0) - int(
            base.get("pair_objective_correct") or 0
        )
    else:
        report["note"] = (
            "Gold tool trace; only the final answer was generated. The report omits sequence and objective numbers "
            "because this is not a free-call tool score."
        )
    return report


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _summary_path(output: Path, summary: Path | None) -> Path:
    return summary if summary is not None else output.with_suffix(".summary.json")


def _plan(args: argparse.Namespace) -> dict[str, Any]:
    scope, diagnostic = resolve_trace(args.trace, args.allow_gold_diagnostic)
    rows = load_jsonl(args.dataset)
    if args.limit > len(rows):
        raise ValueError(f"--limit {args.limit} exceeds the {len(rows)} rows in {args.dataset}")
    return {
        "schema": SUMMARY_SCHEMA,
        "model": MODEL_ID,
        "revision": MODEL_REVISION,
        "template_sha256": CHAT_TEMPLATE_SHA256,
        "response_template_sha256": RESPONSE_TEMPLATE_SHA256,
        "reasoning_effort": REASONING_EFFORT,
        "max_new_tokens": MAX_NEW_TOKENS,
        "max_turns": MAX_TURNS,
        "max_tool_calls_per_turn": MAX_TOOL_CALLS_PER_TURN,
        "max_tool_result_chars": MAX_TOOL_RESULT_CHARS,
        "seed": SEED,
        "dataset": str(args.dataset),
        "dataset_sha256": sha256_file(args.dataset),
        "tool_schema_sha256": tool_schema_sha256(),
        "limit": args.limit,
        "trace": args.trace,
        "metric_scope": scope,
        "diagnostic": diagnostic,
        "adapter": str(args.adapter) if args.adapter else None,
        "gpus": 1,
        "loads_model": False,
        "train_command": "python3 scripts/training/sft.py competition/tool_tables/sft_smoke.yaml",
        "compare_commands": {
            "base": (
                f"PYTHONPATH=competition python3 competition/tool_tables/cuda_compare.py run --trace {args.trace} "
                f"--limit {args.limit} --output /tmp/tool-tables-base.jsonl"
                + (" --allow-gold-diagnostic" if args.trace == "gold" else "")
            ),
            "adapter": (
                f"PYTHONPATH=competition python3 competition/tool_tables/cuda_compare.py run --trace {args.trace} "
                f"--limit {args.limit} --adapter <checkpoint> --output /tmp/tool-tables-adapter.jsonl"
                + (" --allow-gold-diagnostic" if args.trace == "gold" else "")
            ),
            "report": (
                "PYTHONPATH=competition python3 competition/tool_tables/cuda_compare.py report "
                "--base-summary /tmp/tool-tables-base.summary.json "
                "--adapter-summary /tmp/tool-tables-adapter.summary.json"
            ),
        },
    }


def _run(args: argparse.Namespace) -> dict[str, Any]:
    scope, diagnostic = resolve_trace(args.trace, args.allow_gold_diagnostic)
    rows = load_jsonl(args.dataset)
    if args.limit > len(rows):
        raise ValueError(f"--limit {args.limit} exceeds the {len(rows)} rows in {args.dataset}")
    selected = rows[: args.limit]
    if not selected:
        raise ValueError(f"{args.dataset} has no rows")
    backend = OfficialBackend(
        args.adapter,
        device=args.device,
        local_files_only=args.local_files_only,
    )
    try:
        results = run_rows(selected, backend, trace=args.trace)
        summary = summarize(
            results,
            metric_scope=scope,
            diagnostic=diagnostic,
            provenance=backend.provenance(),
            dataset=args.dataset,
            limit=args.limit,
        )
    finally:
        backend.close()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as sink:
        for result in results:
            recorded = {key: value for key, value in result.items() if key != "messages"}
            sink.write(json.dumps(recorded, sort_keys=True, default=str) + "\n")
    _write_json(_summary_path(args.output, args.summary), summary)
    if args.save_trajectories:
        trajectory_path = args.output.with_suffix(".trajectories.jsonl")
        with trajectory_path.open("w", encoding="utf-8") as sink:
            for result in results:
                sink.write(
                    json.dumps(
                        {"id": result.get("id"), "trace": args.trace, "messages": result.get("messages")},
                        sort_keys=True,
                        default=str,
                    )
                    + "\n"
                )
    return summary


def _report(args: argparse.Namespace) -> dict[str, Any]:
    base = json.loads(args.base_summary.read_text(encoding="utf-8"))
    adapter = json.loads(args.adapter_summary.read_text(encoding="utf-8"))
    report = compare_summaries(base, adapter)
    if args.output is not None:
        _write_json(args.output, report)
    return report


def _add_common(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--dataset", type=Path, default=EVAL_DATASET)
    parser.add_argument("--limit", type=int, default=DEFAULT_LIMIT)
    parser.add_argument("--trace", choices=sorted(TRACE_SCOPES), default="free")
    parser.add_argument("--allow-gold-diagnostic", action="store_true")
    parser.add_argument("--adapter", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--summary", type=Path, default=None)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    plan = subparsers.add_parser("plan", help="print the pinned comparison plan and load nothing")
    _add_common(plan)

    run = subparsers.add_parser("run", help="load the official path on one CUDA device and run the rows")
    _add_common(run)
    run.add_argument("--device", default="cuda:0")
    run.add_argument("--local-files-only", action="store_true")
    run.add_argument("--save-trajectories", action="store_true")

    report = subparsers.add_parser("report", help="join one base summary and one adapter summary")
    report.add_argument("--base-summary", type=Path, required=True)
    report.add_argument("--adapter-summary", type=Path, required=True)
    report.add_argument("--output", type=Path, default=None)
    return parser


def _compatible_argv(argv: list[str]) -> list[str]:
    if not argv:
        return ["plan"]
    if argv[0] in {"plan", "run", "report"}:
        return argv
    if "--run" in argv:
        return ["run", *[argument for argument in argv if argument != "--run"]]
    return ["plan", *argv]


def main(argv: Sequence[str] | None = None) -> None:
    arguments = _compatible_argv(list(sys.argv[1:] if argv is None else argv))
    parser = _build_parser()
    args = parser.parse_args(arguments)
    if getattr(args, "limit", DEFAULT_LIMIT) < 1:
        parser.error("--limit must be positive")
    try:
        if args.command == "plan":
            payload = _plan(args)
        elif args.command == "run":
            payload = _run(args)
        else:
            payload = _report(args)
    except (InferenceError, ValueError) as error:
        parser.error(str(error))
    sys.stdout.write(json.dumps(payload, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
