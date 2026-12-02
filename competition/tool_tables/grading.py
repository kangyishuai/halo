"""Protocol-independent scoring for the tool-table task.

The final answer is exact: one integer or ``NOT_IN_SCOPE``. The sequence score asks whether the trace inspected
the active scope and queried both required tables, without touching a table outside the scope. Both are kept
separate so SFT, the environment grade and the CUDA comparison report the same two facts.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from typing import Any

REFUSAL = "NOT_IN_SCOPE"


def as_reference(value: Any) -> dict[str, Any]:
    """Accept the JSON text a Halo context field carries or an already-decoded mapping."""
    if isinstance(value, str):
        parsed = json.loads(value)
        if not isinstance(parsed, dict):
            raise ValueError("reference must decode to a JSON object")
        return parsed
    if isinstance(value, Mapping):
        return dict(value)
    raise ValueError("reference must be a mapping or JSON text")


def message_dicts(messages: Sequence[Any]) -> list[dict[str, Any]]:
    """Normalize Halo messages and plain OpenAI messages to dicts without thinking fields."""
    normalized = []
    for message in messages:
        if isinstance(message, Mapping):
            normalized.append(dict(message))
        elif hasattr(message, "to_dict"):
            normalized.append(message.to_dict())
        else:
            raise TypeError(f"message {message!r} is not a mapping or a Halo message")
    return normalized


def final_answer(messages: Sequence[Any]) -> str | None:
    """The last assistant turn's text, or ``None`` before one exists."""
    for message in reversed(message_dicts(messages)):
        if message.get("role") == "assistant" and not message.get("tool_calls"):
            content = message.get("content")
            return content.strip() if isinstance(content, str) else None
    return None


def answer_score(answer: str | None, expected: Any) -> float:
    """1.0 for the exact final answer, else 0.0; a null expected answer carries no signal and scores 0."""
    if expected is None or answer is None:
        return 0.0
    return 1.0 if answer.strip() == str(expected).strip() else 0.0


def _calls(messages: Sequence[Any]) -> list[tuple[str, dict[str, Any]]]:
    calls = []
    for message in message_dicts(messages):
        for call in message.get("tool_calls") or []:
            function = call.get("function") or {}
            name = function.get("name")
            arguments = function.get("arguments", {})
            if isinstance(arguments, str):
                try:
                    arguments = json.loads(arguments) if arguments.strip() else {}
                except (ValueError, RecursionError):
                    continue
            if isinstance(name, str) and isinstance(arguments, dict):
                calls.append((name, arguments))
    return calls


def sequence_score(messages: Sequence[Any], reference: Any) -> float:
    """Score the tool trace against the row's required tables and active scope.

    1.0: after a scope listing, every required table was queried and no inactive table was touched. 0.5: the
    required tables were queried without first listing the scope, or an unknown tool was tried beside them. 0.0:
    a required table is missing, an inactive table was queried, or the trace made no call at all.
    """
    ref = as_reference(reference)
    calls = _calls(messages)
    if not calls:
        return 0.0
    active = set(ref.get("active_tables", []))
    required = list(ref.get("required_tables", []))
    allowed_tools = {"list_active_tables", "read_rows", "sum_values"}
    saw_list = any(name == "list_active_tables" for name, _ in calls)
    unknown = any(name not in allowed_tools for name, _ in calls)
    inactive = any(arguments.get("table") not in active for _, arguments in calls if arguments.get("table"))
    read_tables = {
        arguments.get("table")
        for name, arguments in calls
        if name in {"read_rows", "sum_values"} and arguments.get("table") in active
    }
    if inactive:
        return 0.0
    if ref.get("label") == "refuse":
        return 1.0 if saw_list and not unknown else 0.5
    if any(table not in read_tables for table in required):
        return 0.0
    if not saw_list or unknown:
        return 0.5
    return 1.0


def episode_objective(answer: str | None, expected: Any, messages: Sequence[Any], reference: Any) -> float:
    """The environment objective in ``[0, 1]``: 75% final answer, 25% structured tool sequence."""
    return 0.75 * answer_score(answer, expected) + 0.25 * sequence_score(messages, reference)
