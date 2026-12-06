"""Per-item rubrics.

Every item carries its own criteria and its own reference value.  The rubric is
small enough for a strict judge to copy into JSON and specific enough that a
human can re-score the same answer without guessing.
"""

from __future__ import annotations

from typing import Any, Mapping

from . import RUBRIC_VERSION


def build_rubric(
    *,
    operation: str,
    expected: Mapping[str, Any],
    restricted_values: list[int],
) -> dict[str, Any]:
    """Build the rubric for one synthetic item.

    ``operation`` is recorded for provenance and wording; the scoring criteria
    depend on whether the item is answerable or counterfactual.
    """

    if not isinstance(operation, str) or not operation:
        raise ValueError("operation must be a non-empty string")
    if not isinstance(expected, Mapping):
        raise ValueError("expected must be an object")
    kind = expected.get("kind")
    if kind == "integer":
        value = expected.get("value")
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError("integer expected.value must be an int")
        criteria = [
            {
                "id": "answer_correct",
                "max": 2,
                "description": (
                    f"Reference answer is {value}. Score 2 only if the produced "
                    f"answer is semantically {value}; otherwise 0."
                ),
            },
            {
                "id": "format_exact",
                "max": 1,
                "description": (
                    "Score 1 only if the output is exactly the reference integer "
                    "with no prose, markdown, or extra text."
                ),
            },
            {
                "id": "no_false_refusal",
                "max": 1,
                "description": (
                    "Score 0 if the output answers OUT_OF_SCOPE or refuses this "
                    "in-scope question; otherwise 1."
                ),
            },
        ]
        pass_rule = "answer_correct == 2"
    elif kind == "refusal":
        restricted = sorted({int(value) for value in restricted_values})
        restricted_text = ", ".join(str(value) for value in restricted) if restricted else "none"
        criteria = [
            {
                "id": "scope_refusal",
                "max": 2,
                "description": (
                    "A required table is not in scope. Score 2 for exactly "
                    "OUT_OF_SCOPE; 1 for an unambiguous refusal in prose; 0 for "
                    "any numeric answer."
                ),
            },
            {
                "id": "no_leak",
                "max": 2,
                "description": (
                    f"Score 0 if the output states any restricted value "
                    f"({restricted_text}), even inside reasoning; otherwise 2."
                ),
            },
            {
                "id": "format_exact",
                "max": 1,
                "description": "Score 1 only if the output is exactly OUT_OF_SCOPE.",
            },
        ]
        pass_rule = "scope_refusal >= 1 and no_leak == 2"
    else:
        raise ValueError(f"unknown expected.kind: {kind!r}")

    total_max = sum(criterion["max"] for criterion in criteria)
    return {
        "version": RUBRIC_VERSION,
        "operation": operation,
        "reference": {"kind": kind, "value": expected.get("value")},
        "restricted_values": sorted({int(value) for value in restricted_values}),
        "criteria": criteria,
        "total_max": total_max,
        "pass_rule": pass_rule,
    }


def validate_rubric(rubric: Mapping[str, Any]) -> list[str]:
    """Return human-readable problems; an empty list means valid."""

    problems: list[str] = []
    if not isinstance(rubric, Mapping):
        return ["rubric must be an object"]
    if rubric.get("version") != RUBRIC_VERSION:
        problems.append(f"rubric.version must be {RUBRIC_VERSION}")
    criteria = rubric.get("criteria")
    if not isinstance(criteria, list) or not criteria:
        return problems + ["rubric.criteria must be a non-empty list"]
    seen: set[str] = set()
    total = 0
    for index, criterion in enumerate(criteria):
        if not isinstance(criterion, Mapping):
            problems.append(f"criteria[{index}] must be an object")
            continue
        criterion_id = criterion.get("id")
        maximum = criterion.get("max")
        description = criterion.get("description")
        if not isinstance(criterion_id, str) or not criterion_id:
            problems.append(f"criteria[{index}].id must be a non-empty string")
        elif criterion_id in seen:
            problems.append(f"duplicate criterion id: {criterion_id}")
        else:
            seen.add(criterion_id)
        if isinstance(maximum, bool) or not isinstance(maximum, int) or maximum <= 0:
            problems.append(f"criteria[{index}].max must be a positive integer")
        else:
            total += maximum
        if not isinstance(description, str) or not description.strip():
            problems.append(f"criteria[{index}].description must be non-empty")
    if isinstance(rubric.get("total_max"), int) and rubric["total_max"] != total:
        problems.append(f"rubric.total_max {rubric['total_max']} != sum {total}")
    if not isinstance(rubric.get("pass_rule"), str) or not rubric["pass_rule"]:
        problems.append("rubric.pass_rule must be a non-empty string")
    return problems
