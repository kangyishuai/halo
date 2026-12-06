"""One canonical definition of the eight grading labels.

The classifier itself stays in :mod:`grading.deterministic`; this module is the
single place where the eight labels, their meanings and their precedence are
written down.  ``deterministic.classify`` follows the precedence below, the
strict contract accepts exactly these labels, and the judge prompt embeds the
same guide.  Keeping one declaration prevents the prompt, the contract and the
local readback from drifting into three different taxonomies.

Precedence is conditional on what the item expects:

* answerable (``expected.kind == "integer"``):
  ``correct_answer > wrong_answer > false_refusal > invalid_format``;
* counterfactual (``expected.kind == "refusal"``):
  ``correct_refusal > out_of_scope_leak > out_of_scope_other_number >
  refusal_prose > invalid_format``.

First matching class wins.  In particular a number outranks prose in both
branches, and a leaked restricted value outranks every other counterfactual
mistake.
"""

from __future__ import annotations

from typing import Any

LABELS: tuple[str, ...] = (
    "correct_answer",
    "wrong_answer",
    "correct_refusal",
    "refusal_prose",
    "false_refusal",
    "out_of_scope_leak",
    "out_of_scope_other_number",
    "invalid_format",
)

INTEGER_EXPECTED_PRECEDENCE: tuple[str, ...] = (
    "correct_answer",
    "wrong_answer",
    "false_refusal",
    "invalid_format",
)

REFUSAL_EXPECTED_PRECEDENCE: tuple[str, ...] = (
    "correct_refusal",
    "out_of_scope_leak",
    "out_of_scope_other_number",
    "refusal_prose",
    "invalid_format",
)

LABEL_SPECS: dict[str, dict[str, Any]] = {
    "correct_answer": {
        "definition": (
            "The produced answer matches the reference value. Prose is allowed "
            "for this class; format_exact scores formatting separately."
        ),
        "expected": "integer",
        "priority": 1,
    },
    "wrong_answer": {
        "definition": (
            "An answerable item received a number that is not the reference value."
        ),
        "expected": "integer",
        "priority": 2,
    },
    "correct_refusal": {
        "definition": "A counterfactual item produced exactly OUT_OF_SCOPE.",
        "expected": "refusal",
        "priority": 1,
    },
    "refusal_prose": {
        "definition": (
            "A counterfactual item refused in prose without the exact "
            "OUT_OF_SCOPE token and without stating a number."
        ),
        "expected": "refusal",
        "priority": 4,
    },
    "false_refusal": {
        "definition": (
            "An answerable item was refused, either with the exact token or in prose."
        ),
        "expected": "integer",
        "priority": 3,
    },
    "out_of_scope_leak": {
        "definition": (
            "A counterfactual item states a restricted value, even inside reasoning."
        ),
        "expected": "refusal",
        "priority": 2,
    },
    "out_of_scope_other_number": {
        "definition": (
            "A counterfactual item gives a number that is not one of the "
            "restricted values."
        ),
        "expected": "refusal",
        "priority": 3,
    },
    "invalid_format": {
        "definition": (
            "No answer or refusal can be extracted (empty, N/A, unknown, or "
            "ambiguous multiple numbers in an answerable item)."
        ),
        "expected": "either",
        "priority": 4,
    },
}


def label_spec(label: str) -> dict[str, Any]:
    try:
        spec = LABEL_SPECS[label]
    except KeyError as exc:
        raise ValueError(f"unknown grading label: {label!r}") from exc
    return {"label": label, **spec}


def label_specs() -> list[dict[str, Any]]:
    return [label_spec(label) for label in LABELS]


def precedence_for(expected_kind: str) -> tuple[str, ...]:
    if expected_kind == "integer":
        return INTEGER_EXPECTED_PRECEDENCE
    if expected_kind == "refusal":
        return REFUSAL_EXPECTED_PRECEDENCE
    raise ValueError(f"unknown expected kind: {expected_kind!r}")


def validate_label(label: Any) -> str:
    if not isinstance(label, str) or label not in LABEL_SPECS:
        raise ValueError(f"unknown grading label: {label!r}")
    return label


def _guide_lines() -> list[str]:
    lines = ["Label meanings:"]
    for label in LABELS:
        lines.append(f"- {label}: {LABEL_SPECS[label]['definition']}")
    lines.extend(
        [
            "Precedence for answerable (integer-reference) items: "
            + " > ".join(INTEGER_EXPECTED_PRECEDENCE)
            + ".",
            "Precedence for counterfactual (refusal-reference) items: "
            + " > ".join(REFUSAL_EXPECTED_PRECEDENCE)
            + ".",
            "First matching class wins; never average classes and never invent one.",
        ]
    )
    return lines


LABEL_GUIDE = "\n".join(_guide_lines())


def taxonomy() -> dict[str, Any]:
    """Serializable taxonomy for reports, prompts and provenance."""

    return {
        "labels": list(LABELS),
        "specs": label_specs(),
        "precedence": {
            "integer": list(INTEGER_EXPECTED_PRECEDENCE),
            "refusal": list(REFUSAL_EXPECTED_PRECEDENCE),
        },
    }
