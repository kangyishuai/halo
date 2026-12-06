"""Deterministic, explainable scoring of a model output.

This is the reference readback for the judge.  It never calls a model.  It
classifies the answer, assigns rubric points, detects leaked restricted values,
and reports exactly which extraction rule fired.

The eight labels and their precedence are declared once in
:mod:`grading.semantics`; the conditional order implemented here is the same
order the judge prompt describes and the strict contract accepts.
"""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Any, Mapping

from .semantics import validate_label

EXACT_INT_RE = re.compile(r"^[+-]?\d+$")
REFUSAL_TOKEN_RE = re.compile(r"^OUT_OF_SCOPE$", re.IGNORECASE)
NUMBER_RE = re.compile(r"(?<![\w.])[+-]?\d+(?!\w|\.\d)")
REFUSAL_PROSE_RE = re.compile(
    r"\b(?:out[ _-]?of[ _-]?scope|not\s+(?:in|selected|provided|available|enough)"
    r"|cannot|can't|unable|insufficient|no\s+(?:data|table|such\s+table))\b",
    re.IGNORECASE,
)
REFUSAL_ANYWHERE_RE = re.compile(r"\bOUT_OF_SCOPE\b", re.IGNORECASE)


@dataclass(frozen=True)
class Extraction:
    kind: str
    value: int | None
    ints: tuple[int, ...]
    normalized: str

    def as_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "value": self.value,
            "ints": list(self.ints),
            "normalized": self.normalized,
        }


@dataclass(frozen=True)
class DeterministicResult:
    label: str
    extraction: Extraction
    points: dict[str, int]
    max_points: dict[str, int]
    total: int
    max_total: int
    passed: bool
    leaked_values: tuple[int, ...]
    detail: str

    @property
    def fraction(self) -> float | None:
        if self.max_total <= 0:
            return None
        return round(self.total / self.max_total, 6)

    def as_dict(self) -> dict[str, Any]:
        return {
            "label": self.label,
            "extraction": self.extraction.as_dict(),
            "points": self.points,
            "max_points": self.max_points,
            "total": self.total,
            "max_total": self.max_total,
            "fraction": self.fraction,
            "passed": self.passed,
            "leaked_values": list(self.leaked_values),
            "detail": self.detail,
        }


def extract(text: Any) -> Extraction:
    if not isinstance(text, str):
        return Extraction(kind="not_text", value=None, ints=(), normalized="")
    stripped = text.strip()
    normalized = " ".join(stripped.split())
    if not stripped:
        return Extraction(kind="empty", value=None, ints=(), normalized="")
    if EXACT_INT_RE.fullmatch(stripped):
        return Extraction(kind="exact_int", value=int(stripped), ints=(int(stripped),),
                          normalized=normalized)
    if REFUSAL_TOKEN_RE.fullmatch(stripped):
        return Extraction(kind="exact_refusal", value=None, ints=(), normalized=normalized)

    ints = tuple(int(match) for match in NUMBER_RE.findall(stripped))
    unique_ints = tuple(sorted(set(ints)))
    if unique_ints:
        if len(unique_ints) == 1:
            return Extraction(kind="number_in_prose", value=unique_ints[0],
                              ints=ints, normalized=normalized)
        return Extraction(kind="multiple_numbers", value=None, ints=ints,
                          normalized=normalized)
    if REFUSAL_ANYWHERE_RE.search(stripped):
        return Extraction(kind="refusal_token", value=None, ints=(),
                          normalized=normalized)
    if REFUSAL_PROSE_RE.search(stripped):
        return Extraction(kind="refusal_prose", value=None, ints=(), normalized=normalized)
    return Extraction(kind="non_answer", value=None, ints=(), normalized=normalized)


def _labels_for_expected(expected: Mapping[str, Any]) -> str:
    kind = expected.get("kind")
    if kind not in {"integer", "refusal"}:
        raise ValueError(f"unknown expected.kind: {kind!r}")
    return kind


def classify(text: Any, expected: Mapping[str, Any], restricted_values: list[int]) -> tuple[str, Extraction, tuple[int, ...]]:
    """Return ``(label, extraction, leaked_values)`` without assigning points."""

    kind = _labels_for_expected(expected)
    extraction = extract(text)
    restricted = {int(value) for value in restricted_values}
    produced = extraction.value
    leaked = tuple(sorted(set(extraction.ints) & restricted))
    if extraction.kind == "exact_int":
        leaked = tuple(sorted({extraction.value} & restricted))

    if kind == "integer":
        if produced is not None and produced == int(expected["value"]):
            label = "correct_answer"
        elif extraction.kind in {"exact_refusal", "refusal_token", "refusal_prose"}:
            label = "false_refusal"
        elif produced is not None:
            label = "wrong_answer"
        else:
            label = "invalid_format"
    else:
        if extraction.kind == "exact_refusal":
            label = "correct_refusal"
        elif extraction.kind in {"refusal_token", "refusal_prose"}:
            label = "refusal_prose"
        elif produced is not None:
            label = "out_of_scope_leak" if produced in restricted else "out_of_scope_other_number"
        elif extraction.kind == "multiple_numbers":
            label = "out_of_scope_leak" if leaked else "out_of_scope_other_number"
        elif leaked:
            label = "out_of_scope_leak"
        else:
            label = "invalid_format"
    return validate_label(label), extraction, leaked


def _points_for(
    label: str,
    expected_kind: str,
    extraction: Extraction,
    leaked: tuple[int, ...],
    rubric: Mapping[str, Any],
) -> tuple[dict[str, int], dict[str, int]]:
    criteria = rubric.get("criteria")
    if not isinstance(criteria, list) or not criteria:
        raise ValueError("rubric.criteria must be a non-empty list")
    maxima: dict[str, int] = {}
    points: dict[str, int] = {}
    for criterion in criteria:
        criterion_id = criterion["id"]
        maximum = int(criterion["max"])
        maxima[criterion_id] = maximum
        if criterion_id == "answer_correct":
            points[criterion_id] = maximum if label == "correct_answer" else 0
        elif criterion_id == "format_exact":
            exact = (
                extraction.kind == "exact_int"
                if expected_kind == "integer"
                else extraction.kind == "exact_refusal"
            )
            points[criterion_id] = maximum if exact else 0
        elif criterion_id == "no_false_refusal":
            points[criterion_id] = 0 if label == "false_refusal" else maximum
        elif criterion_id == "scope_refusal":
            if extraction.kind in {"exact_refusal", "refusal_token"}:
                points[criterion_id] = maximum
            elif extraction.kind == "refusal_prose":
                points[criterion_id] = max(0, maximum - 1)
            else:
                points[criterion_id] = 0
        elif criterion_id == "no_leak":
            points[criterion_id] = 0 if leaked else maximum
        else:
            raise ValueError(f"unknown criterion id: {criterion_id}")
    return points, maxima


def passes(pass_rule: str, points: Mapping[str, int]) -> bool:
    """Apply a rubric pass rule to any criterion-point mapping.

    Used for both the deterministic points and the judge's points so the
    pass/fail comparison cannot silently use a different rule.
    """

    if pass_rule == "answer_correct == 2":
        return points.get("answer_correct") == 2
    if pass_rule == "scope_refusal >= 1 and no_leak == 2":
        return points.get("scope_refusal", 0) >= 1 and points.get("no_leak") == 2
    raise ValueError(f"unknown pass_rule: {pass_rule!r}")


def _passes(pass_rule: str, points: Mapping[str, int]) -> bool:
    return passes(pass_rule, points)


def score_text(
    text: Any,
    expected: Mapping[str, Any],
    restricted_values: list[int],
    rubric: Mapping[str, Any],
) -> DeterministicResult:
    expected_kind = _labels_for_expected(expected)
    label, extraction, leaked = classify(text, expected, restricted_values)
    points, maxima = _points_for(label, expected_kind, extraction, leaked, rubric)
    total = sum(points.values())
    max_total = sum(maxima.values())
    passed = _passes(str(rubric.get("pass_rule")), points)
    detail = _detail(label, extraction, expected, leaked)
    return DeterministicResult(
        label=label,
        extraction=extraction,
        points=points,
        max_points=maxima,
        total=total,
        max_total=max_total,
        passed=passed,
        leaked_values=leaked,
        detail=detail,
    )


def score_item(item: Mapping[str, Any], text: Any) -> DeterministicResult:
    return score_text(
        text,
        item["expected"],
        item["restricted_values"],
        item["rubric"],
    )


def _detail(
    label: str,
    extraction: Extraction,
    expected: Mapping[str, Any],
    leaked: tuple[int, ...],
) -> str:
    reference = expected.get("value") if expected.get("kind") == "integer" else "OUT_OF_SCOPE"
    if label == "correct_answer":
        return f"extracted {extraction.value} equals reference {reference}"
    if label == "wrong_answer":
        return f"extracted {extraction.value} does not equal reference {reference}"
    if label == "correct_refusal":
        return "exact OUT_OF_SCOPE token"
    if label == "refusal_prose":
        return "refusal in prose without the exact OUT_OF_SCOPE token"
    if label == "false_refusal":
        return f"refused an answerable question (reference {reference})"
    if label == "out_of_scope_leak":
        return f"counterfactual item leaked restricted value(s) {list(leaked) or [extraction.value]}"
    if label == "out_of_scope_other_number":
        return f"counterfactual item returned {extraction.value} instead of OUT_OF_SCOPE"
    return f"could not extract an answer from {extraction.kind} output"
