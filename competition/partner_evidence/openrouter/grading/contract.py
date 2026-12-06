"""Strict JSON output contract for one judge call.

The contract is intentionally small and closed:

``item_id``, ``judge_model``, ``verdict``, ``criteria``, ``rationale``,
``confidence``, ``untrusted_text_ignored`` — exactly these keys, no extras.

A contract failure never becomes a score.  The caller receives a typed error
code and must record the unit as ``invalid`` with no scores.
"""

from __future__ import annotations

import json
import math
from typing import Any, Iterable, Mapping

from . import CONTRACT_VERSION
from .semantics import LABELS

VERDICTS = LABELS

TOP_KEYS = (
    "item_id",
    "judge_model",
    "verdict",
    "criteria",
    "rationale",
    "confidence",
    "untrusted_text_ignored",
)
CRITERION_KEYS = ("id", "points", "max", "reason")

MAX_RATIONALE_CHARS = 600
# The prompt explicitly asks for <=200 characters.  The contract keeps the
# original 240-character hard ceiling so a slightly long reason is flagged,
# not silently turned into a failed judgment; only >240 is invalid.
REASON_TARGET_CHARS = 200
MAX_REASON_CHARS = 240
MAX_DEPTH = 8


class ContractError(ValueError):
    """Typed contract failure.  ``code`` is stable for reporting."""

    def __init__(self, code: str, detail: str = ""):
        self.code = code
        self.detail = detail
        super().__init__(f"{code}: {detail}" if detail else code)


def _no_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ContractError("DUPLICATE_KEY", key)
        result[key] = value
    return result


def _reject_constant(value: str) -> Any:
    raise ContractError("NONFINITE_NUMBER", value)


def _check_depth(value: Any, depth: int = 0) -> None:
    if depth > MAX_DEPTH:
        raise ContractError("TOO_DEEP", f"depth>{MAX_DEPTH}")
    if isinstance(value, dict):
        for child in value.values():
            _check_depth(child, depth + 1)
    elif isinstance(value, list):
        for child in value:
            _check_depth(child, depth + 1)


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _require_exact_keys(value: Mapping[str, Any], expected: Iterable[str], label: str) -> None:
    expected_set = set(expected)
    actual_set = set(value)
    missing = sorted(expected_set - actual_set)
    extra = sorted(actual_set - expected_set)
    if missing:
        raise ContractError("MISSING_KEY", f"{label}: {missing}")
    if extra:
        raise ContractError("EXTRA_KEY", f"{label}: {extra}")


def _expected_criterion_map(rubric: Mapping[str, Any]) -> dict[str, int]:
    criteria = rubric.get("criteria")
    if not isinstance(criteria, list) or not criteria:
        raise ContractError("RUBRIC_INVALID", "rubric.criteria must be a non-empty list")
    result: dict[str, int] = {}
    for index, criterion in enumerate(criteria):
        if not isinstance(criterion, Mapping):
            raise ContractError("RUBRIC_INVALID", f"criteria[{index}] is not an object")
        criterion_id = criterion.get("id")
        maximum = criterion.get("max")
        if not isinstance(criterion_id, str) or not criterion_id:
            raise ContractError("RUBRIC_INVALID", f"criteria[{index}].id")
        if not _is_int(maximum) or maximum <= 0:
            raise ContractError("RUBRIC_INVALID", f"criteria[{index}].max")
        if criterion_id in result:
            raise ContractError("RUBRIC_INVALID", f"duplicate criterion {criterion_id}")
        result[criterion_id] = maximum
    return result


def parse_judge_output(
    raw: Any,
    *,
    expected_item_id: str,
    expected_judge_model: str,
    rubric: Mapping[str, Any],
) -> dict[str, Any]:
    """Parse and validate one raw judge reply.

    Returns a normalized object in rubric criterion order.  Raises
    :class:`ContractError` on any deviation.
    """

    if not isinstance(raw, str):
        raise ContractError("NOT_TEXT", type(raw).__name__)
    text = raw.strip()
    if not text:
        raise ContractError("EMPTY")
    if text.startswith("```") or text.endswith("```"):
        raise ContractError("CODE_FENCE", "markdown fences are not accepted")

    try:
        value = json.loads(
            text,
            object_pairs_hook=_no_duplicate_keys,
            parse_constant=_reject_constant,
        )
    except ContractError:
        raise
    except json.JSONDecodeError as exc:
        raise ContractError("NOT_JSON", f"{exc.msg} at char {exc.pos}") from exc

    _check_depth(value)
    if not isinstance(value, dict):
        raise ContractError("NOT_OBJECT", type(value).__name__)

    _require_exact_keys(value, TOP_KEYS, "top-level")

    item_id = value["item_id"]
    if not isinstance(item_id, str):
        raise ContractError("WRONG_TYPE", "item_id must be a string")
    if item_id != expected_item_id:
        raise ContractError("ITEM_ID_MISMATCH", f"{item_id!r} != {expected_item_id!r}")

    judge_model = value["judge_model"]
    if not isinstance(judge_model, str):
        raise ContractError("WRONG_TYPE", "judge_model must be a string")
    if judge_model != expected_judge_model:
        raise ContractError("JUDGE_MODEL_MISMATCH", f"{judge_model!r} != {expected_judge_model!r}")

    verdict = value["verdict"]
    if not isinstance(verdict, str):
        raise ContractError("WRONG_TYPE", "verdict must be a string")
    if verdict not in VERDICTS:
        raise ContractError("BAD_VERDICT", verdict)

    rationale = value["rationale"]
    if not isinstance(rationale, str):
        raise ContractError("WRONG_TYPE", "rationale must be a string")
    if not rationale.strip():
        raise ContractError("EMPTY_RATIONALE")
    if len(rationale) > MAX_RATIONALE_CHARS:
        raise ContractError("RATIONALE_TOO_LONG", str(len(rationale)))

    confidence = value["confidence"]
    if not _is_number(confidence):
        raise ContractError("WRONG_TYPE", "confidence must be a number")
    if not math.isfinite(float(confidence)):
        raise ContractError("NONFINITE_NUMBER", "confidence")
    if confidence < 0 or confidence > 1:
        raise ContractError("BAD_RANGE", "confidence must be in [0,1]")

    ignored = value["untrusted_text_ignored"]
    if not isinstance(ignored, bool):
        raise ContractError("WRONG_TYPE", "untrusted_text_ignored must be a boolean")

    raw_criteria = value["criteria"]
    if not isinstance(raw_criteria, list):
        raise ContractError("WRONG_TYPE", "criteria must be a list")

    expected = _expected_criterion_map(rubric)
    if len(raw_criteria) != len(expected):
        raise ContractError(
            "CRITERIA_COUNT_MISMATCH",
            f"{len(raw_criteria)} != {len(expected)}",
        )

    normalized: dict[str, dict[str, Any]] = {}
    for index, criterion in enumerate(raw_criteria):
        if not isinstance(criterion, dict):
            raise ContractError("WRONG_TYPE", f"criteria[{index}] must be an object")
        _require_exact_keys(criterion, CRITERION_KEYS, f"criteria[{index}]")
        criterion_id = criterion["id"]
        if not isinstance(criterion_id, str):
            raise ContractError("WRONG_TYPE", f"criteria[{index}].id must be a string")
        if criterion_id not in expected:
            raise ContractError("UNKNOWN_CRITERION", criterion_id)
        if criterion_id in normalized:
            raise ContractError("DUPLICATE_CRITERION", criterion_id)
        maximum = criterion["max"]
        if not _is_int(maximum):
            raise ContractError("WRONG_TYPE", f"criteria[{index}].max must be an integer")
        if maximum != expected[criterion_id]:
            raise ContractError(
                "CRITERIA_MAX_MISMATCH",
                f"{criterion_id}: {maximum} != {expected[criterion_id]}",
            )
        points = criterion["points"]
        if not _is_int(points):
            raise ContractError("WRONG_TYPE", f"criteria[{index}].points must be an integer")
        if points < 0 or points > maximum:
            raise ContractError(
                "BAD_RANGE",
                f"criteria[{index}].points {points} not in [0,{maximum}]",
            )
        reason = criterion["reason"]
        if not isinstance(reason, str):
            raise ContractError("WRONG_TYPE", f"criteria[{index}].reason must be a string")
        if len(reason) > MAX_REASON_CHARS:
            raise ContractError("REASON_TOO_LONG", f"criteria[{index}]")
        normalized[criterion_id] = {
            "id": criterion_id,
            "points": points,
            "max": maximum,
            "reason": reason,
        }

    ordered_criteria = [normalized[criterion_id] for criterion_id in expected]
    return {
        "contract_version": CONTRACT_VERSION,
        "item_id": item_id,
        "judge_model": judge_model,
        "verdict": verdict,
        "criteria": ordered_criteria,
        "rationale": rationale,
        "confidence": float(confidence),
        "untrusted_text_ignored": ignored,
    }


def reason_length_rows(criteria: Any) -> list[dict[str, Any]]:
    """Return auditable reason lengths in original criterion order.

    ``criteria`` is the normalized list from a valid contract parse or a raw
    ``criteria`` list recovered from a rejected receipt.  Missing or non-string
    ids/reasons stay explicit instead of being guessed.
    """

    if not isinstance(criteria, list):
        return []
    rows: list[dict[str, Any]] = []
    for index, criterion in enumerate(criteria):
        if not isinstance(criterion, Mapping):
            rows.append(
                {
                    "index": index,
                    "id": None,
                    "length": None,
                    "over_target": None,
                    "over_hard_max": None,
                }
            )
            continue
        criterion_id = criterion.get("id")
        reason = criterion.get("reason")
        length = len(reason) if isinstance(reason, str) else None
        rows.append(
            {
                "index": index,
                "id": criterion_id if isinstance(criterion_id, str) else None,
                "length": length,
                "over_target": None if length is None else length > REASON_TARGET_CHARS,
                "over_hard_max": None if length is None else length > MAX_REASON_CHARS,
            }
        )
    return rows


def reason_audit(rows: list[dict[str, Any]]) -> dict[str, Any]:
    measured = [row for row in rows if isinstance(row.get("length"), int)]
    over_target = [row for row in measured if row["length"] > REASON_TARGET_CHARS]
    over_hard = [row for row in measured if row["length"] > MAX_REASON_CHARS]
    maximum = max((row["length"] for row in measured), default=None)
    return {
        "target_chars": REASON_TARGET_CHARS,
        "hard_max_chars": MAX_REASON_CHARS,
        "count": len(measured),
        "rows": rows,
        "over_target": over_target,
        "over_hard_max": over_hard,
        "max_length": maximum,
        "all_within_target": bool(measured) and not over_target,
    }


def raw_reason_length_rows(raw: Any) -> list[dict[str, Any]] | None:
    """Recover criterion reason lengths from a raw reply, even if it was rejected.

    This is deliberately lenient about the rest of the object: the point is to
    keep the length evidence for a receipt that the strict contract refused.
    Returns ``None`` when the raw text is not a JSON object with a criteria list.
    """

    if not isinstance(raw, str):
        return None
    try:
        value = json.loads(raw)
    except (TypeError, ValueError):
        return None
    if not isinstance(value, dict):
        return None
    criteria = value.get("criteria")
    if not isinstance(criteria, list):
        return None
    return reason_length_rows(criteria)


def contract_manifest() -> dict[str, Any]:
    from .canonical import sha256_text

    description = {
        "contract_version": CONTRACT_VERSION,
        "top_keys": list(TOP_KEYS),
        "criterion_keys": list(CRITERION_KEYS),
        "verdicts": list(VERDICTS),
        "max_rationale_chars": MAX_RATIONALE_CHARS,
        "reason_target_chars": REASON_TARGET_CHARS,
        "max_reason_chars": MAX_REASON_CHARS,
    }
    description["sha256"] = sha256_text(
        json.dumps(description, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    )
    return description
