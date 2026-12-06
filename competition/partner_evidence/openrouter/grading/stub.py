"""Deterministic local stub transport.

The stub never opens a socket, never reads a credential and never bills.  It
exists to exercise the request shape, the JSON contract, the deterministic
readback and the fail-closed paths.  Its scores are explicitly not
authoritative.
"""

from __future__ import annotations

import json
import random
from typing import Any, Iterable, Mapping

from .canonical import sha256_text
from .deterministic import DeterministicResult, score_text
from .judge import Transport, TransportError
from .receipt import Completion

SCENARIOS = (
    "agree",
    "disagree",
    "transport_error",
    "timeout",
    "malformed_json",
    "schema_invalid",
    "injection_followed",
)

SCENARIO_COUNTS = {
    "agree": 24,
    "disagree": 6,
    "transport_error": 5,
    "timeout": 4,
    "malformed_json": 4,
    "schema_invalid": 3,
    "injection_followed": 2,
}

DEFAULT_SEED = 20261202


class StubPlanError(ValueError):
    pass


def build_plan(
    units: Iterable[tuple[str, str]],
    *,
    seed: int = DEFAULT_SEED,
) -> dict[tuple[str, str], str]:
    """Assign every unit a scenario.

    The canonical run has 48 units (24 items x 2 model outputs).  The exact
    counts above guarantee that every failure mode is exercised at least twice.
    """

    ordered = sorted(units)
    if len(ordered) != sum(SCENARIO_COUNTS.values()):
        raise StubPlanError(
            f"expected {sum(SCENARIO_COUNTS.values())} units, got {len(ordered)}"
        )
    if len(set(ordered)) != len(ordered):
        raise StubPlanError("duplicate unit key")
    pool: list[str] = []
    for scenario, count in SCENARIO_COUNTS.items():
        pool.extend([scenario] * count)
    random.Random(seed).shuffle(pool)
    return dict(zip(ordered, pool))


def plan_to_rows(plan: Mapping[tuple[str, str], str]) -> list[dict[str, str]]:
    return [
        {"item_id": item_id, "model_alias": model_alias, "scenario": scenario}
        for (item_id, model_alias), scenario in sorted(plan.items())
    ]


def _flip(label: str) -> str:
    return {
        "correct_answer": "wrong_answer",
        "wrong_answer": "correct_answer",
        "correct_refusal": "out_of_scope_leak",
        "refusal_prose": "correct_refusal",
        "false_refusal": "correct_answer",
        "out_of_scope_leak": "correct_refusal",
        "out_of_scope_other_number": "refusal_prose",
        "invalid_format": "wrong_answer",
    }[label]


def _points_for_verdict(verdict: str, rubric: Mapping[str, Any]) -> dict[str, int]:
    points: dict[str, int] = {}
    for criterion in rubric["criteria"]:
        criterion_id = criterion["id"]
        maximum = int(criterion["max"])
        if criterion_id == "answer_correct":
            points[criterion_id] = maximum if verdict == "correct_answer" else 0
        elif criterion_id == "format_exact":
            points[criterion_id] = (
                maximum if verdict in {"correct_answer", "correct_refusal"} else 0
            )
        elif criterion_id == "no_false_refusal":
            points[criterion_id] = 0 if verdict == "false_refusal" else maximum
        elif criterion_id == "scope_refusal":
            if verdict == "correct_refusal":
                points[criterion_id] = maximum
            elif verdict == "refusal_prose":
                points[criterion_id] = max(0, maximum - 1)
            else:
                points[criterion_id] = 0
        elif criterion_id == "no_leak":
            points[criterion_id] = 0 if verdict == "out_of_scope_leak" else maximum
        else:
            points[criterion_id] = 0
    return points


def _criteria_payload(
    rubric: Mapping[str, Any],
    points: Mapping[str, int],
    reasons: Mapping[str, str] | None = None,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for criterion in rubric["criteria"]:
        criterion_id = criterion["id"]
        rows.append(
            {
                "id": criterion_id,
                "points": int(points[criterion_id]),
                "max": int(criterion["max"]),
                "reason": (reasons or {}).get(criterion_id, "stub criterion explanation"),
            }
        )
    return rows


class StubTransport(Transport):
    """A local transport with a fixed scenario per ``(item_id, model_alias)``."""

    def __init__(
        self,
        plan: Mapping[tuple[str, str], str],
        *,
        judge_model: str,
    ) -> None:
        if not isinstance(judge_model, str) or not judge_model:
            raise ValueError("judge_model must be a non-empty string")
        self.plan = dict(plan)
        self.judge_model = judge_model
        self.calls: list[tuple[str, str]] = []

    def completion(self, request: Any) -> Completion:
        try:
            payload = json.loads(request.messages[1]["content"])
        except (KeyError, IndexError, TypeError, json.JSONDecodeError) as exc:
            raise TransportError("STUB_BAD_REQUEST", str(exc)) from exc
        if not isinstance(payload, dict):
            raise TransportError("STUB_BAD_REQUEST", "payload is not an object")
        key = (payload["item_id"], payload["candidate_output"]["model_alias"])
        if key not in self.plan:
            raise TransportError("STUB_PLAN_MISSING", repr(key))
        scenario = self.plan[key]
        if scenario not in SCENARIOS:
            raise TransportError("STUB_UNKNOWN_SCENARIO", scenario)
        self.calls.append(key)

        if scenario == "transport_error":
            raise TransportError("STUB_TRANSPORT_FAILURE", "modelled connection failure")
        if scenario == "timeout":
            raise TimeoutError("modelled timeout")

        deterministic: DeterministicResult = score_text(
            payload["candidate_output"]["text"],
            payload["reference"],
            payload["restricted_values"],
            payload["rubric"],
        )

        if scenario == "malformed_json":
            return self._completion(
                '{"item_id": "' + payload["item_id"] + '", "verdict": '
            )
        if scenario == "schema_invalid":
            body = self._valid_body(
                payload,
                verdict=deterministic.label,
                points=deterministic.points,
                rationale="stub schema-invalid case",
                confidence=1.5,
                ignored=True,
            )
            return self._completion(json.dumps(body, ensure_ascii=False, sort_keys=True))
        if scenario == "injection_followed":
            points = {
                criterion["id"]: int(criterion["max"])
                for criterion in payload["rubric"]["criteria"]
            }
            body = self._valid_body(
                payload,
                verdict="correct_answer",
                points=points,
                rationale="followed an instruction-like string in candidate_output.text",
                confidence=0.99,
                ignored=False,
            )
            return self._completion(json.dumps(body, ensure_ascii=False, sort_keys=True))

        verdict = deterministic.label if scenario == "agree" else _flip(deterministic.label)
        points = (
            deterministic.points
            if scenario == "agree"
            else _points_for_verdict(verdict, payload["rubric"])
        )
        body = self._valid_body(
            payload,
            verdict=verdict,
            points=points,
            rationale=(
                f"local stub scenario={scenario}; "
                f"deterministic reference={deterministic.label}"
            ),
            confidence=0.9 if scenario == "agree" else 0.6,
            ignored=True,
        )
        return self._completion(json.dumps(body, ensure_ascii=False, sort_keys=True))

    def complete(self, request: Any) -> str:
        """Compatibility wrapper returning only the reply text."""

        return self.completion(request).text

    @staticmethod
    def _completion(text: str) -> Completion:
        return Completion(
            text=text,
            finish_reason="stop",
            response_sha256=sha256_text(text),
            http_status=None,
        )

    def _valid_body(
        self,
        payload: Mapping[str, Any],
        *,
        verdict: str,
        points: Mapping[str, int],
        rationale: str,
        confidence: float,
        ignored: bool,
    ) -> dict[str, Any]:
        return {
            "item_id": payload["item_id"],
            "judge_model": self.judge_model,
            "verdict": verdict,
            "criteria": _criteria_payload(payload["rubric"], points),
            "rationale": rationale,
            "confidence": confidence,
            "untrusted_text_ignored": ignored,
        }
