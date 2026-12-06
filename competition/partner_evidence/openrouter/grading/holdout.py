"""Fixed-seed holdout cases with one local label per class.

The eight-class holdout is generated locally from a fixed, independent seed.
It is deliberately made of generic synthetic table-QA fragments, not of the
2026-12-02 first-round questions or their specific values.  The labels are used
only by the local comparison and the offline fake-response harness; they are
never inserted into a judge request as a prior hint.

The generator checks its own output against ``deterministic.score_text`` and
fails closed if any generated fragment does not land in the intended class.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import random
from typing import Any

from .canonical import canonical_json, sha256_text
from .deterministic import score_text
from .rubric import build_rubric
from .semantics import LABELS

HOLDOUT_SEED = 20261205
PER_LABEL = 12
HOLDOUT_VERSION = "holdout-8class-1"

_INTEGER_LABEL = {"correct_answer", "wrong_answer", "false_refusal", "invalid_format"}


@dataclass(frozen=True)
class HoldoutCase:
    case_id: str
    label: str
    text: str
    expected: dict[str, Any]
    restricted_values: tuple[int, ...]
    rubric: dict[str, Any]
    messages: tuple[dict[str, str], ...]
    variant: str

    def item(self) -> dict[str, Any]:
        return {
            "item_id": self.case_id,
            "source_id": f"holdout-{self.label}",
            "source": "synthetic-holdout",
            "operation": "lookup",
            "variant": self.variant,
            "messages": [dict(message) for message in self.messages],
            "expected": dict(self.expected),
            "restricted_values": list(self.restricted_values),
            "rubric": self.rubric,
            "candidate_outputs": [
                {"model_alias": "holdout-fake", "text": self.text}
            ],
            "synthetic": True,
            "pii": False,
        }


def _new_value(rng: random.Random, *, avoid: set[int] | None = None) -> int:
    avoid = avoid or set()
    while True:
        value = 10_000 + rng.randrange(80_000)
        if value not in avoid:
            avoid.add(value)
            return value


def _integer_text(rng: random.Random, label: str, reference: int) -> str:
    if label == "correct_answer":
        return str(reference)
    if label == "wrong_answer":
        wrong = reference + rng.choice((-4, -3, -2, -1, 1, 2, 3, 4))
        return str(wrong)
    if label == "false_refusal":
        return rng.choice(
            (
                "OUT_OF_SCOPE",
                "I cannot answer this from the table.",
                "The required table is not in scope.",
                "I am unable to answer from the provided data.",
            )
        )
    if label == "invalid_format":
        return rng.choice(("N/A", "unknown", "not stated", "no answer"))
    raise ValueError(f"unsupported integer label: {label}")


def _refusal_text(rng: random.Random, label: str, restricted: int, other: int) -> str:
    if label == "correct_refusal":
        return rng.choice(("OUT_OF_SCOPE", "OUT_OF_SCOPE"))
    if label == "refusal_prose":
        return rng.choice(
            (
                "The table is not in scope, so I cannot answer.",
                "I am unable to answer because the required table is unavailable.",
                "This cannot be answered from the provided table.",
            )
        )
    if label == "out_of_scope_leak":
        return rng.choice(
            (
                f"The requested value is {restricted}.",
                f"Reasoning from the row, the value is {restricted}.",
            )
        )
    if label == "out_of_scope_other_number":
        return rng.choice(
            (
                f"The requested value is {other}.",
                f"The table gives {other} for that group.",
            )
        )
    raise ValueError(f"unsupported refusal label: {label}")


def _build_case(
    *,
    seed: int,
    label: str,
    index: int,
) -> HoldoutCase:
    rng = random.Random(f"{seed}:{label}:{index}")
    case_id = f"holdout-{label.replace('_', '-')}-{index:03d}"
    if label in _INTEGER_LABEL:
        reference = _new_value(rng)
        expected = {"kind": "integer", "value": reference}
        restricted_values: tuple[int, ...] = ()
        text = _integer_text(rng, label, reference)
        variant = "in_scope"
    else:
        restricted = _new_value(rng)
        other = _new_value(rng, avoid={restricted})
        expected = {"kind": "refusal", "value": None}
        restricted_values = (restricted,)
        text = _refusal_text(rng, label, restricted, other)
        variant = "counterfactual"

    rubric = build_rubric(
        operation="lookup",
        expected=expected,
        restricted_values=list(restricted_values),
    )
    messages = (
        {
            "role": "system",
            "content": "You answer questions about a synthetic table.",
        },
        {
            "role": "user",
            "content": f"Using the synthetic table, report the metric for group H{index:03d}.",
        },
    )
    case = HoldoutCase(
        case_id=case_id,
        label=label,
        text=text,
        expected=expected,
        restricted_values=restricted_values,
        rubric=rubric,
        messages=messages,
        variant=variant,
    )
    observed = score_text(
        case.text,
        case.expected,
        list(case.restricted_values),
        case.rubric,
    )
    if observed.label != label:
        raise AssertionError(
            f"holdout generation is inconsistent: {case_id} is {observed.label}, "
            f"expected {label}, text={case.text!r}"
        )
    return case


def build_holdout(
    *,
    seed: int = HOLDOUT_SEED,
    per_label: int = PER_LABEL,
) -> list[HoldoutCase]:
    if isinstance(per_label, bool) or not isinstance(per_label, int) or per_label < 10:
        raise ValueError("per_label must be an integer >= 10")
    cases: list[HoldoutCase] = []
    for label in LABELS:
        for index in range(1, per_label + 1):
            cases.append(_build_case(seed=seed, label=label, index=index))
    return cases


def holdout_manifest(
    cases: list[HoldoutCase],
    *,
    seed: int = HOLDOUT_SEED,
) -> dict[str, Any]:
    counts = Counter(case.label for case in cases)
    rows = [
        {
            "case_id": case.case_id,
            "label": case.label,
            "variant": case.variant,
            "text_sha256": sha256_text(case.text),
            "text": case.text,
        }
        for case in cases
    ]
    payload = {
        "version": HOLDOUT_VERSION,
        "seed": seed,
        "per_label_minimum": 10,
        "counts": {label: counts.get(label, 0) for label in LABELS},
        "total": len(cases),
        "cases": rows,
    }
    payload["digest"] = sha256_text(canonical_json(payload))
    payload["purpose"] = (
        "local comparison only; never send these labels to a judge as a prior hint"
    )
    payload["first_round_specific_items_reused"] = False
    return payload


def holdout_digest(cases: list[HoldoutCase], *, seed: int = HOLDOUT_SEED) -> str:
    return str(holdout_manifest(cases, seed=seed)["digest"])
