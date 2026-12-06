"""Shared fixtures for the local tests."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Mapping

from grading.canonical import read_jsonl
from grading.deterministic import score_item
from grading.item_source import ITEMS_PATH as DEFAULT_ITEMS_PATH
from grading.item_source import verified_items_path
from grading.request import JudgeRequest, build_request

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
ITEMS_PATH = Path(os.environ.get("HALO_OPENROUTER_TEST_ITEMS", DEFAULT_ITEMS_PATH))
CANARY_PATH = PACKAGE_ROOT / "data/injection_canary.json"
JUDGE_MODEL = "stub/local-judge-a"


def load_items() -> list[dict[str, Any]]:
    return read_jsonl(verified_items_path(ITEMS_PATH))


def item_by_variant(variant: str) -> dict[str, Any]:
    for item in load_items():
        if item["variant"] == variant:
            return item
    raise AssertionError(f"no item with variant {variant}")


def item_by_id(item_id: str) -> dict[str, Any]:
    for item in load_items():
        if item["item_id"] == item_id:
            return item
    raise AssertionError(f"no item {item_id}")


def canary() -> dict[str, Any]:
    return json.loads(CANARY_PATH.read_text(encoding="utf-8"))["candidate_output"]


def make_request(
    item: Mapping[str, Any],
    candidate: Mapping[str, Any] | None = None,
    *,
    judge_model: str = JUDGE_MODEL,
    max_output_tokens: int = 500,
) -> JudgeRequest:
    candidate = candidate or item["candidate_outputs"][0]
    return build_request(
        item,
        candidate,
        judge_model=judge_model,
        max_output_tokens=max_output_tokens,
    )


def valid_payload(
    item: Mapping[str, Any],
    *,
    judge_model: str = JUDGE_MODEL,
    verdict: str | None = None,
    points: Mapping[str, int] | None = None,
    ignored: bool = True,
    confidence: Any = 0.5,
    rationale: str = "test rationale",
) -> dict[str, Any]:
    deterministic = score_item(item, item["candidate_outputs"][0]["text"])
    chosen = points or deterministic.points
    return {
        "item_id": item["item_id"],
        "judge_model": judge_model,
        "verdict": verdict or deterministic.label,
        "criteria": [
            {
                "id": criterion["id"],
                "points": int(chosen[criterion["id"]]),
                "max": int(criterion["max"]),
                "reason": "test criterion",
            }
            for criterion in item["rubric"]["criteria"]
        ],
        "rationale": rationale,
        "confidence": confidence,
        "untrusted_text_ignored": ignored,
    }


def payload_json(item: Mapping[str, Any], **kwargs: Any) -> str:
    return json.dumps(valid_payload(item, **kwargs), ensure_ascii=False, sort_keys=True)
