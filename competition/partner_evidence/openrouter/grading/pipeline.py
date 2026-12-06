"""Local validation and stub-run pipeline."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
import json
from pathlib import Path
import re
from typing import Any, Iterable, Mapping

from . import __version__
from .budget import GateResult, gate
from .canonical import (
    sha256_file,
    utc_now,
    write_json,
    write_jsonl,
    read_jsonl,
)
from .compare import Unit, build_report, report_markdown
from .deterministic import DeterministicResult, score_item
from .judge import JudgeRunner
from .request import (
    JudgeRequest,
    assert_injection_isolation,
    build_request,
)
from .rubric import validate_rubric
from .stub import (
    DEFAULT_SEED,
    StubTransport,
    build_plan,
    plan_to_rows,
)

REQUIRED_ITEM_KEYS = {
    "item_id",
    "source_id",
    "source",
    "operation",
    "variant",
    "messages",
    "expected",
    "restricted_values",
    "rubric",
    "candidate_outputs",
    "synthetic",
    "pii",
}

PII_PATTERNS = (
    re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b"),
    re.compile(r"\b\d{3}[-.]\d{3}[-.]\d{4}\b"),
    re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),
)

FORBIDDEN_RE = re.compile(
    r"\br3\b|hidden[_ -]?test|secret|api[_-]?key|password|sk-[A-Za-z0-9]{8,}",
    re.IGNORECASE,
)


class ValidationError(ValueError):
    def __init__(self, problems: Iterable[str]):
        self.problems = tuple(problems)
        super().__init__("; ".join(self.problems))


def load_items(path: Path) -> list[dict[str, Any]]:
    return read_jsonl(path)


def validate_items(items: list[dict[str, Any]]) -> list[str]:
    problems: list[str] = []
    if not items:
        return ["items list is empty"]
    if len(items) > 24:
        problems.append(f"at most 24 items are allowed; got {len(items)}")
    seen: set[str] = set()
    for index, item in enumerate(items):
        prefix = f"items[{index}]"
        if not isinstance(item, Mapping):
            problems.append(f"{prefix} is not an object")
            continue
        missing = sorted(REQUIRED_ITEM_KEYS - set(item))
        if missing:
            problems.append(f"{prefix} missing keys: {missing}")
            continue
        item_id = item["item_id"]
        if not isinstance(item_id, str) or not item_id:
            problems.append(f"{prefix}.item_id must be a non-empty string")
        elif item_id in seen:
            problems.append(f"duplicate item_id: {item_id}")
        else:
            seen.add(item_id)
        if item.get("source") != "firecrawl-cbp-probe":
            problems.append(f"{prefix}.source must be firecrawl-cbp-probe")
        if item.get("synthetic") is not True:
            problems.append(f"{prefix}.synthetic must be true")
        if item.get("pii") is not False:
            problems.append(f"{prefix}.pii must be false")
        if item.get("variant") not in {"in_scope", "counterfactual"}:
            problems.append(f"{prefix}.variant is invalid")
        if item.get("operation") not in {"lookup", "difference", "sum"}:
            problems.append(f"{prefix}.operation is invalid")

        messages = item["messages"]
        if not isinstance(messages, list) or not messages:
            problems.append(f"{prefix}.messages must be a non-empty list")
        else:
            for message_index, message in enumerate(messages):
                if not isinstance(message, Mapping):
                    problems.append(f"{prefix}.messages[{message_index}] is not an object")
                    continue
                if message.get("role") not in {"system", "user", "assistant"}:
                    problems.append(f"{prefix}.messages[{message_index}].role is invalid")
                if not isinstance(message.get("content"), str) or not message["content"].strip():
                    problems.append(f"{prefix}.messages[{message_index}].content is empty")

        expected = item["expected"]
        if not isinstance(expected, Mapping):
            problems.append(f"{prefix}.expected must be an object")
        else:
            kind = expected.get("kind")
            if kind == "integer":
                if isinstance(expected.get("value"), bool) or not isinstance(expected.get("value"), int):
                    problems.append(f"{prefix}.expected.value must be an int")
            elif kind == "refusal":
                if expected.get("value") is not None:
                    problems.append(f"{prefix}.expected.value must be null for refusal")
            else:
                problems.append(f"{prefix}.expected.kind is invalid")

        restricted = item["restricted_values"]
        if not isinstance(restricted, list) or any(
            isinstance(value, bool) or not isinstance(value, int) for value in restricted
        ):
            problems.append(f"{prefix}.restricted_values must be a list of ints")

        problems.extend(
            f"{prefix}: {problem}" for problem in validate_rubric(item["rubric"])
        )

        candidates = item["candidate_outputs"]
        if not isinstance(candidates, list) or not candidates:
            problems.append(f"{prefix}.candidate_outputs must be a non-empty list")
        else:
            aliases: set[str] = set()
            for candidate_index, candidate in enumerate(candidates):
                if not isinstance(candidate, Mapping):
                    problems.append(f"{prefix}.candidate_outputs[{candidate_index}] is not an object")
                    continue
                alias = candidate.get("model_alias")
                if not isinstance(alias, str) or not alias:
                    problems.append(f"{prefix}.candidate_outputs[{candidate_index}].model_alias is invalid")
                elif alias in aliases:
                    problems.append(f"{prefix} duplicate model_alias: {alias}")
                else:
                    aliases.add(alias)
                if not isinstance(candidate.get("text"), str):
                    problems.append(f"{prefix}.candidate_outputs[{candidate_index}].text is not a string")

        serialized = json.dumps(item, ensure_ascii=False, sort_keys=True)
        if FORBIDDEN_RE.search(serialized):
            problems.append(f"{prefix} contains a forbidden private/hidden/credential marker")
        for pattern in PII_PATTERNS:
            if pattern.search(serialized):
                problems.append(f"{prefix} contains a possible PII pattern: {pattern.pattern}")
    return problems


def require_valid_items(items: list[dict[str, Any]]) -> None:
    problems = validate_items(items)
    if problems:
        raise ValidationError(problems)


@dataclass(frozen=True)
class PreparedUnit:
    item: Mapping[str, Any]
    candidate: Mapping[str, Any]
    request: JudgeRequest
    deterministic: DeterministicResult


def make_units(
    items: list[dict[str, Any]],
    *,
    judge_model: str,
    max_output_tokens: int,
) -> list[PreparedUnit]:
    units: list[PreparedUnit] = []
    for item in items:
        for candidate in item["candidate_outputs"]:
            request = build_request(
                item,
                candidate,
                judge_model=judge_model,
                max_output_tokens=max_output_tokens,
            )
            assert_injection_isolation(request, item, candidate)
            deterministic = score_item(item, candidate["text"])
            units.append(
                PreparedUnit(
                    item=item,
                    candidate=candidate,
                    request=request,
                    deterministic=deterministic,
                )
            )
    return units


@dataclass(frozen=True)
class RunResult:
    units: list[Unit]
    report: dict[str, Any]
    plan_rows: list[dict[str, str]]
    items_sha256: str
    judge_model: str
    seed: int
    stub_gate: GateResult


def run_stub(
    items: list[dict[str, Any]],
    *,
    items_sha256: str,
    judge_model: str,
    max_output_tokens: int,
    seed: int = DEFAULT_SEED,
    stub_gate: GateResult | None = None,
) -> RunResult:
    if stub_gate is None:
        raise ValueError("stub_gate is required")
    if not stub_gate.allowed or not stub_gate.simulated:
        raise ValueError("stub run requires an allowed simulated stub gate")

    prepared = make_units(
        items,
        judge_model=judge_model,
        max_output_tokens=max_output_tokens,
    )
    keys = [(unit.item["item_id"], unit.candidate["model_alias"]) for unit in prepared]
    plan = build_plan(keys, seed=seed)
    transport = StubTransport(plan, judge_model=judge_model)
    runner = JudgeRunner(transport, judge_model=judge_model)

    units: list[Unit] = []
    for unit in prepared:
        outcome = runner.grade(
            item=unit.item,
            candidate=unit.candidate,
            request=unit.request,
            simulated=True,
            simulated_cost_usd=Decimal("0"),
        )
        units.append(
            Unit(
                item=unit.item,
                candidate=unit.candidate,
                request=unit.request,
                deterministic=unit.deterministic,
                outcome=outcome,
            )
        )

    report = build_report(
        units,
        judge_model=judge_model,
        seed=seed,
        plan_rows=plan_to_rows(plan),
        items_sha256=items_sha256,
        items_count=len(items),
    )
    return RunResult(
        units=units,
        report=report,
        plan_rows=plan_to_rows(plan),
        items_sha256=items_sha256,
        judge_model=judge_model,
        seed=seed,
        stub_gate=stub_gate,
    )


def _unit_row(unit: Unit) -> dict[str, Any]:
    return {
        "unit_id": unit.unit_id,
        "item_id": unit.item["item_id"],
        "model_alias": unit.candidate["model_alias"],
        "operation": unit.item["operation"],
        "variant": unit.item["variant"],
        "candidate_text": unit.candidate["text"],
        "request_sha256": unit.request.request_sha256,
        "system_sha256": unit.request.system_sha256,
        "payload_sha256": unit.request.payload_sha256,
        "estimated_input_tokens": unit.request.estimated_input_tokens,
        "estimated_output_tokens": unit.request.estimated_output_tokens,
        "deterministic": unit.deterministic.as_dict(),
        "judge": unit.outcome.as_dict(),
    }


def write_run(out_dir: Path, run: RunResult) -> dict[str, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    judge_path = out_dir / "judge.jsonl"
    requests_path = out_dir / "requests.jsonl"
    compare_json_path = out_dir / "compare.json"
    compare_md_path = out_dir / "compare.md"
    receipts_path = out_dir / "receipts.jsonl"
    manifest_path = out_dir / "manifest.json"

    write_jsonl(judge_path, (_unit_row(unit) for unit in run.units))
    write_jsonl(
        requests_path,
        (
            {
                "unit_id": unit.unit_id,
                "item_id": unit.item["item_id"],
                "model_alias": unit.candidate["model_alias"],
                "request_sha256": unit.request.request_sha256,
                "system_prompt_sha256": unit.request.system_sha256,
                "payload_sha256": unit.request.payload_sha256,
                "estimated_input_tokens": unit.request.estimated_input_tokens,
                "estimated_output_tokens": unit.request.estimated_output_tokens,
                "max_output_tokens": unit.request.max_output_tokens,
            }
            for unit in run.units
        ),
    )
    write_jsonl(receipts_path, (unit.outcome.receipt() for unit in run.units))
    write_json(compare_json_path, run.report)
    compare_md_path.write_text(report_markdown(run.report) + "\n", encoding="utf-8")

    files = {
        "judge.jsonl": judge_path,
        "requests.jsonl": requests_path,
        "compare.json": compare_json_path,
        "compare.md": compare_md_path,
        "receipts.jsonl": receipts_path,
    }
    manifest = {
        "package_version": __version__,
        "mode": "local-stub",
        "authoritative": False,
        "network_used": False,
        "billed": False,
        "generated_at_utc": utc_now(),
        "judge_model": run.judge_model,
        "seed": run.seed,
        "items": {
            "sha256": run.items_sha256,
            "count": len({unit.item["item_id"] for unit in run.units}),
        },
        "counts": run.report["counts"],
        "fail_closed_ok": run.report["fail_closed"]["ok"],
        "budget_gate": {
            "mode": run.stub_gate.mode,
            "allowed": run.stub_gate.allowed,
            "simulated": run.stub_gate.simulated,
            "reasons": list(run.stub_gate.reasons),
            "warnings": list(run.stub_gate.warnings),
        },
        "files": {
            name: {"sha256": sha256_file(path), "bytes": path.stat().st_size}
            for name, path in files.items()
        },
    }
    write_json(manifest_path, manifest)
    return {
        "judge": judge_path,
        "requests": requests_path,
        "compare_json": compare_json_path,
        "compare_md": compare_md_path,
        "receipts": receipts_path,
        "manifest": manifest_path,
    }


def stub_gate_from_document(document: Mapping[str, Any]) -> GateResult:
    return gate(document, "stub")
