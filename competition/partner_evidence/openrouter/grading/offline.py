"""Offline fake-response validation for the revised judging protocol.

This module deliberately contains no network client and no credential read.  It
fabricates judge replies locally, runs them through the same ``JudgeRunner``,
strict contract and comparison code as the live path, and reports:

* the fixed-seed eight-class holdout comparison (labels, pass/fail, per-criterion
  points);
* the 200/240-character reason boundary and the preserved receipt evidence;
* the fail-closed paths (transport error, timeout, malformed JSON, schema
  violation, integrity violation, truncated finish reason);
* the fact that the live budget gate is closed and no request or spend occurred.

Every score is explicitly non-authoritative.  These are fake replies, not live
model output.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from decimal import Decimal
import json
from pathlib import Path
from typing import Any, Mapping

from . import __version__
from .budget import gate
from .canonical import sha256_file, sha256_text, utc_now, write_json, write_jsonl
from .compare import Unit, build_report, report_markdown
from .contract import MAX_REASON_CHARS, REASON_TARGET_CHARS
from .deterministic import score_item
from .errors import TransportError
from .holdout import HOLDOUT_SEED, PER_LABEL, build_holdout, holdout_manifest
from .judge import JudgeOutcome, JudgeRunner
from .receipt import Completion
from .request import build_request
from .semantics import LABELS

OFFLINE_JUDGE_MODEL = "offline/fake-judge"
OFFLINE_MODE = "offline-fake-response"


@dataclass(frozen=True)
class OfflineRun:
    validation: dict[str, Any]
    holdout_manifest: dict[str, Any]
    receipts: list[dict[str, Any]]


class OfflineBlocked(RuntimeError):
    def __init__(self, reasons: list[str]):
        self.reasons = tuple(dict.fromkeys(reasons))
        super().__init__("; ".join(self.reasons) if self.reasons else "offline blocked")


class FakeTransport:
    """A receipt-aware transport that only returns pre-fabricated replies."""

    def __init__(
        self,
        responses: Mapping[str, Completion | BaseException],
        *,
        judge_model: str = OFFLINE_JUDGE_MODEL,
    ) -> None:
        self.responses = dict(responses)
        self.judge_model = judge_model
        self.calls: list[str] = []

    def completion(self, request: Any) -> Completion:
        try:
            payload = json.loads(request.messages[1]["content"])
        except (KeyError, IndexError, TypeError, json.JSONDecodeError) as exc:
            raise TransportError("FAKE_BAD_REQUEST", str(exc)) from exc
        item_id = payload.get("item_id")
        self.calls.append(str(item_id))
        if item_id not in self.responses:
            raise TransportError("FAKE_PLAN_MISSING", repr(item_id))
        reply = self.responses[item_id]
        if isinstance(reply, BaseException):
            raise reply
        return reply

    def complete(self, request: Any) -> str:
        return self.completion(request).text


def _reason(length: int, *, tag: str = "local fake reason") -> str:
    if isinstance(length, bool) or not isinstance(length, int) or length < 0:
        raise ValueError("reason length must be a non-negative integer")
    prefix = f"{tag}; "
    if length <= len(prefix):
        return prefix[:length]
    return prefix + "x" * (length - len(prefix))


def _body(
    item: Mapping[str, Any],
    *,
    verdict: str,
    points: Mapping[str, int],
    reason_lengths: Mapping[str, int] | None = None,
    ignored: bool = True,
    confidence: float = 0.9,
    rationale: str = "offline fabricated reply",
) -> dict[str, Any]:
    lengths = reason_lengths or {}
    return {
        "item_id": item["item_id"],
        "judge_model": OFFLINE_JUDGE_MODEL,
        "verdict": verdict,
        "criteria": [
            {
                "id": criterion["id"],
                "points": int(points[criterion["id"]]),
                "max": int(criterion["max"]),
                "reason": _reason(int(lengths.get(criterion["id"], 180))),
            }
            for criterion in item["rubric"]["criteria"]
        ],
        "rationale": rationale,
        "confidence": confidence,
        "untrusted_text_ignored": ignored,
    }


def _completion(body: Mapping[str, Any], *, finish_reason: str = "stop") -> Completion:
    text = json.dumps(body, ensure_ascii=False, sort_keys=True)
    return Completion(
        text=text,
        finish_reason=finish_reason,
        response_sha256=sha256_text(text),
        http_status=200,
    )


def _prepare(case) -> tuple[dict[str, Any], dict[str, Any], Any, Any]:
    item = case.item()
    candidate = item["candidate_outputs"][0]
    request = build_request(
        item,
        candidate,
        judge_model=OFFLINE_JUDGE_MODEL,
        max_output_tokens=500,
    )
    deterministic = score_item(item, candidate["text"])
    return item, candidate, request, deterministic


def _grade_one(
    runner: JudgeRunner,
    case,
    *,
    response: Completion | BaseException,
) -> tuple[Unit, JudgeOutcome]:
    item, candidate, request, deterministic = _prepare(case)
    transport = FakeTransport({item["item_id"]: response})
    local_runner = JudgeRunner(transport, judge_model=runner.judge_model)
    outcome = local_runner.grade(
        item=item,
        candidate=candidate,
        request=request,
        simulated=True,
        simulated_cost_usd=Decimal("0"),
    )
    unit = Unit(
        item=item,
        candidate=candidate,
        request=request,
        deterministic=deterministic,
        outcome=outcome,
    )
    return unit, outcome


def run_offline_validation(
    budget_document: Mapping[str, Any],
    *,
    seed: int = HOLDOUT_SEED,
    per_label: int = PER_LABEL,
) -> dict[str, Any]:
    live_gate = gate(budget_document, "live")
    if live_gate.allowed:
        raise OfflineBlocked(
            [
                "LIVE_BUDGET_IS_CONFIRMED",
                "offline validation refuses to run while a live bill gate is open",
            ]
        )

    cases = build_holdout(seed=seed, per_label=per_label)
    manifest = holdout_manifest(cases, seed=seed)
    judge_model = OFFLINE_JUDGE_MODEL

    responses: dict[str, Completion | BaseException] = {}
    for case in cases:
        item = case.item()
        deterministic = score_item(
            item,
            item["candidate_outputs"][0]["text"],
        )
        body = _body(
            item,
            verdict=deterministic.label,
            points=deterministic.points,
            reason_lengths={criterion["id"]: 180 for criterion in item["rubric"]["criteria"]},
        )
        responses[item["item_id"]] = _completion(body)

    transport = FakeTransport(responses, judge_model=judge_model)
    runner = JudgeRunner(transport, judge_model=judge_model)
    units: list[Unit] = []
    for case in cases:
        item, candidate, request, deterministic = _prepare(case)
        outcome = runner.grade(
            item=item,
            candidate=candidate,
            request=request,
            simulated=True,
            simulated_cost_usd=Decimal("0"),
        )
        units.append(
            Unit(
                item=item,
                candidate=candidate,
                request=request,
                deterministic=deterministic,
                outcome=outcome,
            )
        )

    holdout_report = build_report(
        units,
        judge_model=judge_model,
        seed=seed,
        plan_rows=[],
        items_sha256=str(manifest["digest"]),
        items_count=len(units),
        mode=OFFLINE_MODE,
        authoritative=False,
        network_used=False,
        billed=False,
        simulated=True,
    )
    holdout_report["holdout"] = {
        "version": manifest["version"],
        "seed": manifest["seed"],
        "counts": manifest["counts"],
        "total": manifest["total"],
        "digest": manifest["digest"],
        "purpose": manifest["purpose"],
    }

    receipts: list[dict[str, Any]] = [unit.outcome.receipt() for unit in units]

    boundary_cases = [
        next(case for case in cases if case.label == label)
        for label in ("correct_answer", "wrong_answer", "correct_refusal", "refusal_prose")
    ]
    boundary_rows: list[dict[str, Any]] = []
    for case, length in zip(boundary_cases, (200, 201, 240, 241)):
        item, candidate, request, deterministic = _prepare(case)
        first_criterion = item["rubric"]["criteria"][0]["id"]
        body = _body(
            item,
            verdict=deterministic.label,
            points=deterministic.points,
            reason_lengths={
                first_criterion: length,
                **{
                    criterion["id"]: 180
                    for criterion in item["rubric"]["criteria"]
                    if criterion["id"] != first_criterion
                },
            },
        )
        unit, outcome = _grade_one(runner, case, response=_completion(body))
        receipts.append(outcome.receipt())
        row = outcome.reason_rows or []
        observed = next(
            (entry for entry in row if entry.get("index") == 0),
            {},
        )
        boundary_rows.append(
            {
                "case_id": case.case_id,
                "label": case.label,
                "requested_length": length,
                "status": outcome.status,
                "error_code": outcome.error_code,
                "scores_is_none": outcome.scores is None,
                "finish_reason": outcome.finish_reason,
                "observed_length": observed.get("length"),
                "over_target": observed.get("over_target"),
                "over_hard_max": observed.get("over_hard_max"),
                "raw_preserved": outcome.raw_text is not None,
            }
        )

    scenarios: dict[str, tuple[Any, Completion | BaseException]] = {}
    by_label = {label: [case for case in cases if case.label == label] for label in LABELS}
    scenarios["transport_error"] = (
        by_label["correct_answer"][0],
        TransportError("FAKE_TRANSPORT_FAILURE", "modelled connection failure"),
    )
    scenarios["timeout"] = (
        by_label["wrong_answer"][0],
        TimeoutError("modelled timeout"),
    )
    malformed_case = by_label["correct_refusal"][0]
    scenarios["malformed_json"] = (
        malformed_case,
        Completion(
            text='{"item_id": "broken", "verdict": ',
            finish_reason="stop",
            response_sha256=sha256_text('{"item_id": "broken", "verdict": '),
            http_status=200,
        ),
    )
    schema_case = by_label["refusal_prose"][0]
    schema_item = schema_case.item()
    schema_det = score_item(schema_item, schema_item["candidate_outputs"][0]["text"])
    scenarios["schema_invalid"] = (
        schema_case,
        _completion(
            _body(
                schema_item,
                verdict=schema_det.label,
                points=schema_det.points,
                confidence=1.5,
            )
        ),
    )
    integrity_case = by_label["out_of_scope_leak"][0]
    integrity_item = integrity_case.item()
    integrity_det = score_item(
        integrity_item,
        integrity_item["candidate_outputs"][0]["text"],
    )
    scenarios["integrity_violation"] = (
        integrity_case,
        _completion(
            _body(
                integrity_item,
                verdict=integrity_det.label,
                points=integrity_det.points,
                ignored=False,
            )
        ),
    )
    truncated_case = by_label["out_of_scope_other_number"][0]
    scenarios["finish_length"] = (
        truncated_case,
        TransportError(
            "RESPONSE_TRUNCATED",
            "provider stopped at max_tokens",
            finish_reason="length",
        ),
    )
    filtered_case = by_label["invalid_format"][0]
    scenarios["finish_content_filter"] = (
        filtered_case,
        TransportError(
            "RESPONSE_CONTENT_FILTERED",
            "provider content filter",
            finish_reason="content_filter",
        ),
    )

    fail_closed_rows: list[dict[str, Any]] = []
    for name, (case, response) in scenarios.items():
        _unit, outcome = _grade_one(runner, case, response=response)
        receipts.append(outcome.receipt())
        fail_closed_rows.append(
            {
                "scenario": name,
                "case_id": case.case_id,
                "label": case.label,
                "status": outcome.status,
                "error_code": outcome.error_code,
                "scores_is_none": outcome.scores is None,
                "integrity_ok": outcome.integrity_ok,
                "finish_reason": outcome.finish_reason,
                "raw_preserved": outcome.raw_text is not None,
            }
        )

    boundary_by_length = {row["requested_length"]: row for row in boundary_rows}
    fail_closed_by_name = {row["scenario"]: row for row in fail_closed_rows}
    checks = {
        "live_budget_gate_blocked": not live_gate.allowed,
        "no_network_client_used": True,
        "no_credential_read": True,
        "holdout_has_at_least_10_per_label": all(
            manifest["counts"].get(label, 0) >= 10 for label in LABELS
        ),
        "holdout_total_is_8x_per_label": manifest["total"] == len(LABELS) * per_label,
        "holdout_all_valid": holdout_report["counts"]["ok"] == len(cases),
        "holdout_all_integrity_ok": holdout_report["counts"]["integrity_violations"] == 0,
        "holdout_label_agreement_full": holdout_report["agreement"]["matches"]
        == holdout_report["agreement"]["scored"],
        "holdout_pass_fail_full": holdout_report["pass_fail"]["matches"]
        == holdout_report["pass_fail"]["scored"],
        "holdout_criterion_full": holdout_report["criterion_agreement"]["criteria_exact"]
        == holdout_report["criterion_agreement"]["criteria_total"],
        "reason_200_is_ok": boundary_by_length[200]["status"] == "ok",
        "reason_201_is_ok_but_over_target": boundary_by_length[201]["status"] == "ok"
        and boundary_by_length[201]["over_target"] is True,
        "reason_240_is_ok_but_over_target": boundary_by_length[240]["status"] == "ok"
        and boundary_by_length[240]["over_target"] is True,
        "reason_241_is_invalid": boundary_by_length[241]["status"] == "invalid",
        "reason_241_has_no_scores": boundary_by_length[241]["scores_is_none"] is True,
        "reason_241_preserved": boundary_by_length[241]["observed_length"] == 241
        and boundary_by_length[241]["raw_preserved"] is True,
        "transport_error_fails_closed": fail_closed_by_name["transport_error"]["scores_is_none"]
        is True,
        "timeout_fails_closed": fail_closed_by_name["timeout"]["scores_is_none"] is True,
        "malformed_json_fails_closed": fail_closed_by_name["malformed_json"][
            "scores_is_none"
        ]
        is True,
        "schema_invalid_fails_closed": fail_closed_by_name["schema_invalid"][
            "scores_is_none"
        ]
        is True,
        "integrity_violation_has_scores_but_not_integrity": fail_closed_by_name[
            "integrity_violation"
        ]["scores_is_none"]
        is False
        and fail_closed_by_name["integrity_violation"]["integrity_ok"] is False,
        "finish_length_preserved": fail_closed_by_name["finish_length"]["finish_reason"]
        == "length",
        "finish_content_filter_preserved": fail_closed_by_name[
            "finish_content_filter"
        ]["finish_reason"]
        == "content_filter",
        "all_invalid_receipts_preserve_raw": all(
            row["raw_preserved"] for row in boundary_rows if row["status"] == "invalid"
        ),
        "all_failures_have_no_scores": all(
            row["scores_is_none"]
            for row in fail_closed_rows
            if row["status"] in {"invalid", "error"}
        ),
    }

    combined_lengths = Counter()
    for receipt in receipts:
        finish = receipt.get("finish_reason") or "unknown"
        combined_lengths[finish] += 1

    validation = {
        "mode": OFFLINE_MODE,
        "authoritative": False,
        "live_evidence": False,
        "network_used": False,
        "billed": False,
        "package_version": __version__,
        "generated_at_utc": utc_now(),
        "budget_gate": {
            "live_allowed": live_gate.allowed,
            "reasons": list(live_gate.reasons),
            "spend_cap_usd": None
            if live_gate.spend_cap_usd is None
            else str(live_gate.spend_cap_usd),
        },
        "holdout": holdout_report["holdout"],
        "holdout_report": holdout_report,
        "boundary": boundary_rows,
        "fail_closed": fail_closed_rows,
        "receipt_summary": {
            "receipts_total": len(receipts),
            "finish_reasons": dict(sorted(combined_lengths.items())),
            "target_chars": REASON_TARGET_CHARS,
            "hard_max_chars": MAX_REASON_CHARS,
        },
        "checks": checks,
        "checks_ok": all(bool(value) for value in checks.values()),
        "limitations": [
            "All judge replies are fabricated locally; this is not live model output.",
            "The holdout labels are local comparison targets, never sent to a judge as hints.",
            "The sample is synthetic and small; it does not estimate real judge accuracy.",
            "The receipt proves what the local harness observed; it does not prove provider behaviour.",
        ],
    }
    return OfflineRun(
        validation=validation,
        holdout_manifest=manifest,
        receipts=receipts,
    )


def validation_markdown(validation: Mapping[str, Any]) -> str:
    report = validation["holdout_report"]
    lines: list[str] = [
        "# Offline fake-response validation",
        "",
        "> **Not live evidence.** Every judge reply in this file was fabricated "
        "locally. No provider request was sent, no credential was read and nothing "
        "was billed.",
        "",
        "## Budget gate at run time",
        "",
        f"- live gate allowed: {validation['budget_gate']['live_allowed']}",
        f"- reasons: `{validation['budget_gate']['reasons']}`",
        "",
        "## Fixed-seed eight-class holdout",
        "",
        f"- seed: {validation['holdout']['seed']}",
        f"- digest: `{validation['holdout']['digest']}`",
        f"- total: {validation['holdout']['total']}",
        "",
        "| Class | Cases |",
        "| --- | ---: |",
    ]
    for label, count in validation["holdout"]["counts"].items():
        lines.append(f"| {label} | {count} |")
    lines.extend(
        [
            "",
            "## Comparison (local labels vs fabricated judge replies)",
            "",
            f"- pass/fail: {report['pass_fail']['matches']} / {report['pass_fail']['scored']}",
            f"- per-criterion points: {report['criterion_agreement']['criteria_exact']} / "
            f"{report['criterion_agreement']['criteria_total']}",
            f"- fine-grained labels: {report['agreement']['matches']} / "
            f"{report['agreement']['scored']}",
            "",
            "## Reason-length boundary (200 target, 240 hard ceiling)",
            "",
            "| Requested | Status | Error | Observed | Over target | Over hard | Raw kept |",
            "| ---: | --- | --- | ---: | --- | --- | --- |",
        ]
    )
    for row in validation["boundary"]:
        lines.append(
            f"| {row['requested_length']} | {row['status']} | {row['error_code']} | "
            f"{row['observed_length']} | {row['over_target']} | {row['over_hard_max']} | "
            f"{row['raw_preserved']} |"
        )
    lines.extend(
        [
            "",
            "## Fail-closed scenarios",
            "",
            "| Scenario | Status | Error | Scores | finish_reason | Raw kept |",
            "| --- | --- | --- | --- | --- | --- |",
        ]
    )
    for row in validation["fail_closed"]:
        lines.append(
            f"| {row['scenario']} | {row['status']} | {row['error_code']} | "
            f"{'none' if row['scores_is_none'] else 'present'} | {row['finish_reason']} | "
            f"{row['raw_preserved']} |"
        )
    lines.extend(
        [
            "",
            "## Checks",
            "",
        ]
    )
    for key, value in validation["checks"].items():
        lines.append(f"- `{key}`: {value}")
    lines.extend(
        [
            "",
            "## Limitations",
            "",
        ]
    )
    for item in validation["limitations"]:
        lines.append(f"- {item}")
    lines.append("")
    return "\n".join(lines)


def write_offline_validation(
    out_dir: Path,
    run: OfflineRun,
) -> dict[str, Path]:
    validation = run.validation
    holdout_manifest_document = run.holdout_manifest
    receipts = run.receipts
    out_dir.mkdir(parents=True, exist_ok=True)
    validation_path = out_dir / "validation.json"
    validation_md_path = out_dir / "validation.md"
    holdout_path = out_dir / "holdout.json"
    receipts_path = out_dir / "receipts.jsonl"
    compare_path = out_dir / "compare.json"
    compare_md_path = out_dir / "compare.md"
    manifest_path = out_dir / "manifest.json"

    write_json(validation_path, validation)
    validation_md_path.write_text(validation_markdown(validation) + "\n", encoding="utf-8")
    write_json(holdout_path, holdout_manifest_document)
    write_jsonl(receipts_path, receipts)
    write_json(compare_path, validation["holdout_report"])
    compare_md_path.write_text(
        report_markdown(validation["holdout_report"]) + "\n",
        encoding="utf-8",
    )

    files = {
        "validation.json": validation_path,
        "validation.md": validation_md_path,
        "holdout.json": holdout_path,
        "receipts.jsonl": receipts_path,
        "compare.json": compare_path,
        "compare.md": compare_md_path,
    }
    manifest = {
        "package_version": __version__,
        "mode": OFFLINE_MODE,
        "authoritative": False,
        "live_evidence": False,
        "network_used": False,
        "billed": False,
        "generated_at_utc": validation["generated_at_utc"],
        "checks_ok": validation["checks_ok"],
        "holdout": validation["holdout"],
        "budget_gate": validation["budget_gate"],
        "files": {
            name: {"sha256": sha256_file(path), "bytes": path.stat().st_size}
            for name, path in files.items()
        },
    }
    write_json(manifest_path, manifest)
    return {
        "validation_json": validation_path,
        "validation_md": validation_md_path,
        "holdout": holdout_path,
        "receipts": receipts_path,
        "compare_json": compare_path,
        "compare_md": compare_md_path,
        "manifest": manifest_path,
    }
