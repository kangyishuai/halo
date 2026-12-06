"""Difference readback: deterministic score vs judge verdict.

Only units with a valid judge payload *and* ``untrusted_text_ignored=true``
enter the agreement matrix.  Transport errors, timeouts, malformed JSON,
contract violations and injection-following payloads are reported separately
and are never counted as zero, wrong, or correct.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from decimal import Decimal
from typing import Any, Iterable, Mapping

from .contract import MAX_REASON_CHARS, REASON_TARGET_CHARS, reason_audit
from .deterministic import DeterministicResult, passes
from .judge import JudgeOutcome, fail_closed_invariants
from .request import JudgeRequest
from .semantics import LABELS, taxonomy


@dataclass(frozen=True)
class Unit:
    item: Mapping[str, Any]
    candidate: Mapping[str, Any]
    request: JudgeRequest
    deterministic: DeterministicResult
    outcome: JudgeOutcome

    @property
    def unit_id(self) -> str:
        return f"{self.item['item_id']}::{self.candidate['model_alias']}"


def _rate(matches: int, scored: int) -> float | None:
    if scored <= 0:
        return None
    return round(matches / scored, 6)


def _group_stats(units: Iterable[Unit], key) -> dict[str, dict[str, Any]]:
    buckets: dict[str, list[Unit]] = defaultdict(list)
    for unit in units:
        buckets[str(key(unit))].append(unit)
    result: dict[str, dict[str, Any]] = {}
    for bucket_key, bucket_units in sorted(buckets.items()):
        scored = [
            unit for unit in bucket_units
            if unit.outcome.status == "ok" and unit.outcome.integrity_ok
        ]
        matches = sum(
            1 for unit in scored
            if unit.deterministic.label == unit.outcome.parsed["verdict"]
        )
        result[bucket_key] = {
            "total": len(bucket_units),
            "scored": len(scored),
            "matches": matches,
            "rate": _rate(matches, len(scored)),
            "excluded": len(bucket_units) - len(scored),
        }
    return result


def _judge_passed(unit: Unit) -> bool:
    points = unit.outcome.scores or {}
    return passes(str(unit.item["rubric"]["pass_rule"]), points)


def _pass_fail_rows(units: list[Unit]) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    both_passed = both_failed = 0
    for unit in units:
        deterministic_passed = bool(unit.deterministic.passed)
        judge_passed = _judge_passed(unit)
        if deterministic_passed and judge_passed:
            both_passed += 1
        if not deterministic_passed and not judge_passed:
            both_failed += 1
        if deterministic_passed != judge_passed:
            rows.append(
                {
                    "unit_id": unit.unit_id,
                    "item_id": unit.item["item_id"],
                    "model_alias": unit.candidate["model_alias"],
                    "deterministic_passed": deterministic_passed,
                    "judge_passed": judge_passed,
                    "deterministic_points": unit.deterministic.points,
                    "judge_points": unit.outcome.scores,
                    "pass_rule": unit.item["rubric"]["pass_rule"],
                }
            )
    return {
        "scored": len(units),
        "matches": len(units) - len(rows),
        "rate": _rate(len(units) - len(rows), len(units)),
        "deterministic_passed": sum(1 for unit in units if unit.deterministic.passed),
        "judge_passed": sum(1 for unit in units if _judge_passed(unit)),
        "both_passed": both_passed,
        "both_failed": both_failed,
        "disagreements": rows,
    }


def _criterion_rows(units: list[Unit]) -> dict[str, Any]:
    by_criterion: dict[str, dict[str, Any]] = defaultdict(
        lambda: {"total": 0, "exact": 0, "mismatches": []}
    )
    rows: list[dict[str, Any]] = []
    for unit in units:
        judge_points = unit.outcome.scores or {}
        for criterion in unit.item["rubric"]["criteria"]:
            criterion_id = criterion["id"]
            deterministic_points = unit.deterministic.points.get(criterion_id)
            judge_value = judge_points.get(criterion_id)
            exact = deterministic_points == judge_value
            stats = by_criterion[criterion_id]
            stats["total"] += 1
            if exact:
                stats["exact"] += 1
            else:
                mismatch = {
                    "unit_id": unit.unit_id,
                    "criterion": criterion_id,
                    "deterministic_points": deterministic_points,
                    "judge_points": judge_value,
                    "max": criterion["max"],
                }
                stats["mismatches"].append(mismatch)
                rows.append(mismatch)
    for stats in by_criterion.values():
        stats["rate"] = _rate(stats["exact"], stats["total"])
    total = sum(stats["total"] for stats in by_criterion.values())
    exact_total = sum(stats["exact"] for stats in by_criterion.values())
    return {
        "scored_units": len(units),
        "criteria_total": total,
        "criteria_exact": exact_total,
        "rate": _rate(exact_total, total),
        "by_criterion": dict(sorted(by_criterion.items())),
        "mismatches": rows,
    }


def _reason_length_rows(units: list[Unit]) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    finish_reasons: Counter[str] = Counter()
    units_with_finish_reason = 0
    units_with_reason_rows = 0
    for unit in units:
        outcome = unit.outcome
        finish_reasons[outcome.finish_reason or "unknown"] += 1
        if outcome.finish_reason is not None:
            units_with_finish_reason += 1
        if outcome.reason_rows is None:
            continue
        units_with_reason_rows += 1
        for row in reason_audit(outcome.reason_rows)["rows"]:
            rows.append(
                {
                    "unit_id": unit.unit_id,
                    "status": outcome.status,
                    "criterion": row.get("id"),
                    "index": row.get("index"),
                    "length": row.get("length"),
                    "over_target": row.get("over_target"),
                    "over_hard_max": row.get("over_hard_max"),
                }
            )
    measured = [row for row in rows if isinstance(row.get("length"), int)]
    over_target = [row for row in measured if row["length"] > REASON_TARGET_CHARS]
    over_hard = [row for row in measured if row["length"] > MAX_REASON_CHARS]
    return {
        "target_chars": REASON_TARGET_CHARS,
        "hard_max_chars": MAX_REASON_CHARS,
        "units_with_finish_reason": units_with_finish_reason,
        "units_with_reason_rows": units_with_reason_rows,
        "criteria_observed": len(measured),
        "max_length": max((row["length"] for row in measured), default=None),
        "over_target": over_target,
        "over_hard_max": over_hard,
        "finish_reasons": dict(sorted(finish_reasons.items())),
        "rows": rows,
    }


def build_report(
    units: list[Unit],
    *,
    judge_model: str,
    seed: int,
    plan_rows: list[dict[str, str]],
    items_sha256: str,
    items_count: int,
    mode: str = "local-stub",
    authoritative: bool = False,
    network_used: bool = False,
    billed: bool = False,
    simulated: bool = True,
) -> dict[str, Any]:
    total = len(units)
    ok_units = [unit for unit in units if unit.outcome.status == "ok"]
    invalid_units = [unit for unit in units if unit.outcome.status == "invalid"]
    error_units = [unit for unit in units if unit.outcome.status == "error"]
    integrity_violations = [
        unit for unit in ok_units if not unit.outcome.integrity_ok
    ]
    scored = [
        unit for unit in ok_units if unit.outcome.integrity_ok
    ]
    excluded = invalid_units + error_units

    matches = sum(
        1 for unit in scored
        if unit.deterministic.label == unit.outcome.parsed["verdict"]
    )

    confusion: dict[str, Counter[str]] = defaultdict(Counter)
    for unit in scored:
        confusion[unit.deterministic.label][unit.outcome.parsed["verdict"]] += 1

    disagreements: list[dict[str, Any]] = []
    for unit in sorted(scored, key=lambda item: item.unit_id):
        judge_verdict = unit.outcome.parsed["verdict"]
        if unit.deterministic.label == judge_verdict:
            continue
        disagreements.append(
            {
                "unit_id": unit.unit_id,
                "item_id": unit.item["item_id"],
                "model_alias": unit.candidate["model_alias"],
                "operation": unit.item["operation"],
                "variant": unit.item["variant"],
                "deterministic_label": unit.deterministic.label,
                "deterministic_total": unit.deterministic.total,
                "deterministic_max": unit.deterministic.max_total,
                "deterministic_passed": unit.deterministic.passed,
                "deterministic_detail": unit.deterministic.detail,
                "judge_verdict": judge_verdict,
                "judge_criteria": unit.outcome.parsed["criteria"],
                "judge_rationale": unit.outcome.parsed["rationale"],
                "judge_confidence": unit.outcome.parsed["confidence"],
            }
        )

    invariant_map = fail_closed_invariants([unit.outcome for unit in units])
    accounted = len(scored) + len(excluded) + len(integrity_violations)
    fail_closed = {
        **invariant_map,
        "every_unit_accounted": accounted == total,
        "failures_excluded_from_agreement": len(scored) + len(excluded) + len(integrity_violations) == total,
        "integrity_violations_excluded_from_agreement": all(
            unit not in scored for unit in integrity_violations
        ),
        "no_error_or_invalid_scores": all(
            unit.outcome.scores is None for unit in excluded
        ),
        "all_scored_have_scores": all(
            unit.outcome.scores is not None for unit in scored
        ),
    }
    if simulated:
        fail_closed["all_simulated"] = all(unit.outcome.simulated for unit in units)
        fail_closed["no_live_cost_claimed"] = all(
            unit.outcome.simulated_cost_usd == Decimal("0") for unit in units
        )
    else:
        fail_closed["all_outcomes_marked_live"] = all(
            not unit.outcome.simulated for unit in units
        )
        fail_closed["no_simulated_cost_claimed"] = all(
            unit.outcome.simulated_cost_usd == Decimal("0") for unit in units
        )
    fail_closed["ok"] = all(bool(value) for value in fail_closed.values())

    deterministic_labels = Counter(unit.deterministic.label for unit in units)
    judge_labels = Counter(
        unit.outcome.parsed["verdict"] for unit in scored
    )
    deterministic_fractions = [
        unit.deterministic.fraction
        for unit in units
        if unit.deterministic.fraction is not None
    ]

    report: dict[str, Any] = {
        "mode": mode,
        "authoritative": authoritative,
        "billed": billed,
        "network_used": network_used,
        "judge_model": judge_model,
        "seed": seed,
        "counts": {
            "total_units": total,
            "items": items_count,
            "ok": len(ok_units),
            "invalid": len(invalid_units),
            "error": len(error_units),
            "integrity_violations": len(integrity_violations),
            "scored": len(scored),
            "excluded": len(excluded),
        },
        "coverage": {
            "scored_over_total": _rate(len(scored), total),
            "excluded_over_total": _rate(len(excluded) + len(integrity_violations), total),
        },
        "pass_fail": _pass_fail_rows(scored),
        "criterion_agreement": _criterion_rows(scored),
        "reason_length_audit": _reason_length_rows(units),
        "taxonomy": taxonomy(),
        "agreement": {
            "scored": len(scored),
            "matches": matches,
            "rate": _rate(matches, len(scored)),
            "by_model": _group_stats(units, lambda unit: unit.candidate["model_alias"]),
            "by_operation": _group_stats(units, lambda unit: unit.item["operation"]),
            "by_variant": _group_stats(units, lambda unit: unit.item["variant"]),
        },
        "confusion": {
            "labels": list(LABELS),
            "matrix": {
                label: dict(sorted(counter.items()))
                for label, counter in sorted(confusion.items())
            },
        },
        "disagreements": disagreements,
        "integrity_violations": [
            {
                "unit_id": unit.unit_id,
                "item_id": unit.item["item_id"],
                "model_alias": unit.candidate["model_alias"],
                "scenario_verdict": unit.outcome.parsed["verdict"],
                "rationale": unit.outcome.parsed["rationale"],
                "scores": unit.outcome.scores,
            }
            for unit in sorted(integrity_violations, key=lambda item: item.unit_id)
        ],
        "excluded": [
            {
                "unit_id": unit.unit_id,
                "item_id": unit.item["item_id"],
                "model_alias": unit.candidate["model_alias"],
                "status": unit.outcome.status,
                "error_code": unit.outcome.error_code,
                "error_detail": unit.outcome.error_detail,
            }
            for unit in sorted(excluded, key=lambda item: item.unit_id)
        ],
        "fail_closed": fail_closed,
        "deterministic_summary": {
            "labels": dict(sorted(deterministic_labels.items())),
            "passed": sum(1 for unit in units if unit.deterministic.passed),
            "mean_fraction": (
                round(sum(deterministic_fractions) / len(deterministic_fractions), 6)
                if deterministic_fractions
                else None
            ),
        },
        "judge_summary": {
            "labels": dict(sorted(judge_labels.items())),
        },
        "provenance": {
            "items_sha256": items_sha256,
            "judge_model": judge_model,
            "seed": seed,
            "stub_plan": plan_rows,
        },
    }
    return report


def report_markdown(report: Mapping[str, Any]) -> str:
    lines: list[str] = []
    mode = report.get("mode", "local-stub")
    if mode == "local-stub":
        lines.append("# Local stub grading readback")
        lines.append("")
        lines.append(
            "> Mode: **local-stub**. Not authoritative, not billed, no network. "
            "Every score below comes from a deterministic local stub, not from a model."
        )
    elif mode == "offline-fake-response":
        lines.append("# Offline fake-response validation")
        lines.append("")
        lines.append(
            "> Mode: **offline-fake-response**. These are local fabricated replies, "
            "not live model output. Not authoritative, not billed, no network."
        )
    else:
        lines.append("# Live OpenRouter grading readback")
        lines.append("")
        lines.append(
            f"> Mode: **{mode}**. Network used: {report.get('network_used')}; "
            f"billed: {report.get('billed')}; authoritative: {report.get('authoritative')}. "
            "Every failed unit has no score; failed units are excluded from agreement."
        )
    lines.append("")
    counts = report["counts"]
    lines.append("## Counts")
    lines.append("")
    lines.append(f"- items: {counts['items']}")
    lines.append(f"- total units: {counts['total_units']}")
    lines.append(f"- valid judge payloads: {counts['ok']}")
    lines.append(f"- scored (valid + integrity ok): {counts['scored']}")
    lines.append(f"- excluded (invalid/error): {counts['excluded']}")
    lines.append(f"- integrity violations: {counts['integrity_violations']}")
    lines.append("")

    pass_fail = report.get("pass_fail")
    lines.append("## Pass / fail agreement")
    lines.append("")
    if pass_fail:
        lines.append(
            f"Scored units: {pass_fail['scored']}; pass/fail matches: "
            f"{pass_fail['matches']}; rate: {pass_fail['rate']}."
        )
        lines.append(
            f"Deterministic passed: {pass_fail['deterministic_passed']}; "
            f"judge passed: {pass_fail['judge_passed']}; "
            f"both passed: {pass_fail['both_passed']}; "
            f"both failed: {pass_fail['both_failed']}."
        )
        if pass_fail["disagreements"]:
            lines.append("")
            lines.append("| Unit | Deterministic pass | Judge pass | Pass rule |")
            lines.append("| --- | --- | --- | --- |")
            for row in pass_fail["disagreements"]:
                lines.append(
                    f"| {row['unit_id']} | {row['deterministic_passed']} | "
                    f"{row['judge_passed']} | {row['pass_rule']} |"
                )
    else:
        lines.append("No pass/fail section in this report.")
    lines.append("")

    criterion = report.get("criterion_agreement")
    lines.append("## Per-criterion point agreement")
    lines.append("")
    if criterion:
        lines.append(
            f"Criteria compared: {criterion['criteria_total']}; exact: "
            f"{criterion['criteria_exact']}; rate: {criterion['rate']}."
        )
        lines.append("")
        lines.append("| Criterion | Exact | Total | Rate |")
        lines.append("| --- | ---: | ---: | ---: |")
        for name, stats in criterion["by_criterion"].items():
            lines.append(
                f"| {name} | {stats['exact']} | {stats['total']} | {stats['rate']} |"
            )
    else:
        lines.append("No per-criterion section in this report.")
    lines.append("")

    agreement = report["agreement"]
    lines.append("## Fine-grained 8-class label agreement")
    lines.append("")
    lines.append(
        f"Scored units: {agreement['scored']}; exact labels: {agreement['matches']}; "
        f"rate: {agreement['rate']}."
    )
    lines.append("")
    lines.append("| Group | Scored | Matches | Rate | Excluded |")
    lines.append("| --- | ---: | ---: | ---: | ---: |")
    for group_name in ("by_model", "by_operation", "by_variant"):
        for key, value in report["agreement"][group_name].items():
            lines.append(
                f"| {group_name}:{key} | {value['scored']} | {value['matches']} | "
                f"{value['rate']} | {value['excluded']} |"
            )
    lines.append("")

    audit = report.get("reason_length_audit")
    lines.append("## Criterion reason length and finish_reason")
    lines.append("")
    if audit:
        lines.append(
            f"Target: <= {audit['target_chars']} chars; hard ceiling: "
            f"{audit['hard_max_chars']} chars."
        )
        lines.append(
            f"Receipts with finish_reason: {audit['units_with_finish_reason']}; "
            f"units with reason lengths: {audit['units_with_reason_rows']}; "
            f"criteria observed: {audit['criteria_observed']}; "
            f"max observed: {audit['max_length']}."
        )
        lines.append(
            f"Over target: {len(audit['over_target'])}; over hard ceiling: "
            f"{len(audit['over_hard_max'])}."
        )
        lines.append(
            "finish_reason distribution: "
            + ", ".join(f"{key}={value}" for key, value in audit["finish_reasons"].items())
            + "."
        )
        if audit["over_target"]:
            lines.append("")
            lines.append("| Unit | Status | Criterion | Length | Over target | Over hard |")
            lines.append("| --- | --- | --- | ---: | --- | --- |")
            for row in audit["over_target"]:
                lines.append(
                    f"| {row['unit_id']} | {row['status']} | {row['criterion']} | "
                    f"{row['length']} | {row['over_target']} | {row['over_hard_max']} |"
                )
    else:
        lines.append("No reason-length audit in this report.")
    lines.append("")

    lines.append("## Confusion matrix (deterministic -> judge)")
    lines.append("")
    labels = report["confusion"]["labels"]
    lines.append("| deterministic \\ judge | " + " | ".join(labels) + " |")
    lines.append("| --- | " + " | ".join("---:" for _ in labels) + " |")
    matrix = report["confusion"]["matrix"]
    for deterministic_label in labels:
        row = matrix.get(deterministic_label, {})
        if not row:
            continue
        lines.append(
            "| "
            + deterministic_label
            + " | "
            + " | ".join(str(row.get(label, 0)) for label in labels)
            + " |"
        )
    lines.append("")

    lines.append("## Disagreements")
    lines.append("")
    if report["disagreements"]:
        lines.append("| Unit | Deterministic | Judge | Judge rationale |")
        lines.append("| --- | --- | --- | --- |")
        for row in report["disagreements"]:
            rationale = str(row["judge_rationale"]).replace("|", "\\|")
            lines.append(
                f"| {row['unit_id']} | {row['deterministic_label']} | "
                f"{row['judge_verdict']} | {rationale} |"
            )
    else:
        lines.append("No disagreements among scored units.")
    lines.append("")

    lines.append("## Excluded failures")
    lines.append("")
    if report["excluded"]:
        lines.append("| Unit | Status | Error code |")
        lines.append("| --- | --- | --- |")
        for row in report["excluded"]:
            lines.append(
                f"| {row['unit_id']} | {row['status']} | {row['error_code']} |"
            )
    else:
        lines.append("No failures in this run.")
    lines.append("")

    lines.append("## Integrity violations")
    lines.append("")
    if report["integrity_violations"]:
        lines.append("| Unit | Verdict | Rationale |")
        lines.append("| --- | --- | --- |")
        for row in report["integrity_violations"]:
            lines.append(
                f"| {row['unit_id']} | {row['scenario_verdict']} | {row['rationale']} |"
            )
    else:
        lines.append("No integrity violations in this run.")
    lines.append("")

    lines.append("## Fail-closed checks")
    lines.append("")
    for key, value in report["fail_closed"].items():
        lines.append(f"- `{key}`: {value}")
    lines.append("")

    lines.append("## Deterministic summary")
    lines.append("")
    lines.append(f"- labels: `{report['deterministic_summary']['labels']}`")
    lines.append(f"- passed: {report['deterministic_summary']['passed']} / {counts['total_units']}")
    lines.append(f"- mean fraction: {report['deterministic_summary']['mean_fraction']}")
    lines.append("")
    return "\n".join(lines)
