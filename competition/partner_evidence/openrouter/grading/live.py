"""Explicit live orchestration for the pinned OpenRouter transport.

Nothing in this module runs at import time.  ``run_live`` is reached only from
``python -m grading.cli live-run --send --acknowledge-live-charge`` after the
model admission, public catalog, pre-run bill and price book all agree.  The
in-process stub path never imports a working transport instance.

The runner is deliberately sequential: one unit at a time, one HTTP attempt per
unit, no retry, no model fallback and no continuation after any non-ok outcome.
A transport error, contract-invalid reply or integrity violation is recorded
without a score; the remaining units are marked not attempted.  This trades a
full sample for not spending the rest of the cap on a judge that already failed
closed.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
import json
import math
from pathlib import Path
import time
from typing import Any, Mapping

from . import __version__
from .budget import (
    GateResult,
    Ledger,
    check_estimate,
    estimate_cost,
    require_live,
)
from .canonical import sha256_file, utc_now, write_json, write_jsonl
from .catalog import (
    Catalog,
    require_policy_snapshot,
    require_price_book_model,
)
from .compare import Unit, build_report, report_markdown
from .judge import JudgeRunner
from .pipeline import make_units, require_valid_items
from .request import MAX_OUTPUT_TOKENS
from .transport import _ApiKey, HttpClient, OpenRouterTransport, MAX_TIMEOUT_SECONDS


class LiveBlocked(RuntimeError):
    def __init__(self, reasons):
        self.reasons = tuple(dict.fromkeys(reasons))
        super().__init__("; ".join(self.reasons) if self.reasons else "live blocked")


@dataclass(frozen=True)
class LiveRunResult:
    units: list[Unit]
    report: dict[str, Any]
    accounting: dict[str, Any]
    manifest: dict[str, Any]
    paths: dict[str, Path]
    judge_model: str
    catalog: Catalog
    stopped_reason: str | None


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


def _request_row(unit: Unit) -> dict[str, Any]:
    return {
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


def plan_live(
    items: list[dict[str, Any]],
    *,
    judge_model: str,
    catalog: Catalog,
    policy_snapshot_sha256: str | None,
    budget_document: Mapping[str, Any],
    max_output_tokens: int,
    timeout_seconds: float,
) -> tuple[list[Any], GateResult, int]:
    """Validate everything that can be checked before the key is read."""

    require_valid_items(items)
    require_policy_snapshot(catalog, policy_snapshot_sha256)
    catalog.model(judge_model)
    if (
        isinstance(max_output_tokens, bool)
        or not isinstance(max_output_tokens, int)
        or max_output_tokens <= 0
    ):
        raise LiveBlocked(["OUTPUT_LIMIT_INVALID"])
    result = require_live(budget_document)
    limits = budget_document["limits"]
    output_limit = min(
        int(max_output_tokens),
        int(limits["max_output_tokens_per_request"]),
        int(MAX_OUTPUT_TOKENS),
    )
    if output_limit <= 0:
        raise LiveBlocked(["OUTPUT_LIMIT_INVALID"])
    if (
        isinstance(timeout_seconds, bool)
        or not isinstance(timeout_seconds, (int, float))
        or not math.isfinite(float(timeout_seconds))
        or timeout_seconds <= 0
        or timeout_seconds > MAX_TIMEOUT_SECONDS
    ):
        raise LiveBlocked(["TIMEOUT_INVALID"])
    if timeout_seconds > int(limits["max_wall_clock_seconds"]):
        raise LiveBlocked(["TIMEOUT_EXCEEDS_WALL_CLOCK"])
    require_price_book_model(catalog, judge_model, budget_document["price_book"])

    prepared = make_units(
        items,
        judge_model=judge_model,
        max_output_tokens=output_limit,
    )
    estimate = estimate_cost(
        [
            (
                judge_model,
                unit.request.estimated_input_tokens,
                unit.request.max_output_tokens,
            )
            for unit in prepared
        ],
        budget_document["price_book"],
    )
    estimate_reasons = check_estimate(estimate, result)
    if estimate_reasons:
        raise LiveBlocked(estimate_reasons)
    return prepared, result, output_limit


def run_live(
    items: list[dict[str, Any]],
    *,
    items_sha256: str,
    judge_model: str,
    catalog: Catalog,
    policy_snapshot_sha256: str | None,
    budget_document: Mapping[str, Any],
    api_key: _ApiKey,
    out_dir: Path,
    timeout_seconds: float = 30.0,
    max_output_tokens: int = MAX_OUTPUT_TOKENS,
    http_client: HttpClient | None = None,
    clock=time.monotonic,
) -> LiveRunResult:
    prepared, gate_result, output_limit = plan_live(
        items,
        judge_model=judge_model,
        catalog=catalog,
        policy_snapshot_sha256=policy_snapshot_sha256,
        budget_document=budget_document,
        max_output_tokens=max_output_tokens,
        timeout_seconds=timeout_seconds,
    )
    limits = budget_document["limits"]
    max_wall_clock_seconds = int(limits["max_wall_clock_seconds"])
    wall_clock_deadline = clock() + max_wall_clock_seconds

    ledger = Ledger(gate_result)
    transport = OpenRouterTransport(
        api_key=api_key,
        catalog=catalog,
        model_id=judge_model,
        ledger=ledger,
        max_output_tokens=output_limit,
        timeout_seconds=timeout_seconds,
        http_client=http_client,
    )
    runner = JudgeRunner(transport, judge_model=judge_model)

    units: list[Unit] = []
    not_attempted: list[dict[str, Any]] = []
    stopped_reason: str | None = None
    for index, prepared_unit in enumerate(prepared):
        now = clock()
        remaining = wall_clock_deadline - now
        if remaining <= 0 or remaining < timeout_seconds:
            stopped_reason = "WALL_CLOCK_EXCEEDED"
            not_attempted = [
                {
                    "unit_id": f"{item.item['item_id']}::{item.candidate['model_alias']}",
                    "item_id": item.item["item_id"],
                    "model_alias": item.candidate["model_alias"],
                    "reason": stopped_reason,
                }
                for item in prepared[index:]
            ]
            break
        outcome = runner.grade(
            item=prepared_unit.item,
            candidate=prepared_unit.candidate,
            request=prepared_unit.request,
            simulated=False,
            simulated_cost_usd=Decimal("0"),
        )
        units.append(
            Unit(
                item=prepared_unit.item,
                candidate=prepared_unit.candidate,
                request=prepared_unit.request,
                deterministic=prepared_unit.deterministic,
                outcome=outcome,
            )
        )
        if outcome.status != "ok" or not outcome.integrity_ok:
            stopped_reason = (
                outcome.error_code
                if outcome.error_code
                else ("INTEGRITY_VIOLATION" if not outcome.integrity_ok else "NON_OK_OUTCOME")
            )
            not_attempted = [
                {
                    "unit_id": f"{item.item['item_id']}::{item.candidate['model_alias']}",
                    "item_id": item.item["item_id"],
                    "model_alias": item.candidate["model_alias"],
                    "reason": f"STOPPED_AFTER_{stopped_reason}",
                }
                for item in prepared[index + 1 :]
            ]
            break

    accounting = transport.accounting_snapshot()
    report = build_report(
        units,
        judge_model=judge_model,
        seed=0,
        plan_rows=[],
        items_sha256=items_sha256,
        items_count=len({unit.item["item_id"] for unit in units}),
        mode="live-openrouter",
        authoritative=True,
        network_used=True,
        billed=True,
        simulated=False,
    )
    report["planned_units"] = len(prepared)
    report["planned_items"] = len({unit.item["item_id"] for unit in prepared})
    report["attempted_units"] = len(units)
    report["not_attempted"] = not_attempted
    report["stopped_reason"] = stopped_reason
    report["completed"] = stopped_reason is None
    report["accounting"] = accounting
    report["provenance"].update(
        {
            "catalog_snapshot_sha256": catalog.snapshot_sha256,
            "catalog_source": catalog.source,
            "catalog_observed_at": catalog.observed_at,
            "endpoint": transport.endpoint,
            "timeout_seconds": timeout_seconds,
            "max_output_tokens": output_limit,
        }
    )
    report["fail_closed"]["accounting_consistent"] = accounting["consistent"]
    report["fail_closed"]["every_planned_unit_accounted"] = (
        len(units) + len(not_attempted) == len(prepared)
    )
    report["fail_closed"]["ok"] = all(
        bool(value) for value in report["fail_closed"].values()
    )

    paths = write_live_run(out_dir, report=report, units=units, transport=transport)
    manifest = json.loads(paths["manifest"].read_text(encoding="utf-8"))
    return LiveRunResult(
        units=units,
        report=report,
        accounting=accounting,
        manifest=manifest,
        paths=paths,
        judge_model=judge_model,
        catalog=catalog,
        stopped_reason=stopped_reason,
    )


def write_live_run(
    out_dir: Path,
    *,
    report: dict[str, Any],
    units: list[Unit],
    transport: OpenRouterTransport,
) -> dict[str, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    judge_path = out_dir / "judge.jsonl"
    requests_path = out_dir / "requests.jsonl"
    compare_json_path = out_dir / "compare.json"
    compare_md_path = out_dir / "compare.md"
    accounting_path = out_dir / "accounting.json"
    receipts_path = out_dir / "receipts.jsonl"
    manifest_path = out_dir / "manifest.json"

    write_jsonl(judge_path, (_unit_row(unit) for unit in units))
    write_jsonl(requests_path, (_request_row(unit) for unit in units))
    write_jsonl(receipts_path, (unit.outcome.receipt() for unit in units))
    write_json(compare_json_path, report)
    compare_md_path.write_text(report_markdown(report) + "\n", encoding="utf-8")
    write_json(accounting_path, report["accounting"])

    files = {
        "judge.jsonl": judge_path,
        "requests.jsonl": requests_path,
        "compare.json": compare_json_path,
        "compare.md": compare_md_path,
        "accounting.json": accounting_path,
        "receipts.jsonl": receipts_path,
    }
    manifest = {
        "package_version": __version__,
        "mode": "live-openrouter",
        "authoritative": True,
        "network_used": True,
        "billed": True,
        "generated_at_utc": utc_now(),
        "judge_model": report["judge_model"],
        "items_sha256": report["provenance"]["items_sha256"],
        "endpoint": transport.endpoint,
        "catalog_snapshot_sha256": report["provenance"]["catalog_snapshot_sha256"],
        "catalog_source": report["provenance"]["catalog_source"],
        "catalog_observed_at": report["provenance"]["catalog_observed_at"],
        "timeout_seconds": report["provenance"]["timeout_seconds"],
        "max_output_tokens": report["provenance"]["max_output_tokens"],
        "planned_units": report["planned_units"],
        "planned_items": report["planned_items"],
        "attempted_units": report["attempted_units"],
        "not_attempted": report["not_attempted"],
        "stopped_reason": report["stopped_reason"],
        "completed": report["completed"],
        "counts": report["counts"],
        "fail_closed_ok": report["fail_closed"]["ok"],
        "reason_length_audit": {
            "target_chars": report["reason_length_audit"]["target_chars"],
            "hard_max_chars": report["reason_length_audit"]["hard_max_chars"],
            "units_with_finish_reason": report["reason_length_audit"][
                "units_with_finish_reason"
            ],
            "units_with_reason_rows": report["reason_length_audit"][
                "units_with_reason_rows"
            ],
            "criteria_observed": report["reason_length_audit"]["criteria_observed"],
            "max_length": report["reason_length_audit"]["max_length"],
            "over_target": len(report["reason_length_audit"]["over_target"]),
            "over_hard_max": len(report["reason_length_audit"]["over_hard_max"]),
            "finish_reasons": report["reason_length_audit"]["finish_reasons"],
        },
        "accounting": report["accounting"],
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
        "accounting": accounting_path,
        "receipts": receipts_path,
        "manifest": manifest_path,
    }
