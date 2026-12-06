"""Local CLI for the grading preparation.

Commands:

* ``validate``    — check data, policy, budget and request construction;
* ``stub-run``    — run all units through the deterministic local stub;
* ``budget-check``— print the live or stub gate result;
* ``catalog-check``— show whether the pinned public catalog is confirmed;
* ``live-run``    — send a live run only with both explicit flags and every
                    catalog/bill/key gate satisfied; otherwise refuse;
* ``offline-check``— run the fixed-seed eight-class holdout through fabricated
                    local replies; never sends a request or reads a key;
* ``audit-first-round``— read the 2026-12-02 receipts and report pass/fail,
                    per-criterion points, labels, reason lengths and
                    finish_reason availability without replaying anything;
* ``selftest``    — run the local test suite.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import unittest
from typing import Any, Sequence

from .budget import BudgetBlocked, gate, load_budget
from .canonical import sha256_file
from .catalog import (
    CatalogBlocked,
    CatalogError,
    load_catalog,
    require_policy_snapshot,
)
from .live import LiveBlocked, plan_live, run_live
from .first_round import audit_first_round, write_first_round_audit
from .item_source import ITEMS_PATH, verified_items_path
from .offline import (
    OfflineBlocked,
    run_offline_validation,
    write_offline_validation,
)
from .model_policy import (
    audit_negative_examples,
    load_models,
    parse_models_document,
    select,
    selection_to_dict,
)
from .pipeline import (
    ValidationError,
    make_units,
    load_items,
    require_valid_items,
    run_stub,
    stub_gate_from_document,
    write_run,
)
from .transport import (
    DEFAULT_TIMEOUT_SECONDS,
    ApiKeyError,
    read_api_key_from_env,
)

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PACKAGE_ROOT / "data"
MODELS_PATH = DATA_DIR / "models.json"
BUDGET_PATH = DATA_DIR / "budget.json"
CATALOG_PATH = DATA_DIR / "openrouter_catalog.json"


def _print(value: Any) -> None:
    print(json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2))


def _stub_judge_model(models_document: dict[str, Any]) -> str:
    selection = select(models_document, "stub")
    judges = [
        admission.model_id
        for admission in selection.approved
        if admission.role == "judge"
    ]
    if not judges:
        raise SystemExit("no stub judge admitted; check data/models.json")
    return sorted(judges)[0]


def _load_inputs(items_path: Path) -> tuple[dict[str, Any], Any, list[dict[str, Any]], dict[str, Any]]:
    models_document = json.loads(MODELS_PATH.read_text(encoding="utf-8"))
    policy, _ = load_models(MODELS_PATH)
    items = load_items(verified_items_path(items_path))
    budget_document = load_budget(BUDGET_PATH)
    return models_document, policy, items, budget_document


def cmd_validate(args: argparse.Namespace) -> int:
    models_document, policy, items, budget_document = _load_inputs(args.items)
    require_valid_items(items)
    stub_selection = select(models_document, "stub")
    live_selection = select(models_document, "live")
    stub_judge = _stub_judge_model(models_document)
    prepared = make_units(
        items,
        judge_model=stub_judge,
        max_output_tokens=policy.max_output_tokens,
    )
    negative_examples = audit_negative_examples(models_document)
    try:
        catalog_summary = load_catalog(CATALOG_PATH).summary()
    except CatalogError as exc:
        catalog_summary = {
            "verified": False,
            "reasons": [f"CATALOG_MALFORMED:{exc}"],
        }
    payload = {
        "ok": all(example["ok"] for example in negative_examples),
        "package": "openrouter-probe",
        "items": len(items),
        "units": len(prepared),
        "items_sha256": sha256_file(args.items),
        "policy": {
            "version": policy.policy_version,
            "catalog_snapshot_sha256": policy.catalog_snapshot_sha256,
            "min_context_window": policy.min_context_window,
            "max_output_tokens": policy.max_output_tokens,
            "decision": policy.decision,
            "decision_reason": policy.decision_reason,
        },
        "selection": {
            "stub": selection_to_dict(stub_selection),
            "live": selection_to_dict(live_selection),
        },
        "budget": {
            "live": gate(budget_document, "live").reasons,
            "stub_allowed": gate(budget_document, "stub").allowed,
        },
        "catalog": catalog_summary,
        "negative_examples": negative_examples,
        "requests": {
            "count": len(prepared),
            "max_estimated_input_tokens": max(
                unit.request.estimated_input_tokens for unit in prepared
            ),
            "max_estimated_output_tokens": max(
                unit.request.estimated_output_tokens for unit in prepared
            ),
            "estimated_input_tokens_total": sum(
                unit.request.estimated_input_tokens for unit in prepared
            ),
            "estimated_output_tokens_total": sum(
                unit.request.estimated_output_tokens for unit in prepared
            ),
            "cost_requires_confirmed_price_book": True,
        },
    }
    _print(payload)
    return 0 if payload["ok"] else 1


def cmd_stub_run(args: argparse.Namespace) -> int:
    models_document, policy, items, budget_document = _load_inputs(args.items)
    require_valid_items(items)
    stub_judge = _stub_judge_model(models_document)
    stub_gate = stub_gate_from_document(budget_document)
    if not stub_gate.allowed:
        _print({"ok": False, "reason": "stub gate blocked", "reasons": list(stub_gate.reasons)})
        return 2
    run = run_stub(
        items,
        items_sha256=sha256_file(args.items),
        judge_model=stub_judge,
        max_output_tokens=policy.max_output_tokens,
        seed=args.seed,
        stub_gate=stub_gate,
    )
    paths = write_run(Path(args.out), run)
    summary = {
        "ok": run.report["fail_closed"]["ok"],
        "mode": run.report["mode"],
        "authoritative": run.report["authoritative"],
        "judge_model": run.judge_model,
        "seed": run.seed,
        "counts": run.report["counts"],
        "agreement": {
            "scored": run.report["agreement"]["scored"],
            "matches": run.report["agreement"]["matches"],
            "rate": run.report["agreement"]["rate"],
        },
        "fail_closed": run.report["fail_closed"],
        "out": {name: str(path) for name, path in paths.items()},
    }
    _print(summary)
    return 0 if run.report["fail_closed"]["ok"] else 1


def cmd_budget_check(args: argparse.Namespace) -> int:
    budget_document = load_budget(BUDGET_PATH)
    result = gate(budget_document, args.mode)
    _print(
        {
            "mode": result.mode,
            "allowed": result.allowed,
            "simulated": result.simulated,
            "reasons": list(result.reasons),
            "warnings": list(result.warnings),
            "request_cap": result.request_cap,
            "spend_cap_usd": None if result.spend_cap_usd is None else str(result.spend_cap_usd),
            "balance_usd": None if result.balance_usd is None else str(result.balance_usd),
            "price_book_digest": result.price_book_digest,
        }
    )
    return 0 if result.allowed else 2


def _blocked(stage: str, reasons: list[str], **extra: Any) -> int:
    payload: dict[str, Any] = {
        "ok": False,
        "blocked": True,
        "stage": stage,
        "reasons": sorted(set(reasons)),
    }
    payload.update(extra)
    _print(payload)
    return 20


def cmd_catalog_check(_args: argparse.Namespace) -> int:
    try:
        catalog = load_catalog(CATALOG_PATH)
    except CatalogError as exc:
        _print({"ok": False, "stage": "catalog", "reasons": [f"CATALOG_MALFORMED:{exc}"]})
        return 2
    _print({"ok": catalog.verified, **catalog.summary()})
    return 0 if catalog.verified else 2


def cmd_live_run(args: argparse.Namespace) -> int:
    models_document = json.loads(MODELS_PATH.read_text(encoding="utf-8"))
    policy, _ = parse_models_document(models_document)
    selection = select(models_document, "live")
    approved = [
        admission.model_id
        for admission in selection.approved
        if admission.role == "judge"
    ]
    if not approved:
        return _blocked(
            "model-selection",
            sorted(
                {
                    reason
                    for admission in selection.rejected
                    for reason in admission.reasons
                }
            ),
            selection=selection_to_dict(selection),
        )

    # Explicit invocation is checked before the catalog, bill or key is read.
    if not args.send or not args.acknowledge_live_charge:
        return _blocked(
            "explicit-invocation",
            ["EXPLICIT_SEND_REQUIRED", "LIVE_CHARGE_ACK_REQUIRED"],
            note=(
                "A live request is sent only with both --send and "
                "--acknowledge-live-charge, after model, catalog, bill and price "
                "book agree. No request was sent and no key was read."
            ),
        )

    if args.judge_model:
        if args.judge_model not in approved:
            return _blocked(
                "model-selection",
                [f"JUDGE_MODEL_NOT_ADMITTED:{args.judge_model}"],
            )
        judge_model = args.judge_model
    elif len(approved) == 1:
        judge_model = approved[0]
    else:
        return _blocked(
            "model-selection",
            ["MULTIPLE_LIVE_JUDGES_REQUIRE_EXPLICIT_CHOICE"],
            approved=approved,
        )

    try:
        catalog = load_catalog(CATALOG_PATH)
    except CatalogError as exc:
        return _blocked("catalog", [f"CATALOG_MALFORMED:{exc}"])
    if not catalog.verified:
        return _blocked("catalog", list(catalog.reasons), catalog=catalog.summary())

    try:
        require_policy_snapshot(catalog, policy.catalog_snapshot_sha256)
    except CatalogBlocked as exc:
        return _blocked("catalog", list(exc.reasons))

    budget_document = load_budget(BUDGET_PATH)
    result = gate(budget_document, "live")
    if not result.allowed:
        return _blocked(
            "pre-run-bill",
            list(result.reasons),
            budget_gate={
                "allowed": result.allowed,
                "request_cap": result.request_cap,
                "spend_cap_usd": None if result.spend_cap_usd is None else str(result.spend_cap_usd),
                "balance_usd": None if result.balance_usd is None else str(result.balance_usd),
            },
        )

    items = load_items(verified_items_path(args.items))
    try:
        _prepared, _gate, output_limit = plan_live(
            items,
            judge_model=judge_model,
            catalog=catalog,
            policy_snapshot_sha256=policy.catalog_snapshot_sha256,
            budget_document=budget_document,
            max_output_tokens=policy.max_output_tokens,
            timeout_seconds=args.timeout_seconds,
        )
    except (LiveBlocked, CatalogBlocked, ValidationError, BudgetBlocked) as exc:
        reasons = getattr(exc, "reasons", None) or getattr(exc, "problems", None) or [str(exc)]
        return _blocked("pre-flight", list(reasons))

    # Only now, after every non-credential gate has passed, read the one key.
    try:
        api_key = read_api_key_from_env()
    except ApiKeyError as exc:
        return _blocked("credential", [exc.code], detail=exc.detail)

    out_dir = Path(args.out)
    try:
        run = run_live(
            items,
            items_sha256=sha256_file(args.items),
            judge_model=judge_model,
            catalog=catalog,
            policy_snapshot_sha256=policy.catalog_snapshot_sha256,
            budget_document=budget_document,
            api_key=api_key,
            out_dir=out_dir,
            timeout_seconds=args.timeout_seconds,
            max_output_tokens=output_limit,
            http_client=None,
        )
    except (LiveBlocked, CatalogBlocked, BudgetBlocked) as exc:
        reasons = getattr(exc, "reasons", None) or [str(exc)]
        return _blocked("pre-flight", list(reasons))
    _print(
        {
            "ok": run.report["fail_closed"]["ok"],
            "mode": run.report["mode"],
            "network_used": run.report["network_used"],
            "billed": run.report["billed"],
            "authoritative": run.report["authoritative"],
            "judge_model": run.judge_model,
            "planned_units": run.report["planned_units"],
            "attempted_units": run.report["attempted_units"],
            "stopped_reason": run.stopped_reason,
            "completed": run.stopped_reason is None,
            "counts": run.report["counts"],
            "accounting": {
                "estimated_cost_usd": run.accounting["estimated_cost_usd"],
                "settled_cost_usd": run.accounting["settled_cost_usd"],
                "ledger_spent_usd": run.accounting["ledger_spent_usd"],
                "consistent": run.accounting["consistent"],
            },
            "out": {name: str(path) for name, path in run.paths.items()},
        }
    )
    return 0 if run.report["fail_closed"]["ok"] and run.stopped_reason is None else 1


def cmd_offline_check(args: argparse.Namespace) -> int:
    budget_document = load_budget(BUDGET_PATH)
    try:
        run = run_offline_validation(
            budget_document,
            seed=args.seed,
            per_label=args.per_label,
        )
    except OfflineBlocked as exc:
        _print({"ok": False, "stage": "budget-gate", "reasons": list(exc.reasons)})
        return 20
    paths = write_offline_validation(Path(args.out), run)
    validation = run.validation
    _print(
        {
            "ok": validation["checks_ok"],
            "mode": validation["mode"],
            "authoritative": validation["authoritative"],
            "live_evidence": validation["live_evidence"],
            "network_used": validation["network_used"],
            "billed": validation["billed"],
            "budget_gate": validation["budget_gate"],
            "holdout": validation["holdout"],
            "counts": validation["holdout_report"]["counts"],
            "pass_fail": {
                "matches": validation["holdout_report"]["pass_fail"]["matches"],
                "scored": validation["holdout_report"]["pass_fail"]["scored"],
            },
            "criterion": {
                "exact": validation["holdout_report"]["criterion_agreement"][
                    "criteria_exact"
                ],
                "total": validation["holdout_report"]["criterion_agreement"][
                    "criteria_total"
                ],
            },
            "labels": {
                "matches": validation["holdout_report"]["agreement"]["matches"],
                "scored": validation["holdout_report"]["agreement"]["scored"],
            },
            "checks": validation["checks"],
            "out": {name: str(path) for name, path in paths.items()},
        }
    )
    return 0 if validation["checks_ok"] else 1


def cmd_audit_first_round(args: argparse.Namespace) -> int:
    audit = audit_first_round(Path(args.evidence))
    paths = write_first_round_audit(Path(args.out), audit)
    _print(
        {
            "ok": audit["checks_ok"],
            "mode": audit["mode"],
            "live_evidence": audit["live_evidence"],
            "replayed": audit["replayed"],
            "new_requests": audit["new_requests"],
            "scope": audit["scope"],
            "pass_fail": audit["pass_fail"],
            "criterion": {
                "exact": audit["criterion"]["criteria_exact"],
                "total": audit["criterion"]["criteria_total"],
            },
            "labels": {
                "matches": audit["labels"]["matches"],
                "scored": audit["labels"]["scored"],
            },
            "reason_lengths": {
                "auditable_rows": audit["reason_lengths"]["auditable_criteria_rows"],
                "over_200": len(audit["reason_lengths"]["over_200"]),
                "over_240": len(audit["reason_lengths"]["over_240"]),
                "finish_reason_retained": audit["reason_lengths"][
                    "finish_reason_retained_by_first_round"
                ],
            },
            "checks": audit["checks"],
            "out": {name: str(path) for name, path in paths.items()},
        }
    )
    return 0 if audit["checks_ok"] else 1


def cmd_selftest(_args: argparse.Namespace) -> int:
    loader = unittest.TestLoader()
    suite = loader.discover(str(PACKAGE_ROOT / "tests"), top_level_dir=str(PACKAGE_ROOT))
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    return 0 if result.wasSuccessful() else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="openrouter-probe", description=__doc__)
    parser.add_argument("--items", type=Path, default=ITEMS_PATH, help="path to the pinned auxiliary items.jsonl")
    subparsers = parser.add_subparsers(dest="command", required=True)

    validate = subparsers.add_parser("validate", help="validate data, policy and requests")
    validate.set_defaults(func=cmd_validate)

    stub_run = subparsers.add_parser("stub-run", help="run the local deterministic stub")
    stub_run.add_argument("--out", default=str(PACKAGE_ROOT / "out"))
    stub_run.add_argument("--seed", type=int, default=20261202)
    stub_run.set_defaults(func=cmd_stub_run)

    budget_check = subparsers.add_parser("budget-check", help="print the budget gate")
    budget_check.add_argument("--mode", choices=["live", "stub"], default="live")
    budget_check.set_defaults(func=cmd_budget_check)

    catalog_check = subparsers.add_parser(
        "catalog-check", help="show the pinned public-catalog status"
    )
    catalog_check.set_defaults(func=cmd_catalog_check)

    live_run = subparsers.add_parser(
        "live-run",
        help="explicitly send a live OpenRouter run (blocked until catalog and bill agree)",
    )
    live_run.add_argument(
        "--send",
        action="store_true",
        help="actually send requests; without this flag nothing leaves the machine",
    )
    live_run.add_argument(
        "--acknowledge-live-charge",
        action="store_true",
        help="acknowledge that the confirmed pre-run bill will be charged",
    )
    live_run.add_argument(
        "--judge-model",
        default=None,
        help="exact admitted live model id; required when more than one is admitted",
    )
    live_run.add_argument(
        "--timeout-seconds",
        type=float,
        default=DEFAULT_TIMEOUT_SECONDS,
        help=f"per-HTTP-call timeout (max {60:g})",
    )
    live_run.add_argument("--out", default=str(PACKAGE_ROOT / "out/live"))
    live_run.set_defaults(func=cmd_live_run)

    first_round = subparsers.add_parser(
        "audit-first-round",
        help="read-only audit of the 2026-12-02 first-round receipts",
    )
    first_round.add_argument(
        "--evidence",
        default=str(PACKAGE_ROOT / "first_run"),
    )
    first_round.add_argument(
        "--out",
        default=str(PACKAGE_ROOT / "reports/first-round-audit"),
    )
    first_round.set_defaults(func=cmd_audit_first_round)

    offline_check = subparsers.add_parser(
        "offline-check",
        help="run the fixed-seed holdout through fabricated local replies",
    )
    offline_check.add_argument(
        "--out",
        default=str(PACKAGE_ROOT / "out/offline-validation"),
    )
    offline_check.add_argument("--seed", type=int, default=20261205)
    offline_check.add_argument("--per-label", type=int, default=12)
    offline_check.set_defaults(func=cmd_offline_check)

    selftest = subparsers.add_parser("selftest", help="run the local test suite")
    selftest.set_defaults(func=cmd_selftest)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
