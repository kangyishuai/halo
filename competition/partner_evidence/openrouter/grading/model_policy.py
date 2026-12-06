"""Compliant OpenRouter model-ID admission (local, network-free).

A live judge is admitted only when *all* of the following are recorded facts,
not assumptions:

* canonical ``provider/model`` ID (lowercase, no wildcard, no router selector);
* no auto-router, no free tier, no unreviewed routing/variant suffix;
* a recorded catalog snapshot whose SHA-256 matches the policy;
* a known context window at or above the policy minimum;
* verified JSON-output mode;
* positive input and output prices from the same recorded snapshot.

Stub models are local-only and can never be admitted in live mode.  The
selection result keeps every rejected candidate with all reasons, so nothing is
silently dropped.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
import json
from pathlib import Path
import re
from typing import Any, Mapping

MODES = ("live", "stub")
ROLES = ("judge", "candidate")

CANONICAL_ID_RE = re.compile(
    r"^[a-z0-9](?:[a-z0-9._-]*[a-z0-9])?/[a-z0-9](?:[a-z0-9._:-]*[a-z0-9])?$"
)
CONTROL_RE = re.compile(r"[\x00-\x1f\x7f]")
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")

_CANDIDATE_KEYS = {
    "model_id",
    "role",
    "catalog_verified",
    "catalog_snapshot_sha256",
    "context_window",
    "supports_json_mode",
    "input_usd_per_mtok",
    "output_usd_per_mtok",
    "approved_variant",
    "stub_only",
    "notes",
}

_POLICY_KEYS = {
    "policy_version",
    "catalog_snapshot_sha256",
    "catalog_snapshot_note",
    "min_context_window",
    "max_output_tokens",
    "allow_stub_models",
    "denied_aliases",
    "denied_suffixes",
    "require_price",
    "decision",
    "decision_reason",
    "candidates",
    "negative_examples",
}


class ModelPolicyError(ValueError):
    """The policy document itself is malformed."""


@dataclass(frozen=True)
class Candidate:
    model_id: str
    role: str
    catalog_verified: bool = False
    catalog_snapshot_sha256: str | None = None
    context_window: int | None = None
    supports_json_mode: bool | None = None
    input_usd_per_mtok: Decimal | None = None
    output_usd_per_mtok: Decimal | None = None
    approved_variant: bool = False
    stub_only: bool = False
    notes: str = ""


@dataclass(frozen=True)
class Policy:
    policy_version: str
    catalog_snapshot_sha256: str | None
    min_context_window: int
    max_output_tokens: int
    allow_stub_models: bool
    denied_aliases: tuple[str, ...]
    denied_suffixes: tuple[str, ...]
    require_price: bool
    decision: str = ""
    decision_reason: str = ""


@dataclass(frozen=True)
class Admission:
    model_id: str
    role: str
    mode: str
    approved: bool
    reasons: tuple[str, ...]
    checks: tuple[tuple[str, bool], ...]

    def check_map(self) -> dict[str, bool]:
        return dict(self.checks)


@dataclass(frozen=True)
class Selection:
    mode: str
    approved: tuple[Admission, ...]
    rejected: tuple[Admission, ...]
    decision: str
    summary: str


def _as_decimal(value: Any, field: str) -> Decimal | None:
    if value is None:
        return None
    if isinstance(value, bool):
        raise ModelPolicyError(f"{field} must be a number or null, not bool")
    try:
        parsed = Decimal(str(value))
    except (InvalidOperation, ValueError) as exc:
        raise ModelPolicyError(f"{field} is not a decimal number") from exc
    if not parsed.is_finite():
        raise ModelPolicyError(f"{field} must be finite")
    if parsed < 0:
        raise ModelPolicyError(f"{field} must be non-negative")
    return parsed


def _as_bool(value: Any, field: str, default: bool) -> bool:
    if value is None:
        return default
    if not isinstance(value, bool):
        raise ModelPolicyError(f"{field} must be a boolean")
    return value


def _as_optional_bool(value: Any, field: str) -> bool | None:
    if value is None:
        return None
    if not isinstance(value, bool):
        raise ModelPolicyError(f"{field} must be a boolean or null")
    return value


def _as_optional_int(value: Any, field: str) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int):
        raise ModelPolicyError(f"{field} must be an integer or null")
    if value <= 0:
        raise ModelPolicyError(f"{field} must be positive")
    return value


def _as_str_list(value: Any, field: str) -> tuple[str, ...]:
    if value is None:
        return ()
    if not isinstance(value, list) or any(not isinstance(item, str) for item in value):
        raise ModelPolicyError(f"{field} must be a list of strings")
    return tuple(value)


def parse_models_document(document: Mapping[str, Any]) -> tuple[Policy, tuple[Candidate, ...]]:
    if not isinstance(document, Mapping):
        raise ModelPolicyError("models document must be a JSON object")
    unknown = sorted(set(document) - _POLICY_KEYS)
    if unknown:
        raise ModelPolicyError(f"unknown models-document keys: {unknown}")

    policy_version = document.get("policy_version")
    if not isinstance(policy_version, str) or not policy_version:
        raise ModelPolicyError("policy_version must be a non-empty string")

    snapshot = document.get("catalog_snapshot_sha256")
    if snapshot is not None:
        if not isinstance(snapshot, str) or not SHA256_RE.fullmatch(snapshot):
            raise ModelPolicyError("catalog_snapshot_sha256 must be null or 64 lowercase hex")

    min_context = document.get("min_context_window")
    if isinstance(min_context, bool) or not isinstance(min_context, int) or min_context <= 0:
        raise ModelPolicyError("min_context_window must be a positive integer")

    max_output = document.get("max_output_tokens")
    if isinstance(max_output, bool) or not isinstance(max_output, int) or max_output <= 0:
        raise ModelPolicyError("max_output_tokens must be a positive integer")

    allow_stub = document.get("allow_stub_models")
    if not isinstance(allow_stub, bool):
        raise ModelPolicyError("allow_stub_models must be a boolean")

    require_price = document.get("require_price")
    if not isinstance(require_price, bool):
        raise ModelPolicyError("require_price must be a boolean")

    decision = document.get("decision") or ""
    decision_reason = document.get("decision_reason") or ""
    if not isinstance(decision, str) or not isinstance(decision_reason, str):
        raise ModelPolicyError("decision and decision_reason must be strings")

    raw_candidates = document.get("candidates")
    if not isinstance(raw_candidates, list):
        raise ModelPolicyError("candidates must be a list")

    candidates: list[Candidate] = []
    for index, raw in enumerate(raw_candidates):
        if not isinstance(raw, Mapping):
            raise ModelPolicyError(f"candidates[{index}] must be an object")
        unknown = sorted(set(raw) - _CANDIDATE_KEYS)
        if unknown:
            raise ModelPolicyError(f"candidates[{index}] has unknown keys: {unknown}")
        model_id = raw.get("model_id")
        role = raw.get("role")
        if not isinstance(model_id, str) or not model_id:
            raise ModelPolicyError(f"candidates[{index}].model_id must be a non-empty string")
        if role not in ROLES:
            raise ModelPolicyError(f"candidates[{index}].role must be one of {ROLES}")
        candidate_snapshot = raw.get("catalog_snapshot_sha256")
        if candidate_snapshot is not None:
            if not isinstance(candidate_snapshot, str) or not SHA256_RE.fullmatch(candidate_snapshot):
                raise ModelPolicyError(
                    f"candidates[{index}].catalog_snapshot_sha256 must be null or 64 lowercase hex"
                )
        notes = raw.get("notes") or ""
        if not isinstance(notes, str):
            raise ModelPolicyError(f"candidates[{index}].notes must be a string")
        candidates.append(
            Candidate(
                model_id=model_id,
                role=role,
                catalog_verified=_as_bool(
                    raw.get("catalog_verified"), f"candidates[{index}].catalog_verified", False
                ),
                catalog_snapshot_sha256=candidate_snapshot,
                context_window=_as_optional_int(
                    raw.get("context_window"), f"candidates[{index}].context_window"
                ),
                supports_json_mode=_as_optional_bool(
                    raw.get("supports_json_mode"), f"candidates[{index}].supports_json_mode"
                ),
                input_usd_per_mtok=_as_decimal(
                    raw.get("input_usd_per_mtok"), f"candidates[{index}].input_usd_per_mtok"
                ),
                output_usd_per_mtok=_as_decimal(
                    raw.get("output_usd_per_mtok"), f"candidates[{index}].output_usd_per_mtok"
                ),
                approved_variant=_as_bool(
                    raw.get("approved_variant"), f"candidates[{index}].approved_variant", False
                ),
                stub_only=_as_bool(
                    raw.get("stub_only"), f"candidates[{index}].stub_only", False
                ),
                notes=notes,
            )
        )

    policy = Policy(
        policy_version=policy_version,
        catalog_snapshot_sha256=snapshot,
        min_context_window=min_context,
        max_output_tokens=max_output,
        allow_stub_models=allow_stub,
        denied_aliases=_as_str_list(document.get("denied_aliases"), "denied_aliases"),
        denied_suffixes=_as_str_list(document.get("denied_suffixes"), "denied_suffixes"),
        require_price=require_price,
        decision=decision,
        decision_reason=decision_reason,
    )
    return policy, tuple(candidates)


def load_models(path: Path) -> tuple[Policy, tuple[Candidate, ...]]:
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ModelPolicyError(f"cannot read models document {path}: {exc}") from exc
    return parse_models_document(document)


def admit(candidate: Candidate, policy: Policy, mode: str) -> Admission:
    """Admit one candidate for ``mode`` and keep every check and reason."""

    if mode not in MODES:
        raise ModelPolicyError(f"mode must be one of {MODES}")
    checks: list[tuple[str, bool]] = []
    reasons: list[str] = []

    def check(name: str, ok: bool, reason: str | None = None) -> bool:
        checks.append((name, bool(ok)))
        if not ok and reason:
            reasons.append(reason)
        return bool(ok)

    model_id = candidate.model_id
    if not isinstance(model_id, str) or not model_id:
        check("non_empty_string", False, "MALFORMED_ID")
        return Admission(model_id=str(model_id), role=candidate.role, mode=mode,
                         approved=False, reasons=tuple(reasons), checks=tuple(checks))

    check("non_empty_string", True)
    check(
        "no_whitespace_or_control",
        model_id == model_id.strip()
        and not CONTROL_RE.search(model_id)
        and not any(character.isspace() for character in model_id),
        "MALFORMED_ID",
    )
    check("no_router_selector", not model_id.startswith("~"), "ROUTER_SELECTOR")
    check("no_wildcard", "*" not in model_id, "WILDCARD")
    check("lowercase", model_id == model_id.lower(), "MALFORMED_ID")

    canonical = bool(CANONICAL_ID_RE.fullmatch(model_id))
    check("canonical_provider_slug", canonical, "MALFORMED_ID")

    provider, _, slug = model_id.partition("/")
    base_slug = slug.split(":", 1)[0]
    suffix = None
    if canonical and ":" in slug:
        _, _, suffix = slug.partition(":")
        if ":" in suffix:
            check("single_variant_suffix", False, "MULTIPLE_VARIANTS")
        else:
            check("variant_not_free", suffix != "free", "FREE_TIER")
            check(
                "variant_not_denied",
                f":{suffix}" not in policy.denied_suffixes,
                "DENIED_VARIANT",
            )
            check(
                "variant_reviewed",
                bool(candidate.approved_variant),
                "ROUTING_VARIANT_UNREVIEWED",
            )

    is_auto = provider == "openrouter" and (
        base_slug == "auto" or base_slug.startswith("auto-")
    )
    check("not_auto_router", not is_auto, "AUTO_ROUTER")
    check(
        "not_denied_alias",
        model_id not in policy.denied_aliases and base_slug not in policy.denied_aliases,
        "NON_CANONICAL_ALIAS",
    )
    check("known_role", candidate.role in ROLES, "UNKNOWN_ROLE")

    is_stub = provider == "stub"
    if is_stub:
        check("stub_marked", candidate.stub_only, "STUB_MODEL_UNMARKED")
        check("stub_only_in_stub_mode", mode == "stub", "STUB_MODEL_IN_LIVE")
        check("stub_allowed_by_policy", policy.allow_stub_models, "STUB_MODELS_DISABLED")
        return Admission(
            model_id=model_id,
            role=candidate.role,
            mode=mode,
            approved=not reasons,
            reasons=tuple(dict.fromkeys(reasons)),
            checks=tuple(checks),
        )

    check("not_stub_only", not candidate.stub_only, "STUB_MODEL_IN_LIVE")
    check("catalog_verified", candidate.catalog_verified, "CATALOG_UNVERIFIED")

    snapshot_reason: str
    if policy.catalog_snapshot_sha256 is None:
        snapshot_reason = "CATALOG_SNAPSHOT_ABSENT"
    else:
        snapshot_reason = "CATALOG_SNAPSHOT_MISMATCH"
    snapshot_ok = (
        policy.catalog_snapshot_sha256 is not None
        and candidate.catalog_snapshot_sha256 == policy.catalog_snapshot_sha256
        and isinstance(candidate.catalog_snapshot_sha256, str)
        and bool(SHA256_RE.fullmatch(candidate.catalog_snapshot_sha256))
    )
    check("catalog_snapshot_match", snapshot_ok, snapshot_reason)

    context = candidate.context_window
    context_known = isinstance(context, int) and not isinstance(context, bool)
    check("context_window_known", context_known, "CONTEXT_UNVERIFIED")
    check(
        "context_window_large_enough",
        context_known and context >= policy.min_context_window,
        "CONTEXT_TOO_SMALL" if context_known else None,
    )

    check("json_mode_verified", candidate.supports_json_mode is True, "JSON_MODE_UNVERIFIED")

    if policy.require_price:
        check(
            "input_price_positive",
            isinstance(candidate.input_usd_per_mtok, Decimal)
            and candidate.input_usd_per_mtok > 0,
            "PRICE_UNVERIFIED",
        )
        check(
            "output_price_positive",
            isinstance(candidate.output_usd_per_mtok, Decimal)
            and candidate.output_usd_per_mtok > 0,
            "PRICE_UNVERIFIED",
        )

    return Admission(
        model_id=model_id,
        role=candidate.role,
        mode=mode,
        approved=not reasons,
        reasons=tuple(dict.fromkeys(reasons)),
        checks=tuple(checks),
    )


def select(
    document: Mapping[str, Any],
    mode: str,
) -> Selection:
    """Admit every candidate, preserving rejections instead of dropping them."""

    policy, candidates = parse_models_document(document)
    admissions = tuple(admit(candidate, policy, mode) for candidate in candidates)
    approved = tuple(admission for admission in admissions if admission.approved)
    rejected = tuple(admission for admission in admissions if not admission.approved)
    approved_judges = [admission for admission in approved if admission.role == "judge"]
    decision = "selected" if approved_judges else "blocked"
    if decision == "selected":
        summary = (
            f"{len(approved_judges)} judge(s) admitted in {mode} mode; "
            f"{len(rejected)} candidate(s) rejected with reasons."
        )
    else:
        summary = (
            f"No judge admitted in {mode} mode; {len(rejected)} candidate(s) rejected. "
            "Live use stays blocked until the recorded catalog and pre-run bill exist."
        )
    return Selection(
        mode=mode,
        approved=approved,
        rejected=rejected,
        decision=decision,
        summary=summary,
    )


def audit_negative_examples(document: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Check that every declared negative example is actually rejected."""

    policy, _ = parse_models_document(document)
    raw_examples = document.get("negative_examples") or []
    if not isinstance(raw_examples, list):
        raise ModelPolicyError("negative_examples must be a list")
    results: list[dict[str, Any]] = []
    for index, raw in enumerate(raw_examples):
        if not isinstance(raw, Mapping):
            raise ModelPolicyError(f"negative_examples[{index}] must be an object")
        model_id = raw.get("model_id")
        expected = raw.get("expected_rejection")
        role = raw.get("role", "judge")
        if not isinstance(model_id, str) or not model_id:
            raise ModelPolicyError(f"negative_examples[{index}].model_id")
        if not isinstance(expected, str) or not expected:
            raise ModelPolicyError(f"negative_examples[{index}].expected_rejection")
        if role not in ROLES:
            raise ModelPolicyError(f"negative_examples[{index}].role")
        admission = admit(Candidate(model_id=model_id, role=role), policy, "live")
        results.append(
            {
                "model_id": model_id,
                "expected_rejection": expected,
                "approved": admission.approved,
                "reasons": list(admission.reasons),
                "ok": (not admission.approved) and expected in admission.reasons,
            }
        )
    return results


def selection_to_dict(selection: Selection) -> dict[str, Any]:
    def admission_row(admission: Admission) -> dict[str, Any]:
        return {
            "model_id": admission.model_id,
            "role": admission.role,
            "mode": admission.mode,
            "approved": admission.approved,
            "reasons": list(admission.reasons),
            "checks": dict(admission.checks),
        }

    return {
        "mode": selection.mode,
        "decision": selection.decision,
        "summary": selection.summary,
        "approved": [admission_row(item) for item in selection.approved],
        "rejected": [admission_row(item) for item in selection.rejected],
    }


def policy_digest(policy: Policy) -> str:
    from .canonical import sha256_text

    return sha256_text(
        json.dumps(
            {
                "policy_version": policy.policy_version,
                "catalog_snapshot_sha256": policy.catalog_snapshot_sha256,
                "min_context_window": policy.min_context_window,
                "max_output_tokens": policy.max_output_tokens,
                "allow_stub_models": policy.allow_stub_models,
                "denied_aliases": list(policy.denied_aliases),
                "denied_suffixes": list(policy.denied_suffixes),
                "require_price": policy.require_price,
            },
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )
    )
