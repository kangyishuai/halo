"""Pinned OpenRouter service and public-catalog admission.

The transport is allowed to talk to exactly one service:

    POST https://openrouter.ai/api/v1/chat/completions

No environment variable, CLI flag, redirect or caller-supplied URL may change
that.  A model may only be used when it appears, by exact ID, in a confirmed
catalog snapshot that was recorded from the public OpenRouter directory.  The
snapshot digest is recomputed locally; a tampered or partial catalog blocks the
live path instead of falling back to a nearby model.

The checked-in ``data/openrouter_catalog.json`` is deliberately *unconfirmed*:
the public directory snapshot and the final model choice belong to the separate
credential/limit hand-off, not to this transport ticket.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal, InvalidOperation
import hashlib
import json
from pathlib import Path
import re
from typing import Any, Iterable, Mapping

from .canonical import canonical_json, sha256_text
from .model_policy import CANONICAL_ID_RE, CONTROL_RE

CATALOG_VERSION = "openrouter-catalog-1"
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")

# The one and only service pin.  These values are constants, not defaults.
SERVICE_PIN: dict[str, Any] = {
    "id": "openrouter",
    "scheme": "https",
    "host": "openrouter.ai",
    "port": 443,
    "path": "/api/v1/chat/completions",
    "method": "POST",
}

SERVICE_URL = "https://openrouter.ai/api/v1/chat/completions"

CATALOG_KEYS = {
    "version",
    "status",
    "source",
    "observed_at",
    "snapshot_sha256",
    "service",
    "models",
    "note",
}
MODEL_KEYS = {
    "model_id",
    "context_window",
    "supports_json_mode",
    "input_usd_per_mtok",
    "output_usd_per_mtok",
}
SERVICE_KEYS = {"id", "scheme", "host", "port", "path", "method"}


class CatalogError(ValueError):
    """The catalog document is malformed, not merely unconfirmed."""


class CatalogBlocked(RuntimeError):
    def __init__(self, reasons: Iterable[str]):
        self.reasons = tuple(dict.fromkeys(reasons))
        super().__init__("; ".join(self.reasons) if self.reasons else "catalog blocked")


@dataclass(frozen=True)
class ServicePin:
    id: str
    scheme: str
    host: str
    port: int
    path: str
    method: str

    @property
    def url(self) -> str:
        return f"{self.scheme}://{self.host}:{self.port}{self.path}"

    def as_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "scheme": self.scheme,
            "host": self.host,
            "port": self.port,
            "path": self.path,
            "method": self.method,
        }


@dataclass(frozen=True)
class ModelPin:
    model_id: str
    context_window: int
    supports_json_mode: bool
    input_usd_per_mtok: Decimal
    output_usd_per_mtok: Decimal

    def as_dict(self) -> dict[str, Any]:
        return {
            "model_id": self.model_id,
            "context_window": self.context_window,
            "supports_json_mode": self.supports_json_mode,
            "input_usd_per_mtok": str(self.input_usd_per_mtok),
            "output_usd_per_mtok": str(self.output_usd_per_mtok),
        }


@dataclass(frozen=True)
class Catalog:
    version: str
    status: str
    source: str | None
    observed_at: str | None
    snapshot_sha256: str | None
    service: ServicePin | None
    models: dict[str, ModelPin]
    reasons: tuple[str, ...]
    note: str = ""

    @property
    def verified(self) -> bool:
        return not self.reasons

    def model(self, model_id: str) -> ModelPin:
        if not self.verified:
            raise CatalogBlocked(self.reasons)
        if not isinstance(model_id, str) or model_id not in self.models:
            raise CatalogBlocked([f"MODEL_NOT_IN_CATALOG:{model_id}"])
        return self.models[model_id]

    def summary(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "status": self.status,
            "verified": self.verified,
            "reasons": list(self.reasons),
            "source": self.source,
            "observed_at": self.observed_at,
            "snapshot_sha256": self.snapshot_sha256,
            "service": None if self.service is None else self.service.as_dict(),
            "model_ids": sorted(self.models),
            "models": {key: self.models[key].as_dict() for key in sorted(self.models)},
            "note": self.note,
        }


def _no_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise CatalogError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _parse_decimal(value: Any, field: str) -> Decimal:
    if isinstance(value, bool):
        raise CatalogError(f"{field} must be a number or decimal string, not bool")
    try:
        parsed = Decimal(str(value))
    except (InvalidOperation, ValueError) as exc:
        raise CatalogError(f"{field} is not a decimal number") from exc
    if not parsed.is_finite() or parsed <= 0:
        raise CatalogError(f"{field} must be a positive finite decimal")
    return parsed


def _parse_timestamp(value: Any, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise CatalogError(f"{field} must be an ISO-8601 timestamp")
    text = value.strip().replace("Z", "+00:00")
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError as exc:
        raise CatalogError(f"{field} is not ISO-8601") from exc
    if parsed.tzinfo is None:
        raise CatalogError(f"{field} must include a timezone offset")
    return value.strip()


def _parse_service(value: Any) -> ServicePin:
    if not isinstance(value, Mapping):
        raise CatalogError("service must be an object")
    unknown = sorted(set(value) - SERVICE_KEYS)
    if unknown:
        raise CatalogError(f"service has unknown keys: {unknown}")
    if set(value) != SERVICE_KEYS:
        raise CatalogError("service must contain exactly the pinned service fields")
    expected = SERVICE_PIN
    for key in SERVICE_KEYS:
        if value.get(key) != expected[key]:
            raise CatalogError(f"service.{key} does not match the pinned service")
    return ServicePin(**{key: value[key] for key in SERVICE_KEYS})


def _parse_model(model_id: str, raw: Any) -> ModelPin:
    if not isinstance(raw, Mapping):
        raise CatalogError(f"models[{model_id!r}] must be an object")
    unknown = sorted(set(raw) - MODEL_KEYS)
    if unknown:
        raise CatalogError(f"models[{model_id!r}] has unknown keys: {unknown}")
    if set(raw) != MODEL_KEYS:
        raise CatalogError(f"models[{model_id!r}] must contain exactly the catalog fields")
    if raw.get("model_id") != model_id:
        raise CatalogError(f"models[{model_id!r}].model_id must match its key exactly")
    if not isinstance(model_id, str) or not model_id:
        raise CatalogError("catalog model id must be a non-empty string")
    if model_id != model_id.strip() or CONTROL_RE.search(model_id):
        raise CatalogError(f"models[{model_id!r}] is not a clean canonical id")
    if model_id != model_id.lower():
        raise CatalogError(f"models[{model_id!r}] must be lowercase")
    if not CANONICAL_ID_RE.fullmatch(model_id):
        raise CatalogError(f"models[{model_id!r}] is not a canonical provider/model id")
    provider, _, slug = model_id.partition("/")
    if provider == "stub":
        raise CatalogError(f"models[{model_id!r}] is a stub model, not a live model")
    if provider == "openrouter" and (slug == "auto" or slug.startswith("auto-")):
        raise CatalogError(f"models[{model_id!r}] is an auto-router, not a fixed model")
    if model_id.startswith("~") or "*" in model_id:
        raise CatalogError(f"models[{model_id!r}] is a router selector or wildcard")
    if ":" in slug:
        raise CatalogError(f"models[{model_id!r}] has an unpinned variant suffix")

    context = raw.get("context_window")
    if isinstance(context, bool) or not isinstance(context, int) or context <= 0:
        raise CatalogError(f"models[{model_id!r}].context_window must be a positive integer")
    if raw.get("supports_json_mode") is not True:
        raise CatalogError(f"models[{model_id!r}].supports_json_mode must be true")
    return ModelPin(
        model_id=model_id,
        context_window=context,
        supports_json_mode=True,
        input_usd_per_mtok=_parse_decimal(
            raw.get("input_usd_per_mtok"), f"models[{model_id!r}].input_usd_per_mtok"
        ),
        output_usd_per_mtok=_parse_decimal(
            raw.get("output_usd_per_mtok"), f"models[{model_id!r}].output_usd_per_mtok"
        ),
    )


def _snapshot_payload(
    *,
    version: str,
    service: ServicePin,
    source: str,
    observed_at: str,
    models: Mapping[str, ModelPin],
) -> dict[str, Any]:
    return {
        "version": version,
        "service": service.as_dict(),
        "source": source,
        "observed_at": observed_at,
        "models": {key: models[key].as_dict() for key in sorted(models)},
    }


def snapshot_digest(
    *,
    version: str,
    service: ServicePin,
    source: str,
    observed_at: str,
    models: Mapping[str, ModelPin],
) -> str:
    return sha256_text(
        canonical_json(
            _snapshot_payload(
                version=version,
                service=service,
                source=source,
                observed_at=observed_at,
                models=models,
            )
        )
    )


def parse_catalog(document: Mapping[str, Any]) -> Catalog:
    """Parse a catalog without trusting it.  Every problem becomes a reason."""

    if not isinstance(document, Mapping):
        raise CatalogError("catalog document must be a JSON object")
    unknown = sorted(set(document) - CATALOG_KEYS)
    if unknown:
        raise CatalogError(f"catalog has unknown keys: {unknown}")
    version = document.get("version")
    if version != CATALOG_VERSION:
        raise CatalogError(f"catalog version must be {CATALOG_VERSION!r}")
    status = document.get("status")
    if status not in {"confirmed", "unconfirmed"}:
        raise CatalogError("catalog status must be confirmed or unconfirmed")

    reasons: list[str] = []
    if status != "confirmed":
        reasons.append("CATALOG_UNCONFIRMED")

    service: ServicePin | None = None
    try:
        service = _parse_service(document.get("service"))
    except CatalogError as exc:
        reasons.append(f"CATALOG_SERVICE_INVALID:{exc}")

    source = document.get("source")
    if not isinstance(source, str) or not source.strip():
        reasons.append("CATALOG_SOURCE_MISSING")
        source = None
    elif not source.strip().startswith("https://"):
        reasons.append("CATALOG_SOURCE_NOT_HTTPS")
    else:
        source = source.strip()

    observed_at = document.get("observed_at")
    if observed_at is None:
        reasons.append("CATALOG_TIME_MISSING")
    else:
        try:
            observed_at = _parse_timestamp(observed_at, "observed_at")
        except CatalogError:
            reasons.append("CATALOG_TIME_INVALID")
            observed_at = None

    raw_models = document.get("models")
    if not isinstance(raw_models, Mapping):
        raise CatalogError("models must be an object")
    models: dict[str, ModelPin] = {}
    for model_id, raw in raw_models.items():
        if not isinstance(model_id, str) or not model_id:
            raise CatalogError("model keys must be non-empty strings")
        try:
            models[model_id] = _parse_model(model_id, raw)
        except CatalogError as exc:
            reasons.append(f"CATALOG_MODEL_INVALID:{model_id}:{exc}")
    if not models:
        reasons.append("CATALOG_EMPTY")

    reported_digest = document.get("snapshot_sha256")
    if reported_digest is None:
        reasons.append("CATALOG_SNAPSHOT_MISSING")
    elif not isinstance(reported_digest, str) or not SHA256_RE.fullmatch(reported_digest):
        reasons.append("CATALOG_SNAPSHOT_INVALID")
    elif service is not None and source is not None and observed_at is not None:
        computed = snapshot_digest(
            version=version,
            service=service,
            source=source,
            observed_at=observed_at,
            models=models,
        )
        if computed != reported_digest:
            reasons.append("CATALOG_SNAPSHOT_MISMATCH")

    if status == "confirmed" and models and service is not None:
        # A confirmed catalog must also carry the whole verified snapshot.
        for model in models.values():
            if model.context_window < 8192:
                reasons.append(f"CATALOG_CONTEXT_TOO_SMALL:{model.model_id}")
            if model.input_usd_per_mtok <= 0 or model.output_usd_per_mtok <= 0:
                reasons.append(f"CATALOG_PRICE_INVALID:{model.model_id}")

    note = document.get("note") or ""
    if not isinstance(note, str):
        raise CatalogError("note must be a string")

    return Catalog(
        version=version,
        status=status,
        source=source,
        observed_at=observed_at,
        snapshot_sha256=reported_digest if isinstance(reported_digest, str) else None,
        service=service,
        models=models,
        reasons=tuple(dict.fromkeys(reasons)),
        note=note,
    )


def load_catalog(path: Path) -> Catalog:
    try:
        document = json.loads(
            path.read_text(encoding="utf-8"),
            object_pairs_hook=_no_duplicate_keys,
        )
    except (OSError, json.JSONDecodeError) as exc:
        raise CatalogError(f"cannot read catalog {path}: {exc}") from exc
    return parse_catalog(document)


def require_policy_snapshot(catalog: Catalog, policy_snapshot: str | None) -> None:
    if not catalog.verified:
        raise CatalogBlocked(catalog.reasons)
    if not policy_snapshot:
        raise CatalogBlocked(["POLICY_CATALOG_SNAPSHOT_MISSING"])
    if policy_snapshot != catalog.snapshot_sha256:
        raise CatalogBlocked(["CATALOG_POLICY_SNAPSHOT_MISMATCH"])


def require_price_book_model(
    catalog: Catalog,
    model_id: str,
    price_book: Mapping[str, Any],
) -> ModelPin:
    pin = catalog.model(model_id)
    models = price_book.get("models") if isinstance(price_book, Mapping) else None
    if not isinstance(models, Mapping):
        raise CatalogBlocked(["PRICE_BOOK_MISSING"])
    entry = models.get(model_id)
    if not isinstance(entry, Mapping):
        raise CatalogBlocked([f"PRICE_BOOK_MODEL_MISSING:{model_id}"])
    try:
        input_price = _parse_decimal(
            entry.get("input_usd_per_mtok"), f"price_book.{model_id}.input"
        )
        output_price = _parse_decimal(
            entry.get("output_usd_per_mtok"), f"price_book.{model_id}.output"
        )
    except CatalogError as exc:
        raise CatalogBlocked([f"PRICE_BOOK_MODEL_INVALID:{model_id}:{exc}"]) from exc
    if (
        input_price != pin.input_usd_per_mtok
        or output_price != pin.output_usd_per_mtok
    ):
        raise CatalogBlocked([f"PRICE_BOOK_MODEL_MISMATCH:{model_id}"])
    return pin


def catalog_fingerprint(catalog: Catalog) -> str:
    """A digest of the parsed facts, used in run manifests."""

    service = catalog.service.as_dict() if catalog.service is not None else None
    return hashlib.sha256(
        canonical_json(
            {
                "version": catalog.version,
                "status": catalog.status,
                "source": catalog.source,
                "observed_at": catalog.observed_at,
                "snapshot_sha256": catalog.snapshot_sha256,
                "service": service,
                "models": {key: catalog.models[key].as_dict() for key in sorted(catalog.models)},
            }
        ).encode("utf-8")
    ).hexdigest()
