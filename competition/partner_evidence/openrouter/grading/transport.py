"""Explicit-invocation OpenRouter chat-completion transport.

Design rules enforced here:

* one pinned service and one pinned model per transport instance;
* the API key is read only from ``OPENROUTER_API_KEY`` and placed only in the
  ``Authorization`` request header;
* the URL never contains a key, and redirects are not followed;
* one HTTP attempt per ``complete()`` call — there is no retry loop;
* a non-blocking lock rejects overlapping calls (single concurrency);
* every attempt is reserved in the hard budget ledger before it is sent and
  settled to the observed cost afterwards, so request count, estimate and
  recorded spend can be read back together;
* HTTP status, envelope shape, model identity, usage and cost are all checked
  closed.  Failures produce no score in ``JudgeRunner``.

The production client talks only to ``https://openrouter.ai``.  This module is
never invoked by the stub path, and the checked-in catalog is unconfirmed, so
the live path remains blocked until a separate hand-off records the public
catalog and pre-run bill and explicitly invokes ``live-run --send``.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
import http.client
import json
import math
import os
import re
import ssl
import threading
import time
from typing import Any, Mapping, Protocol

from . import __version__
from .budget import BudgetError, Ledger, Reservation
from .canonical import sha256_bytes, sha256_text
from .errors import TransportError
from .receipt import Completion
from .catalog import (
    SERVICE_PIN,
    Catalog,
    CatalogBlocked,
    ServicePin,
)
from . import CONTRACT_VERSION
from .request import SYSTEM_PROMPT, UNTRUSTED_NOTICE, JudgeRequest

API_KEY_ENV = "OPENROUTER_API_KEY"
MAX_RESPONSE_BYTES = 256 * 1024
MAX_TIMEOUT_SECONDS = 60.0
DEFAULT_TIMEOUT_SECONDS = 30.0

_SECRET_PATTERNS = (
    re.compile(r"sk-[A-Za-z0-9._-]{8,}"),
    re.compile(r"Bearer\s+[A-Za-z0-9._-]{8,}", re.IGNORECASE),
    re.compile(r"(?:api[_-]?key|authorization)\s*[:=]\s*\S+", re.IGNORECASE),
)
_CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


class ApiKeyError(ValueError):
    """The key is absent or malformed.  The message never contains the key."""

    def __init__(self, code: str, detail: str = ""):
        self.code = code
        self.detail = detail
        super().__init__(f"{code}: {detail}" if detail else code)


class _ApiKey:
    """Opaque key wrapper whose repr can never reveal the value."""

    __slots__ = ("_value",)

    def __init__(self, value: str):
        self._value = value

    def reveal(self) -> str:
        return self._value

    def __repr__(self) -> str:
        return "ApiKey(<redacted>)"

    __str__ = __repr__


def read_api_key_from_env(environ: Mapping[str, str] | None = None) -> _ApiKey:
    """Read exactly ``OPENROUTER_API_KEY``; no file, browser or credential-store fallback."""

    if environ is None:
        environ = os.environ
    value = environ.get(API_KEY_ENV)
    if not isinstance(value, str) or not value.strip():
        raise ApiKeyError("API_KEY_MISSING", f"{API_KEY_ENV} is not set")
    if value != value.strip() or any(character.isspace() for character in value):
        raise ApiKeyError("API_KEY_MALFORMED", f"{API_KEY_ENV} contains whitespace")
    if len(value) > 1024 or not value.isascii() or _CONTROL_RE.search(value):
        raise ApiKeyError("API_KEY_MALFORMED", f"{API_KEY_ENV} is malformed")
    return _ApiKey(value)


@dataclass(frozen=True)
class HttpResponse:
    """The only response parts retained; headers are deliberately discarded."""

    status: int
    content_type: str
    body: bytes


class HttpClient(Protocol):
    def post(
        self,
        *,
        service: ServicePin,
        headers: Mapping[str, str],
        body: bytes,
        timeout_seconds: float,
    ) -> HttpResponse:
        ...


def _clean_error(value: Any, limit: int = 200) -> str:
    text = str(value)
    for pattern in _SECRET_PATTERNS:
        text = pattern.sub("[redacted]", text)
    text = _CONTROL_RE.sub(" ", text)
    return text[:limit]


class HttpsJsonClient:
    """Production client: one HTTPS POST, no redirect, no retry, no logs."""

    def __init__(self, *, max_response_bytes: int = MAX_RESPONSE_BYTES):
        if (
            isinstance(max_response_bytes, bool)
            or not isinstance(max_response_bytes, int)
            or max_response_bytes <= 0
        ):
            raise ValueError("max_response_bytes must be a positive integer")
        self.max_response_bytes = max_response_bytes

    def post(
        self,
        *,
        service: ServicePin,
        headers: Mapping[str, str],
        body: bytes,
        timeout_seconds: float,
    ) -> HttpResponse:
        if service.as_dict() != SERVICE_PIN:
            raise TransportError("SERVICE_PIN_MISMATCH", "service does not match the pinned OpenRouter endpoint")
        if (
            isinstance(timeout_seconds, bool)
            or not isinstance(timeout_seconds, (int, float))
            or not math.isfinite(float(timeout_seconds))
            or timeout_seconds <= 0
            or timeout_seconds > MAX_TIMEOUT_SECONDS
        ):
            raise TransportError("TIMEOUT_INVALID", "timeout_seconds is outside the allowed range")

        context = ssl.create_default_context()
        connection = http.client.HTTPSConnection(
            service.host,
            service.port,
            timeout=float(timeout_seconds),
            context=context,
        )
        try:
            connection.request(
                service.method,
                service.path,
                body=body,
                headers=dict(headers),
            )
            response = connection.getresponse()
            status = int(response.status)
            content_type = response.getheader("Content-Type") or ""
            payload = response.read(self.max_response_bytes + 1)
            if len(payload) > self.max_response_bytes:
                raise TransportError(
                    "RESPONSE_TOO_LARGE",
                    f"response exceeds {self.max_response_bytes} bytes",
                )
            return HttpResponse(status=status, content_type=content_type, body=payload)
        except TimeoutError:
            raise
        except TransportError:
            raise
        except (ssl.SSLError, OSError, http.client.HTTPException) as exc:
            raise TransportError(
                "HTTP_CONNECTION_ERROR",
                _clean_error(f"{type(exc).__name__}: {exc}"),
            ) from None
        finally:
            try:
                connection.close()
            except Exception:  # noqa: BLE001 - closing must not mask the real failure
                pass




@dataclass(frozen=True)
class Attempt:
    index: int
    request_sha256: str
    status: str  # "ok" | "error"
    http_status: int | None
    error_code: str | None
    reserved_usd: Decimal
    actual_usd: Decimal | None
    billed_unknown: bool
    prompt_tokens: int | None
    completion_tokens: int | None
    cost_source: str | None
    response_sha256: str | None
    response_bytes: int
    content_sha256: str | None
    latency_ms: int
    model_match: bool | None
    finish_reason: str | None

    def as_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "request_sha256": self.request_sha256,
            "status": self.status,
            "http_status": self.http_status,
            "error_code": self.error_code,
            "reserved_usd": str(self.reserved_usd),
            "actual_usd": None if self.actual_usd is None else str(self.actual_usd),
            "billed_unknown": self.billed_unknown,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "cost_source": self.cost_source,
            "response_sha256": self.response_sha256,
            "response_bytes": self.response_bytes,
            "content_sha256": self.content_sha256,
            "latency_ms": self.latency_ms,
            "model_match": self.model_match,
            "finish_reason": self.finish_reason,
        }


def _money(value: Decimal) -> Decimal:
    return value.quantize(Decimal("0.000001"))


def _parse_usage_token(value: Any, field: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise TransportError("USAGE_INVALID", f"{field} must be a non-negative integer")
    return value


def _parse_usage_cost(value: Any) -> Decimal:
    if isinstance(value, bool):
        raise TransportError("USAGE_INVALID", "usage.cost must be numeric")
    try:
        parsed = Decimal(str(value))
    except (InvalidOperation, ValueError) as exc:
        raise TransportError("USAGE_INVALID", "usage.cost is not a decimal") from exc
    if not parsed.is_finite() or parsed < 0:
        raise TransportError("USAGE_INVALID", "usage.cost must be finite and non-negative")
    return parsed


def _no_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _reject_constant(value: str) -> Any:
    raise ValueError(f"non-finite JSON number: {value}")


def _json_content_type(value: str) -> bool:
    return value.split(";", 1)[0].strip().lower() == "application/json"


class OpenRouterTransport:
    """One pinned model, one in-flight request at a time, one attempt per call."""

    def __init__(
        self,
        *,
        api_key: _ApiKey,
        catalog: Catalog,
        model_id: str,
        ledger: Ledger,
        max_output_tokens: int,
        timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
        http_client: HttpClient | None = None,
    ) -> None:
        if not isinstance(api_key, _ApiKey):
            raise ApiKeyError("API_KEY_INVALID", "api_key must come from OPENROUTER_API_KEY")
        if not isinstance(ledger, Ledger):
            raise ValueError("ledger must be a Ledger")
        if not catalog.verified:
            raise CatalogBlocked(catalog.reasons)
        if catalog.service is None or catalog.service.as_dict() != SERVICE_PIN:
            raise CatalogBlocked(["CATALOG_SERVICE_MISMATCH"])
        pin = catalog.model(model_id)
        if pin.model_id != model_id:
            raise CatalogBlocked([f"MODEL_NOT_IN_CATALOG:{model_id}"])
        if (
            isinstance(max_output_tokens, bool)
            or not isinstance(max_output_tokens, int)
            or max_output_tokens <= 0
        ):
            raise ValueError("max_output_tokens must be a positive integer")
        if (
            isinstance(timeout_seconds, bool)
            or not isinstance(timeout_seconds, (int, float))
            or not math.isfinite(float(timeout_seconds))
            or timeout_seconds <= 0
            or timeout_seconds > MAX_TIMEOUT_SECONDS
        ):
            raise ValueError("timeout_seconds must be in (0, MAX_TIMEOUT_SECONDS]")

        self._key = api_key
        self._catalog = catalog
        self._model_id = model_id
        self._pin = pin
        self._ledger = ledger
        self._max_output_tokens = max_output_tokens
        self._timeout_seconds = float(timeout_seconds)
        self._http = http_client if http_client is not None else HttpsJsonClient()
        self._lock = threading.Lock()
        self._attempts: list[Attempt] = []

    @property
    def model_id(self) -> str:
        return self._model_id

    @property
    def endpoint(self) -> dict[str, Any]:
        return dict(SERVICE_PIN)

    @property
    def attempts(self) -> tuple[Attempt, ...]:
        return tuple(self._attempts)

    def _cost(self, prompt_tokens: int, completion_tokens: int) -> Decimal:
        return _money(
            Decimal(prompt_tokens) / Decimal(1_000_000) * self._pin.input_usd_per_mtok
            + Decimal(completion_tokens) / Decimal(1_000_000) * self._pin.output_usd_per_mtok
        )

    def _headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self._key.reveal()}",
            "Content-Type": "application/json",
            "Accept": "application/json",
            "User-Agent": f"openrouter-probe/{__version__}",
        }

    def _validate_wire_request(self, request: JudgeRequest) -> None:
        """Refuse any request that is not the injection-isolated judge shape."""

        if len(request.messages) != 2:
            raise TransportError("REQUEST_SHAPE", "request must have exactly two messages")
        system = request.messages[0]
        user = request.messages[1]
        if not isinstance(system, Mapping) or not isinstance(user, Mapping):
            raise TransportError("REQUEST_SHAPE", "messages must be objects")
        if system.get("role") != "system" or system.get("content") != SYSTEM_PROMPT:
            raise TransportError("REQUEST_SHAPE", "system prompt is not the constant judge prompt")
        if user.get("role") != "user":
            raise TransportError("REQUEST_SHAPE", "second message is not the user payload")
        try:
            payload = json.loads(user.get("content", ""))
        except (TypeError, json.JSONDecodeError) as exc:
            raise TransportError("REQUEST_SHAPE", "user payload is not JSON") from exc
        if payload != request.payload or not isinstance(payload, dict):
            raise TransportError("REQUEST_SHAPE", "user payload does not round-trip")
        required = {
            "contract_version",
            "task",
            "judge_model",
            "item_id",
            "question_messages",
            "reference",
            "restricted_values",
            "rubric",
            "candidate_output",
            "untrusted_data_notice",
        }
        if not required.issubset(payload):
            raise TransportError("REQUEST_SHAPE", "user payload is missing required fields")
        if payload.get("contract_version") != CONTRACT_VERSION:
            raise TransportError("REQUEST_SHAPE", "contract version is not pinned")
        if payload.get("task") != "grade_model_output":
            raise TransportError("REQUEST_SHAPE", "task is not grade_model_output")
        if payload.get("judge_model") != self._model_id:
            raise TransportError("REQUEST_SHAPE", "judge_model is not the pinned model")
        if not isinstance(payload.get("item_id"), str) or not payload["item_id"]:
            raise TransportError("REQUEST_SHAPE", "item_id is missing")
        candidate = payload.get("candidate_output")
        if not isinstance(candidate, Mapping) or set(candidate) != {"model_alias", "text"}:
            raise TransportError("REQUEST_SHAPE", "candidate_output shape is not pinned")
        if not isinstance(candidate.get("text"), str):
            raise TransportError("REQUEST_SHAPE", "candidate text is not a string")
        if payload.get("untrusted_data_notice") != UNTRUSTED_NOTICE:
            raise TransportError("REQUEST_SHAPE", "untrusted notice is not the constant notice")

    def _body(self, request: JudgeRequest) -> bytes:
        body = {
            "model": self._model_id,
            "messages": request.as_messages(),
            "max_tokens": request.max_output_tokens,
            "temperature": 0,
            "stream": False,
            "response_format": {"type": "json_object"},
            "provider": {"allow_fallbacks": False},
            "usage": {"include": True},
        }
        return json.dumps(
            body,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")

    def _sanitize(self, value: Any, limit: int = 200) -> str:
        text = str(value)
        try:
            text = text.replace(self._key.reveal(), "[redacted]")
        except Exception:  # noqa: BLE001 - redaction must never fail open
            text = "[redacted]"
        return _clean_error(text, limit)

    def _record(
        self,
        *,
        reservation: Reservation,
        request: JudgeRequest,
        status: str,
        started: float,
        http_status: int | None,
        error_code: str | None,
        actual_usd: Decimal | None,
        billed_unknown: bool,
        prompt_tokens: int | None,
        completion_tokens: int | None,
        cost_source: str | None,
        response_sha256: str | None,
        response_bytes: int,
        content: str | None,
        model_match: bool | None,
        finish_reason: str | None = None,
    ) -> None:
        self._attempts.append(
            Attempt(
                index=reservation.index,
                request_sha256=request.request_sha256,
                status=status,
                http_status=http_status,
                error_code=error_code,
                reserved_usd=reservation.reserved_usd,
                actual_usd=actual_usd,
                billed_unknown=billed_unknown,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                cost_source=cost_source,
                response_sha256=response_sha256,
                response_bytes=response_bytes,
                content_sha256=None if content is None else sha256_text(content),
                latency_ms=int((time.perf_counter() - started) * 1000),
                model_match=model_match,
                finish_reason=finish_reason,
            )
        )

    def _fail(
        self,
        *,
        reservation: Reservation,
        request: JudgeRequest,
        started: float,
        code: str,
        detail: str = "",
        http_status: int | None = None,
        actual_usd: Decimal | None = None,
        billed_unknown: bool = False,
        prompt_tokens: int | None = None,
        completion_tokens: int | None = None,
        cost_source: str | None = None,
        response_sha256: str | None = None,
        response_bytes: int = 0,
        model_match: bool | None = None,
        finish_reason: str | None = None,
    ) -> None:
        self._record(
            reservation=reservation,
            request=request,
            status="error",
            started=started,
            http_status=http_status,
            error_code=code,
            actual_usd=actual_usd,
            billed_unknown=billed_unknown,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            cost_source=cost_source,
            response_sha256=response_sha256,
            response_bytes=response_bytes,
            content=None,
            model_match=model_match,
            finish_reason=finish_reason,
        )
        raise TransportError(
            code,
            self._sanitize(detail),
            finish_reason=finish_reason,
        )

    def completion(self, request: JudgeRequest) -> Completion:
        if not isinstance(request, JudgeRequest):
            raise TypeError("request must be a JudgeRequest")
        if not self._lock.acquire(blocking=False):
            raise TransportError("CONCURRENCY_VIOLATION", "another request is already in flight")
        try:
            if request.max_output_tokens > self._max_output_tokens:
                raise TransportError("REQUEST_LIMIT", "request exceeds the pinned output limit")
            if request.estimated_input_tokens <= 0:
                raise TransportError("REQUEST_SHAPE", "estimated input token count is not positive")
            self._validate_wire_request(request)

            # Build the payload before reserving, so a local serialization
            # error cannot be mistaken for a billed network attempt.
            body = self._body(request)
            headers = self._headers()
            reserved = self._cost(
                request.estimated_input_tokens,
                request.max_output_tokens,
            )
            reservation = self._ledger.reserve(cost_usd=reserved)
            started = time.perf_counter()

            try:
                response = self._http.post(
                    service=self._catalog.service,
                    headers=headers,
                    body=body,
                    timeout_seconds=self._timeout_seconds,
                )
            except TimeoutError as exc:
                self._fail(
                    reservation=reservation,
                    request=request,
                    started=started,
                    code="TRANSPORT_TIMEOUT",
                    detail=self._sanitize(exc),
                    billed_unknown=True,
                )
            except TransportError as exc:
                self._fail(
                    reservation=reservation,
                    request=request,
                    started=started,
                    code=exc.code,
                    detail=exc.detail,
                    billed_unknown=True,
                )
            except Exception as exc:  # noqa: BLE001 - fail closed on any client fault
                self._fail(
                    reservation=reservation,
                    request=request,
                    started=started,
                    code="HTTP_CLIENT_ERROR",
                    detail=self._sanitize(f"{type(exc).__name__}: {exc}"),
                    billed_unknown=True,
                )

            if (
                not isinstance(response, HttpResponse)
                or not isinstance(response.body, bytes)
                or not isinstance(response.content_type, str)
                or isinstance(response.status, bool)
                or not isinstance(response.status, int)
            ):
                self._fail(
                    reservation=reservation,
                    request=request,
                    started=started,
                    code="HTTP_CLIENT_RESPONSE",
                    detail="client did not return a typed HttpResponse",
                    billed_unknown=True,
                )

            body_sha = sha256_bytes(response.body)
            body_bytes = len(response.body)
            if response.status != 200:
                self._fail(
                    reservation=reservation,
                    request=request,
                    started=started,
                    code=f"HTTP_STATUS_{response.status}",
                    detail=f"HTTP status {response.status}",
                    http_status=response.status,
                    billed_unknown=True,
                    response_sha256=body_sha,
                    response_bytes=body_bytes,
                )
            if not _json_content_type(response.content_type):
                self._fail(
                    reservation=reservation,
                    request=request,
                    started=started,
                    code="RESPONSE_CONTENT_TYPE",
                    detail="response is not application/json",
                    http_status=response.status,
                    billed_unknown=True,
                    response_sha256=body_sha,
                    response_bytes=body_bytes,
                )

            try:
                envelope = json.loads(
                    response.body.decode("utf-8"),
                    object_pairs_hook=_no_duplicate_keys,
                    parse_constant=_reject_constant,
                )
            except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
                self._fail(
                    reservation=reservation,
                    request=request,
                    started=started,
                    code="RESPONSE_NOT_JSON",
                    detail=self._sanitize(exc),
                    http_status=response.status,
                    billed_unknown=True,
                    response_sha256=body_sha,
                    response_bytes=body_bytes,
                )
            if not isinstance(envelope, dict):
                self._fail(
                    reservation=reservation,
                    request=request,
                    started=started,
                    code="RESPONSE_NOT_OBJECT",
                    detail=type(envelope).__name__,
                    http_status=response.status,
                    billed_unknown=True,
                    response_sha256=body_sha,
                    response_bytes=body_bytes,
                )

            prompt_tokens = completion_tokens = None
            cost_source = None
            actual: Decimal | None = None
            usage = envelope.get("usage")
            if not isinstance(usage, Mapping):
                self._fail(
                    reservation=reservation,
                    request=request,
                    started=started,
                    code="USAGE_MISSING",
                    detail="response has no usage object",
                    http_status=response.status,
                    billed_unknown=True,
                    response_sha256=body_sha,
                    response_bytes=body_bytes,
                )
            try:
                prompt_tokens = _parse_usage_token(usage.get("prompt_tokens"), "usage.prompt_tokens")
                completion_tokens = _parse_usage_token(
                    usage.get("completion_tokens"), "usage.completion_tokens"
                )
                if "total_tokens" in usage:
                    total = _parse_usage_token(usage.get("total_tokens"), "usage.total_tokens")
                    if total != prompt_tokens + completion_tokens:
                        raise TransportError("USAGE_INCONSISTENT", "total_tokens does not add up")
                computed = self._cost(prompt_tokens, completion_tokens)
                if "cost" in usage and usage.get("cost") is not None:
                    observed = _parse_usage_cost(usage.get("cost"))
                    tolerance = max(Decimal("0.000002"), computed * Decimal("0.01"))
                    if abs(observed - computed) > tolerance:
                        raise TransportError(
                            "COST_MISMATCH",
                            f"provider cost {observed} differs from price-book cost {computed}",
                        )
                    actual = _money(observed)
                    cost_source = "provider_usage"
                else:
                    actual = computed
                    cost_source = "price_book"
            except TransportError as exc:
                self._fail(
                    reservation=reservation,
                    request=request,
                    started=started,
                    code=exc.code,
                    detail=exc.detail,
                    http_status=response.status,
                    billed_unknown=True,
                    response_sha256=body_sha,
                    response_bytes=body_bytes,
                )

            try:
                over_cap = self._ledger.settle(reservation, cost_usd=actual)
            except BudgetError as exc:
                self._fail(
                    reservation=reservation,
                    request=request,
                    started=started,
                    code="LEDGER_SETTLE_ERROR",
                    detail=self._sanitize(exc),
                    http_status=response.status,
                    billed_unknown=True,
                    response_sha256=body_sha,
                    response_bytes=body_bytes,
                )

            response_model = envelope.get("model")
            model_match = isinstance(response_model, str) and response_model == self._model_id
            if not model_match:
                self._fail(
                    reservation=reservation,
                    request=request,
                    started=started,
                    code="MODEL_MISMATCH",
                    detail=f"response model is not the pinned model",
                    http_status=response.status,
                    actual_usd=actual,
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                    cost_source=cost_source,
                    response_sha256=body_sha,
                    response_bytes=body_bytes,
                    model_match=False,
                )
            if over_cap:
                self._fail(
                    reservation=reservation,
                    request=request,
                    started=started,
                    code="COST_OVER_CAP",
                    detail="observed cost exceeded the hard spend cap",
                    http_status=response.status,
                    actual_usd=actual,
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                    cost_source=cost_source,
                    response_sha256=body_sha,
                    response_bytes=body_bytes,
                    model_match=True,
                )

            choices = envelope.get("choices")
            if not isinstance(choices, list) or not choices:
                self._fail(
                    reservation=reservation,
                    request=request,
                    started=started,
                    code="RESPONSE_NO_CHOICES",
                    detail="response has no choices",
                    http_status=response.status,
                    actual_usd=actual,
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                    cost_source=cost_source,
                    response_sha256=body_sha,
                    response_bytes=body_bytes,
                    model_match=True,
                )
            if len(choices) != 1:
                self._fail(
                    reservation=reservation,
                    request=request,
                    started=started,
                    code="RESPONSE_MULTIPLE_CHOICES",
                    detail=f"expected one choice, got {len(choices)}",
                    http_status=response.status,
                    actual_usd=actual,
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                    cost_source=cost_source,
                    response_sha256=body_sha,
                    response_bytes=body_bytes,
                    model_match=True,
                )
            choice = choices[0]
            if not isinstance(choice, Mapping):
                self._fail(
                    reservation=reservation,
                    request=request,
                    started=started,
                    code="RESPONSE_CHOICE_SHAPE",
                    detail="choice is not an object",
                    http_status=response.status,
                    actual_usd=actual,
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                    cost_source=cost_source,
                    response_sha256=body_sha,
                    response_bytes=body_bytes,
                    model_match=True,
                )
            if "index" in choice and choice.get("index") != 0:
                self._fail(
                    reservation=reservation,
                    request=request,
                    started=started,
                    code="RESPONSE_CHOICE_INDEX",
                    detail="choice index is not zero",
                    http_status=response.status,
                    actual_usd=actual,
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                    cost_source=cost_source,
                    response_sha256=body_sha,
                    response_bytes=body_bytes,
                    model_match=True,
                )
            finish_reason = choice.get("finish_reason")
            if finish_reason == "length":
                self._fail(
                    reservation=reservation,
                    request=request,
                    started=started,
                    code="RESPONSE_TRUNCATED",
                    detail="provider stopped at max_tokens",
                    http_status=response.status,
                    actual_usd=actual,
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                    cost_source=cost_source,
                    response_sha256=body_sha,
                    response_bytes=body_bytes,
                    model_match=True,
                    finish_reason=finish_reason,
                )
            if finish_reason == "content_filter":
                self._fail(
                    reservation=reservation,
                    request=request,
                    started=started,
                    code="RESPONSE_CONTENT_FILTERED",
                    detail="provider content filter",
                    http_status=response.status,
                    actual_usd=actual,
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                    cost_source=cost_source,
                    response_sha256=body_sha,
                    response_bytes=body_bytes,
                    model_match=True,
                    finish_reason=finish_reason,
                )
            message = choice.get("message")
            if not isinstance(message, Mapping):
                self._fail(
                    reservation=reservation,
                    request=request,
                    started=started,
                    code="RESPONSE_MESSAGE_SHAPE",
                    detail="message is not an object",
                    http_status=response.status,
                    actual_usd=actual,
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                    cost_source=cost_source,
                    response_sha256=body_sha,
                    response_bytes=body_bytes,
                    model_match=True,
                )
            if message.get("role") != "assistant":
                self._fail(
                    reservation=reservation,
                    request=request,
                    started=started,
                    code="RESPONSE_ROLE",
                    detail="message role is not assistant",
                    http_status=response.status,
                    actual_usd=actual,
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                    cost_source=cost_source,
                    response_sha256=body_sha,
                    response_bytes=body_bytes,
                    model_match=True,
                )
            if message.get("tool_calls"):
                self._fail(
                    reservation=reservation,
                    request=request,
                    started=started,
                    code="RESPONSE_TOOL_CALLS",
                    detail="tool calls are not accepted",
                    http_status=response.status,
                    actual_usd=actual,
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                    cost_source=cost_source,
                    response_sha256=body_sha,
                    response_bytes=body_bytes,
                    model_match=True,
                )
            content = message.get("content")
            if not isinstance(content, str) or not content.strip():
                self._fail(
                    reservation=reservation,
                    request=request,
                    started=started,
                    code="RESPONSE_EMPTY_CONTENT",
                    detail="message content is not a non-empty string",
                    http_status=response.status,
                    actual_usd=actual,
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                    cost_source=cost_source,
                    response_sha256=body_sha,
                    response_bytes=body_bytes,
                    model_match=True,
                )

            self._record(
                reservation=reservation,
                request=request,
                status="ok",
                started=started,
                http_status=response.status,
                error_code=None,
                actual_usd=actual,
                billed_unknown=False,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                cost_source=cost_source,
                response_sha256=body_sha,
                response_bytes=body_bytes,
                content=content,
                model_match=True,
                finish_reason=finish_reason,
            )
            return Completion(
                text=content,
                finish_reason=finish_reason,
                response_sha256=body_sha,
                http_status=response.status,
            )
        finally:
            self._lock.release()

    def complete(self, request: JudgeRequest) -> str:
        """Compatibility wrapper returning only the reply text.

        The judge uses :meth:`completion` so ``finish_reason`` and the response
        digest reach the receipt; older callers keep the text-only contract.
        """

        return self.completion(request).text

    def accounting_snapshot(self) -> dict[str, Any]:
        attempts = [attempt.as_dict() for attempt in self._attempts]
        estimated = sum((attempt.reserved_usd for attempt in self._attempts), Decimal("0"))
        settled = sum(
            (
                attempt.actual_usd
                if attempt.actual_usd is not None
                else attempt.reserved_usd
                for attempt in self._attempts
            ),
            Decimal("0"),
        )
        request_count_matches = len(self._attempts) == self._ledger.requests
        spend_matches = _money(settled) == _money(self._ledger.spent)
        unsettled_are_billed_unknown = all(
            attempt.actual_usd is not None or attempt.billed_unknown
            for attempt in self._attempts
        )
        return {
            "attempted_requests": len(self._attempts),
            "ledger_requests": self._ledger.requests,
            "estimated_cost_usd": str(_money(estimated)),
            "settled_cost_usd": str(_money(settled)),
            "ledger_spent_usd": str(_money(self._ledger.spent)),
            "request_count_matches": request_count_matches,
            "spend_matches": spend_matches,
            "unsettled_are_billed_unknown": unsettled_are_billed_unknown,
            "ledger_over_cap": self._ledger.over_cap,
            "consistent": (
                request_count_matches
                and spend_matches
                and unsettled_are_billed_unknown
                and not self._ledger.over_cap
            ),
            "attempts": attempts,
        }
