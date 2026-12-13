"""Pre-run bill gate and hard spend caps.

The live gate is closed until a human records:

* the bill readback time, source and observed balance;
* explicit confirmation of the caps (not the proposal values);
* a confirmed price book from the same recorded catalog.

The stub gate is open only because the stub cannot bill.  A stub run is always
marked ``simulated=True`` and never claims a live cost.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal, InvalidOperation
import json
from pathlib import Path
from typing import Any, Iterable, Mapping


class BudgetError(ValueError):
    """The budget document is malformed."""


class BudgetBlocked(RuntimeError):
    def __init__(self, reasons: Iterable[str]):
        self.reasons = tuple(dict.fromkeys(reasons))
        super().__init__("; ".join(self.reasons) if self.reasons else "budget blocked")


@dataclass(frozen=True)
class GateResult:
    mode: str
    allowed: bool
    simulated: bool
    reasons: tuple[str, ...]
    warnings: tuple[str, ...]
    request_cap: int | None
    spend_cap_usd: Decimal | None
    balance_usd: Decimal | None
    price_book_digest: str | None


@dataclass(frozen=True)
class Estimate:
    requests: int
    input_tokens: int
    output_tokens: int
    cost_usd: Decimal
    per_model: dict[str, str]


@dataclass(frozen=True)
class Reservation:
    """One reserved request slot.  Settlement replaces its worst-case cost."""

    index: int
    reserved_usd: Decimal


def _decimal(value: Any, field: str, *, allow_zero: bool = False) -> Decimal:
    if isinstance(value, bool):
        raise BudgetError(f"{field} must be a number or decimal string, not bool")
    try:
        parsed = Decimal(str(value))
    except (InvalidOperation, ValueError) as exc:
        raise BudgetError(f"{field} is not a decimal number") from exc
    if not parsed.is_finite():
        raise BudgetError(f"{field} must be finite")
    if parsed < 0 or (parsed == 0 and not allow_zero):
        raise BudgetError(f"{field} must be positive")
    return parsed


def _positive_int(value: Any, field: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise BudgetError(f"{field} must be a positive integer")
    return value


def _parse_timestamp(value: Any, field: str) -> datetime:
    if not isinstance(value, str) or not value.strip():
        raise BudgetError(f"{field} must be an ISO-8601 timestamp")
    text = value.strip().replace("Z", "+00:00")
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError as exc:
        raise BudgetError(f"{field} is not ISO-8601") from exc
    if parsed.tzinfo is None:
        raise BudgetError(f"{field} must include a timezone offset")
    return parsed


def load_budget(path: Path) -> dict[str, Any]:
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise BudgetError(f"cannot read budget document {path}: {exc}") from exc
    if not isinstance(document, dict):
        raise BudgetError("budget document must be a JSON object")
    if document.get("currency") != "USD":
        raise BudgetError("only USD is supported by this preparation")
    limits = document.get("limits")
    if not isinstance(limits, dict):
        raise BudgetError("limits must be an object")
    _positive_int(limits.get("max_requests"), "limits.max_requests")
    _positive_int(limits.get("max_input_tokens_per_request"), "limits.max_input_tokens_per_request")
    _positive_int(limits.get("max_output_tokens_per_request"), "limits.max_output_tokens_per_request")
    _positive_int(limits.get("max_wall_clock_seconds"), "limits.max_wall_clock_seconds")
    _decimal(limits.get("max_total_usd"), "limits.max_total_usd")
    return document


def _price_book_digest(price_book: Mapping[str, Any]) -> str:
    from .canonical import sha256_text

    return sha256_text(
        json.dumps(price_book, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    )


def gate(document: Mapping[str, Any], mode: str) -> GateResult:
    if mode not in {"live", "stub"}:
        raise BudgetError("mode must be live or stub")
    if mode == "stub":
        stub = document.get("stub")
        allowed = isinstance(stub, Mapping) and stub.get("allowed") is True
        reasons = [] if allowed else ["STUB_DISABLED"]
        return GateResult(
            mode="stub",
            allowed=allowed,
            simulated=True,
            reasons=tuple(reasons),
            warnings=(
                "stub mode cannot bill and cannot spend; its scores are not authoritative",
            ),
            request_cap=None,
            spend_cap_usd=Decimal("0"),
            balance_usd=None,
            price_book_digest=None,
        )

    reasons: list[str] = []
    warnings: list[str] = []

    if document.get("confirmed") is not True:
        reasons.append("BILL_UNCONFIRMED")

    receipt = document.get("receipt")
    if not isinstance(receipt, Mapping):
        reasons.append("RECEIPT_MISSING")
        receipt = {}
    if not isinstance(receipt.get("source"), str) or not receipt["source"].strip():
        reasons.append("RECEIPT_SOURCE_MISSING")
    try:
        _parse_timestamp(receipt.get("observed_at"), "receipt.observed_at")
    except BudgetError:
        reasons.append("BALANCE_TIME_MISSING")
    balance: Decimal | None = None
    try:
        balance = _decimal(receipt.get("balance_usd"), "receipt.balance_usd")
    except BudgetError:
        reasons.append("BALANCE_MISSING")

    try:
        if document.get("confirmed") is True:
            _parse_timestamp(document.get("confirmed_at"), "confirmed_at")
    except BudgetError:
        reasons.append("CONFIRMATION_TIME_MISSING")

    limits = document.get("limits")
    if not isinstance(limits, Mapping):
        reasons.append("LIMITS_MISSING")
        limits = {}
    if limits.get("confirmed") is not True:
        reasons.append("LIMITS_UNCONFIRMED")
    request_cap: int | None = None
    try:
        request_cap = _positive_int(limits.get("max_requests"), "limits.max_requests")
    except BudgetError:
        reasons.append("REQUEST_CAP_INVALID")
    spend_cap: Decimal | None = None
    try:
        spend_cap = _decimal(limits.get("max_total_usd"), "limits.max_total_usd")
    except BudgetError:
        reasons.append("SPEND_CAP_INVALID")
    if balance is not None and spend_cap is not None and spend_cap > balance:
        reasons.append("SPEND_CAP_EXCEEDS_BALANCE")

    try:
        _positive_int(
            limits.get("max_input_tokens_per_request"),
            "limits.max_input_tokens_per_request",
        )
        _positive_int(
            limits.get("max_output_tokens_per_request"),
            "limits.max_output_tokens_per_request",
        )
        _positive_int(limits.get("max_wall_clock_seconds"), "limits.max_wall_clock_seconds")
    except BudgetError:
        reasons.append("REQUEST_LIMIT_INVALID")

    price_book = document.get("price_book")
    digest = None
    if not isinstance(price_book, Mapping):
        reasons.append("PRICE_BOOK_MISSING")
        price_book = {}
    if price_book.get("status") != "confirmed":
        reasons.append("PRICE_BOOK_UNCONFIRMED")
    else:
        digest = _price_book_digest(price_book)
    try:
        _parse_timestamp(price_book.get("observed_at"), "price_book.observed_at")
    except BudgetError:
        reasons.append("PRICE_BOOK_TIME_MISSING")
    models = price_book.get("models")
    if not isinstance(models, Mapping) or not models:
        reasons.append("PRICE_BOOK_EMPTY")
    else:
        for model_id, entry in models.items():
            if not isinstance(entry, Mapping):
                reasons.append(f"PRICE_ENTRY_INVALID:{model_id}")
                continue
            try:
                _decimal(entry.get("input_usd_per_mtok"), f"price.{model_id}.input")
                _decimal(entry.get("output_usd_per_mtok"), f"price.{model_id}.output")
            except BudgetError:
                reasons.append(f"PRICE_ENTRY_INVALID:{model_id}")

    if reasons:
        warnings.append("live calls remain blocked; no request may be sent")
    return GateResult(
        mode="live",
        allowed=not reasons,
        simulated=False,
        reasons=tuple(dict.fromkeys(reasons)),
        warnings=tuple(warnings),
        request_cap=request_cap,
        spend_cap_usd=spend_cap,
        balance_usd=balance,
        price_book_digest=digest,
    )


def require_live(document: Mapping[str, Any]) -> GateResult:
    result = gate(document, "live")
    if not result.allowed:
        raise BudgetBlocked(result.reasons)
    return result


def estimate_cost(
    units: Iterable[tuple[str, int, int]],
    price_book: Mapping[str, Any],
) -> Estimate:
    """Estimate cost from ``(model_id, input_tokens, output_tokens)`` rows."""

    models = price_book.get("models")
    if not isinstance(models, Mapping) or not models:
        raise BudgetBlocked(["PRICE_BOOK_EMPTY"])
    requests = 0
    input_tokens = 0
    output_tokens = 0
    total = Decimal("0")
    per_model: dict[str, Decimal] = {}
    for model_id, in_tokens, out_tokens in units:
        requests += 1
        input_tokens += in_tokens
        output_tokens += out_tokens
        entry = models.get(model_id)
        if not isinstance(entry, Mapping):
            raise BudgetBlocked([f"PRICE_MISSING:{model_id}"])
        input_price = _decimal(entry.get("input_usd_per_mtok"), f"price.{model_id}.input")
        output_price = _decimal(entry.get("output_usd_per_mtok"), f"price.{model_id}.output")
        cost = (
            Decimal(in_tokens) / Decimal(1_000_000) * input_price
            + Decimal(out_tokens) / Decimal(1_000_000) * output_price
        )
        total += cost
        per_model[model_id] = per_model.get(model_id, Decimal("0")) + cost
    return Estimate(
        requests=requests,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        cost_usd=total.quantize(Decimal("0.000001")),
        per_model={key: str(value.quantize(Decimal("0.000001"))) for key, value in sorted(per_model.items())},
    )


def check_estimate(estimate: Estimate, result: GateResult) -> list[str]:
    if not result.allowed:
        return list(result.reasons)
    reasons: list[str] = []
    if result.request_cap is not None and estimate.requests > result.request_cap:
        reasons.append("ESTIMATE_EXCEEDS_REQUEST_CAP")
    if result.spend_cap_usd is not None and estimate.cost_usd > result.spend_cap_usd:
        reasons.append("ESTIMATE_EXCEEDS_SPEND_CAP")
    return reasons


class Ledger:
    """Hard stop before every call; there is no auto-continue path."""

    def __init__(self, result: GateResult):
        if not result.allowed:
            raise BudgetBlocked(result.reasons)
        self.result = result
        self.requests = 0
        self.spent = Decimal("0")
        self.simulated = result.simulated
        self._settled: set[int] = set()
        self._pending: dict[int, Reservation] = {}

    def reserve(self, *, cost_usd: Decimal = Decimal("0")) -> Reservation:
        if not isinstance(cost_usd, Decimal):
            cost_usd = Decimal(str(cost_usd))
        if not cost_usd.is_finite() or cost_usd < 0:
            raise BudgetError("cost_usd must be a finite non-negative decimal")
        if self.result.request_cap is not None and self.requests + 1 > self.result.request_cap:
            raise BudgetBlocked(["LEDGER_REQUEST_CAP"])
        if self.result.spend_cap_usd is not None and self.spent + cost_usd > self.result.spend_cap_usd:
            raise BudgetBlocked(["LEDGER_SPEND_CAP"])
        self.requests += 1
        self.spent += cost_usd
        reservation = Reservation(index=self.requests, reserved_usd=cost_usd)
        self._pending[reservation.index] = reservation
        return reservation

    def settle(self, reservation: Reservation, *, cost_usd: Decimal) -> bool:
        """Replace a reservation's worst-case cost with the observed cost.

        Returns ``True`` when the observed cost pushed cumulative spend above
        the hard cap.  The amount is still recorded (never hidden), and the
        caller must fail the unit closed.
        """

        if not isinstance(reservation, Reservation):
            raise BudgetError("reservation must be a Reservation")
        if not isinstance(cost_usd, Decimal):
            cost_usd = Decimal(str(cost_usd))
        if not cost_usd.is_finite() or cost_usd < 0:
            raise BudgetError("cost_usd must be a finite non-negative decimal")
        if reservation.index <= 0 or reservation.index > self.requests:
            raise BudgetError("reservation does not belong to this ledger")
        if reservation.index in self._settled:
            raise BudgetError("reservation was already settled")
        # Different ledgers can issue equal reservation values. Only the original
        # pending object belongs to this ledger, even when the index and cost match.
        if self._pending.get(reservation.index) is not reservation:
            raise BudgetError("reservation does not belong to this ledger")
        delta = cost_usd - reservation.reserved_usd
        if self.spent + delta < 0:
            raise BudgetError("settlement would make spend negative")
        self.spent += delta
        self._settled.add(reservation.index)
        del self._pending[reservation.index]
        return (
            self.result.spend_cap_usd is not None
            and self.spent > self.result.spend_cap_usd
        )

    @property
    def over_cap(self) -> bool:
        return (
            self.result.spend_cap_usd is not None
            and self.spent > self.result.spend_cap_usd
        )

    def snapshot(self) -> dict[str, Any]:
        return {
            "mode": self.result.mode,
            "simulated": self.simulated,
            "requests": self.requests,
            "spent_usd": str(self.spent),
            "request_cap": self.result.request_cap,
            "spend_cap_usd": (
                None if self.result.spend_cap_usd is None else str(self.result.spend_cap_usd)
            ),
            "over_cap": self.over_cap,
        }
