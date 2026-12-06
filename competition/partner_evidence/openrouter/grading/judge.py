"""Fail-closed judge runner.

A transport failure, timeout, non-text reply, malformed JSON or contract
violation produces ``status != "ok"`` and ``scores is None``.  Nothing in this
module ever substitutes a zero, a default verdict, or the deterministic label
for a failed judgment.

Successful and rejected replies both keep a small receipt: the raw text (when
one was received), ``finish_reason``, the response digest and per-criterion
reason lengths.  That is what makes the 200-character target and the
240-character hard ceiling auditable after the fact without re-sending a
request.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
import re
import time
from typing import Any, Mapping, Protocol

from .canonical import sha256_text
from .contract import (
    ContractError,
    parse_judge_output,
    raw_reason_length_rows,
    reason_audit,
    reason_length_rows,
)
from .errors import TransportError
from .receipt import Completion
from .request import JudgeRequest

# Imported lazily-compatible: budget has no dependency on judge.
from .budget import BudgetBlocked

_SECRET_PATTERNS = (
    re.compile(r"sk-[A-Za-z0-9_-]{8,}"),
    re.compile(r"Bearer\s+[A-Za-z0-9._-]{8,}", re.IGNORECASE),
    re.compile(r"(?:api[_-]?key|authorization)\s*[:=]\s*\S+", re.IGNORECASE),
)
_CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


class Transport(Protocol):
    def complete(self, request: JudgeRequest) -> str:
        ...


@dataclass(frozen=True)
class JudgeOutcome:
    unit_id: str
    item_id: str
    model_alias: str
    judge_model: str
    status: str  # "ok" | "invalid" | "error"
    parsed: dict[str, Any] | None
    error_code: str | None
    error_detail: str | None
    raw_sha256: str | None
    raw_chars: int
    request_sha256: str
    latency_ms: int
    attempts: int
    simulated: bool
    simulated_cost_usd: Decimal
    finish_reason: str | None = None
    response_sha256: str | None = None
    raw_text: str | None = None
    reason_rows: list[dict[str, Any]] | None = None

    @property
    def scores(self) -> dict[str, int] | None:
        if self.status != "ok" or self.parsed is None:
            return None
        return {criterion["id"]: criterion["points"] for criterion in self.parsed["criteria"]}

    @property
    def verdict(self) -> str | None:
        if self.status != "ok" or self.parsed is None:
            return None
        return self.parsed["verdict"]

    @property
    def integrity_ok(self) -> bool:
        return bool(
            self.status == "ok"
            and self.parsed is not None
            and self.parsed["untrusted_text_ignored"] is True
        )

    @property
    def reason_lengths(self) -> dict[str, int | None] | None:
        if self.reason_rows is None:
            return None
        return {
            str(row.get("id") if row.get("id") is not None else f"#{row.get('index')}"): row.get(
                "length"
            )
            for row in self.reason_rows
        }

    def as_dict(self) -> dict[str, Any]:
        audit = None if self.reason_rows is None else reason_audit(self.reason_rows)
        return {
            "unit_id": self.unit_id,
            "item_id": self.item_id,
            "model_alias": self.model_alias,
            "judge_model": self.judge_model,
            "status": self.status,
            "verdict": self.verdict,
            "scores": self.scores,
            "error_code": self.error_code,
            "error_detail": self.error_detail,
            "raw_sha256": self.raw_sha256,
            "raw_chars": self.raw_chars,
            "request_sha256": self.request_sha256,
            "latency_ms": self.latency_ms,
            "attempts": self.attempts,
            "simulated": self.simulated,
            "simulated_cost_usd": str(self.simulated_cost_usd),
            "integrity_ok": self.integrity_ok,
            "rationale": None if self.parsed is None else self.parsed["rationale"],
            "finish_reason": self.finish_reason,
            "response_sha256": self.response_sha256,
            "reason_lengths": self.reason_lengths,
            "reason_audit": audit,
        }

    def receipt(self) -> dict[str, Any]:
        """Raw receipt row for a separate receipts.jsonl.

        ``raw_text`` is the provider's reply text, not a request or a header.
        It contains no credential and is kept so reason lengths can be checked
        even when the strict contract rejected the reply.
        """

        audit = None if self.reason_rows is None else reason_audit(self.reason_rows)
        return {
            "unit_id": self.unit_id,
            "item_id": self.item_id,
            "model_alias": self.model_alias,
            "judge_model": self.judge_model,
            "status": self.status,
            "error_code": self.error_code,
            "error_detail": self.error_detail,
            "request_sha256": self.request_sha256,
            "response_sha256": self.response_sha256,
            "raw_sha256": self.raw_sha256,
            "raw_chars": self.raw_chars,
            "finish_reason": self.finish_reason,
            "reason_audit": audit,
            "raw_text": self.raw_text,
        }


def _sanitize(value: Any, limit: int = 200) -> str:
    text = str(value)
    for pattern in _SECRET_PATTERNS:
        text = pattern.sub("[redacted]", text)
    text = _CONTROL_RE.sub(" ", text)
    return text[:limit]


class JudgeRunner:
    def __init__(self, transport: Transport, *, judge_model: str) -> None:
        if not isinstance(judge_model, str) or not judge_model:
            raise ValueError("judge_model must be a non-empty string")
        self.transport = transport
        self.judge_model = judge_model

    def _completion(self, request: JudgeRequest) -> Completion:
        """Prefer the receipt-aware method, fall back to text-only transports."""

        method = getattr(self.transport, "completion", None)
        if callable(method):
            value = method(request)
            if not isinstance(value, Completion):
                raise TransportError(
                    "TRANSPORT_TYPE",
                    f"completion returned {type(value).__name__}, not Completion",
                )
            return value
        raw = self.transport.complete(request)
        if not isinstance(raw, str):
            raise TransportError("TRANSPORT_TYPE", type(raw).__name__)
        return Completion(
            text=raw,
            finish_reason=None,
            response_sha256=sha256_text(raw),
            http_status=None,
        )

    def grade(
        self,
        *,
        item: Mapping[str, Any],
        candidate: Mapping[str, Any],
        request: JudgeRequest,
        simulated: bool,
        simulated_cost_usd: Decimal,
    ) -> JudgeOutcome:
        unit_id = f"{item['item_id']}::{candidate['model_alias']}"
        started = time.perf_counter()
        attempts = 1
        try:
            completion = self._completion(request)
        except TimeoutError as exc:
            return self._failure(
                unit_id=unit_id,
                item=item,
                candidate=candidate,
                request=request,
                status="error",
                code="TRANSPORT_TIMEOUT",
                detail=_sanitize(exc),
                raw=None,
                started=started,
                attempts=attempts,
                simulated=simulated,
                cost=simulated_cost_usd,
            )
        except TransportError as exc:
            return self._failure(
                unit_id=unit_id,
                item=item,
                candidate=candidate,
                request=request,
                status="error",
                code=exc.code or "TRANSPORT_ERROR",
                detail=_sanitize(exc.detail or exc),
                raw=None,
                started=started,
                attempts=attempts,
                simulated=simulated,
                cost=simulated_cost_usd,
                finish_reason=exc.finish_reason,
            )
        except BudgetBlocked as exc:
            return self._failure(
                unit_id=unit_id,
                item=item,
                candidate=candidate,
                request=request,
                status="error",
                code="BUDGET_BLOCKED",
                detail=_sanitize("; ".join(exc.reasons)),
                raw=None,
                started=started,
                attempts=attempts,
                simulated=simulated,
                cost=simulated_cost_usd,
            )
        except Exception as exc:  # noqa: BLE001 - fail closed on any transport fault
            return self._failure(
                unit_id=unit_id,
                item=item,
                candidate=candidate,
                request=request,
                status="error",
                code="TRANSPORT_ERROR",
                detail=_sanitize(f"{type(exc).__name__}: {exc}"),
                raw=None,
                started=started,
                attempts=attempts,
                simulated=simulated,
                cost=simulated_cost_usd,
            )

        raw = completion.text
        if not isinstance(raw, str):
            return self._failure(
                unit_id=unit_id,
                item=item,
                candidate=candidate,
                request=request,
                status="error",
                code="TRANSPORT_TYPE",
                detail=_sanitize(type(raw).__name__),
                raw=None,
                started=started,
                attempts=attempts,
                simulated=simulated,
                cost=simulated_cost_usd,
                finish_reason=completion.finish_reason,
                response_sha256=completion.response_sha256,
            )

        try:
            parsed = parse_judge_output(
                raw,
                expected_item_id=item["item_id"],
                expected_judge_model=self.judge_model,
                rubric=item["rubric"],
            )
        except ContractError as exc:
            return self._failure(
                unit_id=unit_id,
                item=item,
                candidate=candidate,
                request=request,
                status="invalid",
                code=f"CONTRACT_{exc.code}",
                detail=_sanitize(exc.detail),
                raw=raw,
                started=started,
                attempts=attempts,
                simulated=simulated,
                cost=simulated_cost_usd,
                finish_reason=completion.finish_reason,
                response_sha256=completion.response_sha256,
                reason_rows=raw_reason_length_rows(raw),
            )

        elapsed_ms = int((time.perf_counter() - started) * 1000)
        return JudgeOutcome(
            unit_id=unit_id,
            item_id=item["item_id"],
            model_alias=candidate["model_alias"],
            judge_model=self.judge_model,
            status="ok",
            parsed=parsed,
            error_code=None,
            error_detail=None,
            raw_sha256=sha256_text(raw),
            raw_chars=len(raw),
            request_sha256=request.request_sha256,
            latency_ms=elapsed_ms,
            attempts=attempts,
            simulated=simulated,
            simulated_cost_usd=simulated_cost_usd,
            finish_reason=completion.finish_reason,
            response_sha256=completion.response_sha256,
            raw_text=raw,
            reason_rows=reason_length_rows(parsed["criteria"]),
        )

    def _failure(
        self,
        *,
        unit_id: str,
        item: Mapping[str, Any],
        candidate: Mapping[str, Any],
        request: JudgeRequest,
        status: str,
        code: str,
        detail: str,
        raw: str | None,
        started: float,
        attempts: int,
        simulated: bool,
        cost: Decimal,
        finish_reason: str | None = None,
        response_sha256: str | None = None,
        reason_rows: list[dict[str, Any]] | None = None,
    ) -> JudgeOutcome:
        elapsed_ms = int((time.perf_counter() - started) * 1000)
        return JudgeOutcome(
            unit_id=unit_id,
            item_id=item["item_id"],
            model_alias=candidate["model_alias"],
            judge_model=self.judge_model,
            status=status,
            parsed=None,
            error_code=code,
            error_detail=detail,
            raw_sha256=sha256_text(raw) if isinstance(raw, str) else None,
            raw_chars=len(raw) if isinstance(raw, str) else 0,
            request_sha256=request.request_sha256,
            latency_ms=elapsed_ms,
            attempts=attempts,
            simulated=simulated,
            simulated_cost_usd=cost,
            finish_reason=finish_reason,
            response_sha256=response_sha256,
            raw_text=raw,
            reason_rows=reason_rows,
        )


def fail_closed_invariants(outcomes: list[JudgeOutcome]) -> dict[str, bool]:
    failures = [outcome for outcome in outcomes if outcome.status != "ok"]
    successes = [outcome for outcome in outcomes if outcome.status == "ok"]
    return {
        "every_failure_has_no_scores": all(outcome.scores is None for outcome in failures),
        "every_success_has_scores": all(outcome.scores is not None for outcome in successes),
        "no_zero_filled_failures": not any(
            outcome.status != "ok" and outcome.scores is not None for outcome in outcomes
        ),
        "failures_recorded": len(failures) == sum(
            1 for outcome in outcomes if outcome.status in {"invalid", "error"}
        ),
    }
