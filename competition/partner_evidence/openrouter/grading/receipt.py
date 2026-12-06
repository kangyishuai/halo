"""Completion receipt shared by transports, the judge and offline fakes.

``Completion`` is the small, explicit boundary between a transport and the
judge.  It keeps the reply text, the provider ``finish_reason`` and the response
digest together so a later receipt can be audited without re-parsing an
ambiguous tuple.  It contains no headers and no credentials.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Completion:
    text: str
    finish_reason: str | None
    response_sha256: str
    http_status: int | None = None
