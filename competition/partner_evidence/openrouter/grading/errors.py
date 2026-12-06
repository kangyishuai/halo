"""Shared typed errors used by judge and transport code.

Keeping :class:`TransportError` in one module means ``JudgeRunner`` catches the
exact class raised by the live transport instead of falling through to the
generic exception handler and losing the stable error code.
"""

from __future__ import annotations


class TransportError(RuntimeError):
    """A transport-level failure with a stable, secret-free code."""

    def __init__(
        self,
        code: str,
        detail: str = "",
        *,
        finish_reason: str | None = None,
    ):
        self.code = code
        self.detail = detail
        self.finish_reason = finish_reason
        super().__init__(f"{code}: {detail}" if detail else code)
