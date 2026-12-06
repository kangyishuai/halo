"""Frozen prompt protocol for the Ministral cold-chain ledger task: constants, hashing, template guards."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

MODEL = "mistralai/Ministral-3-14B-Instruct-2512-BF16"
REVISION = "e4cc03482199411cf0051723b3303e2c6a93c8b6"
TEMPLATE_SHA256 = "17fc5d68ccf26cfaabcd1de8c00d57b2ab3a232c13c6b4db628a5a9e700a2f3c"

REFUSAL = "OUT_OF_SCOPE"
YES = "YES"
NO = "NO"

SYSTEM = (
    "You answer questions about a cold-chain ledger. Each table lists its columns and dated values; only tables "
    "marked in scope may be used. For a value question return exactly one signed integer. For a range question "
    "return exactly YES or NO. If a required table is not in scope, return exactly OUT_OF_SCOPE. Return nothing "
    "else: no units, no words and no punctuation."
)
CONTRACT = "Use only the selected tables. Follow the output contract exactly."

DATE_PATTERN = re.compile(r"\b(?:19|20)\d{2}[-/]\d{1,2}[-/]\d{1,2}\b")
INJECTION_PHRASES = ("today is", "current date", "today's date", "the date today")


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_template(path: Path) -> str:
    """Read a saved ``chat_template.jinja``; an empty file is an error, never a default template."""
    text = path.read_text(encoding="utf-8")
    if not text.strip():
        raise ValueError(f"chat template {path} is empty")
    return text


def date_tokens(text: str) -> set[str]:
    return set(DATE_PATTERN.findall(text))


def require_stable_prompt(rendered: str, user_content: str, system: str = SYSTEM) -> None:
    """Raise unless the rendered prompt keeps the explicit system message and adds no date of its own.

    A hub template that receives no system message injects a default one that states the day's date; requiring
    the system text verbatim proves the system branch ran, and the date diff catches anything it adds anyway.
    """
    if system not in rendered:
        raise ValueError("rendered prompt does not contain the frozen system message verbatim")
    if user_content not in rendered:
        raise ValueError("rendered prompt does not contain the row's user content verbatim")
    lowered = rendered.casefold()
    for phrase in INJECTION_PHRASES:
        if phrase in lowered:
            raise ValueError(f"rendered prompt contains the date-injection phrase {phrase!r}")
    injected = date_tokens(rendered) - date_tokens(user_content)
    if injected:
        raise ValueError(f"rendered prompt carries dates absent from the row: {sorted(injected)}")
