"""Frozen model, chat template, answer contract and completion parser for the Glimmer archive eval.

The parser is deliberately separate from the corpus. It reads the special-token wire form the pinned
Muse Glimmer template writes, keeps the ``to=self`` reasoning out of the answer, and parses only the
final ``to=user`` segment.
"""

from __future__ import annotations

import hashlib
import re
from datetime import date
from pathlib import Path

MODEL = "meta-models/Muse-Glimmer-30B"
REVISION = "1297fd7dfeac4598948a5d15886968435c81c2b7"
TEMPLATE_PATH = "jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja"
REPO_ROOT = Path(__file__).resolve().parents[2]
TEMPLATE_FILE = REPO_ROOT / TEMPLATE_PATH

ANSWERABLE = "answerable"
INSUFFICIENT = "insufficient"
REFUSAL = "INSUFFICIENT"
NO_CITATIONS = "NONE"
ANSWER_FORMAT = "CITE: <document ids|NONE>\nANSWER: <integer or YYYY-MM-DD|INSUFFICIENT>"
USER_HEADER = "Archive dossier"
SYSTEM_PROMPT = (
    "You are reading a closed archive. Use only the documents in the user message; do not use outside "
    "knowledge. Each document has an id. Cite every document that states the fact you use, by id, in the "
    "CITE line. If no document states the fact, or a document names the subject but omits the value, or two "
    "documents give different values for the same fact, answer INSUFFICIENT and cite NONE. Give a brief "
    "evidence summary first, then reply with exactly two lines:\n"
    "CITE: <comma-separated document ids, or NONE>\n"
    "ANSWER: <integer or YYYY-MM-DD, or INSUFFICIENT>"
)

START = "<|start|>"
MESSAGE = "<|message|>"
EOM = "<|eom|>"
EOT = "<|eot|>"
ASSISTANT = START + "assistant"

CITE_LINE = re.compile(r"CITE\s*:\s*(.*)", re.IGNORECASE)
ANSWER_LINE = re.compile(r"ANSWER\s*:\s*(.*)", re.IGNORECASE)
INTEGER = re.compile(r"[+-]?\d+")
ISO_DATE = re.compile(r"\d{4}-\d{2}-\d{2}")
CITATION_SPLIT = re.compile(r"[,\s]+")
CITATION_TRIM = "[](){}.,;:'\"`"


def sha256_bytes(data: bytes) -> str:
    """Return the lowercase SHA-256 of bytes."""
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    """Return the lowercase SHA-256 of a file."""
    return sha256_bytes(Path(path).read_bytes())


def template_sha256() -> str:
    """Return the pinned template's SHA-256."""
    return sha256_file(TEMPLATE_FILE)


def is_date(value: str) -> bool:
    """Whether text is a valid ISO date."""
    if not ISO_DATE.fullmatch(value):
        return False
    try:
        date.fromisoformat(value)
    except ValueError:
        return False
    return True


def format_target(label: dict) -> str:
    """Render the two-line assistant target from a label."""
    citations = ", ".join(label["citations"]) if label["citations"] else NO_CITATIONS
    answer = label["answer"] if label["status"] == ANSWERABLE else REFUSAL
    return f"CITE: {citations}\nANSWER: {answer}"


def _as_segments(completion: str) -> list[str]:
    """Split a completion into assistant segments, restoring the prompt's trailing marker."""
    text = completion
    if not text.lstrip().startswith(START):
        text = ASSISTANT + text
    return [segment for segment in text.split(START) if segment]


def _parse_segment(segment: str) -> dict:
    """Parse one assistant segment into recipient and body."""
    segment = segment.strip()
    if segment.startswith("assistant"):
        segment = segment[len("assistant") :].lstrip()
    recipient = None
    body = ""
    if segment.startswith("to="):
        header, separator, body = segment.partition(MESSAGE)
        if separator:
            recipient = header[len("to=") :].strip()
    elif segment.startswith(MESSAGE):
        body = segment[len(MESSAGE) :]
    else:
        header, separator, body = segment.partition(MESSAGE)
        if separator and header.startswith("to="):
            recipient = header[len("to=") :].strip()
    body = body.split(EOT)[0].split(EOM)[0].strip()
    return {"recipient": recipient, "body": body, "complete": bool(body)}


def parse_completion(completion: str) -> dict:
    """Split an assistant completion into its reasoning and final answer segments.

    The template writes ``<|start|>assistant to=self<|message|>...<|eom|>`` for reasoning and
    ``<|start|>assistant to=user<|message|>...<|eot|>`` for the answer. Only a non-``self`` segment is
    the final answer; an empty one is a missing final answer, not an empty refusal.
    """
    segments = [_parse_segment(segment) for segment in _as_segments(completion)]
    thinking = [segment["body"] for segment in segments if segment["recipient"] == "self" and segment["body"]]
    final_segments = [segment for segment in segments if segment["recipient"] == "user"]
    if not final_segments:
        final_segments = [segment for segment in segments if segment["recipient"] != "self"]
    final = final_segments[-1] if final_segments else None
    return {
        "thinking": "\n".join(thinking),
        "final": final["body"] if final else "",
        "missing_final": final is None or not final["body"],
        "recipient": final["recipient"] if final else None,
        "segments": segments,
    }


def _parse_citations(raw: str) -> tuple[str, ...]:
    """Parse the CITE payload into a sorted, deduplicated set of ids."""
    value = raw.strip().strip(".,;:")
    if value.upper() in {"", NO_CITATIONS, "-"}:
        return ()
    tokens = {
        token.strip(CITATION_TRIM).upper() for token in CITATION_SPLIT.split(value) if token.strip(CITATION_TRIM)
    }
    return tuple(sorted(tokens))


def parse_response(completion: str) -> dict:
    """Parse the final answer segment into citations, answer and refusal.

    A malformed final segment returns an ``error`` and no answer. Reasoning is never searched for an
    answer, so a correct line written only to ``to=self`` does not score.
    """
    parsed = parse_completion(completion)
    result = {
        "citations": (),
        "answer": None,
        "refusal": False,
        "error": None,
        "thinking": parsed["thinking"],
        "final": parsed["final"],
        "missing_final": parsed["missing_final"],
        "recipient": parsed["recipient"],
    }
    if parsed["missing_final"]:
        result["error"] = "missing final answer segment"
        return result
    lines = [line.strip() for line in parsed["final"].splitlines() if line.strip()]
    if len(lines) != 2:
        result["error"] = f"expected exactly two lines, got {len(lines)}"
        return result
    cite_match = CITE_LINE.fullmatch(lines[0])
    answer_match = ANSWER_LINE.fullmatch(lines[1])
    if cite_match is None or answer_match is None:
        result["error"] = "expected CITE then ANSWER"
        return result
    citations = _parse_citations(cite_match.group(1))
    raw_answer = answer_match.group(1).strip().strip(".,;:")
    result["citations"] = citations
    if raw_answer.upper() == REFUSAL:
        result["refusal"] = True
        return result
    if INTEGER.fullmatch(raw_answer):
        result["answer"] = int(raw_answer)
        return result
    if is_date(raw_answer):
        result["answer"] = raw_answer
        return result
    result["error"] = f"bad ANSWER {raw_answer!r}"
    return result
