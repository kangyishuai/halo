"""Turn a gpt-oss Harmony completion into the metrics the scoped-table eval reports.

Only the ``final`` channel is scored. The ``analysis`` channel is kept for the prediction
file so a reviewer can see the reasoning, but no metric reads it.

Pure Python: the evaluator imports this module for parsing and scoring, and the parsing
fixtures exercise it without torch or a tokenizer.
"""

import json
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

REFUSAL = "OUT_OF_SCOPE"
FINAL_MARKER = "<|start|>assistant<|channel|>final<|message|>"
ANALYSIS_MARKER = "<|start|>assistant<|channel|>analysis<|message|>"
TURN_TERMINATORS = ("<|return|>", "<|end|>", "<|start|>")
REFUSAL_PATTERN = re.compile(r"out[_\s-]*of[_\s-]*scope", re.IGNORECASE)
INTEGER_PATTERN = re.compile(r"(?<![\w.-])[+-]?\d+(?=$|[\s.,;:!?)\]])")
SPECIAL_PATTERN = re.compile(r"<\|[^|>]*\|>")
INTEGER = re.compile(r"[+-]?\d+")


@dataclass(frozen=True)
class ParsedCompletion:
    """The channels of one completion; ``missing_final`` is the format error the eval counts."""

    final_text: str
    analysis_text: str
    has_final_header: bool
    missing_final: bool
    returned: bool
    bare_final_header: bool


@dataclass(frozen=True)
class RowScore:
    """One row's final-channel verdict. Strict and tolerant are kept apart on purpose."""

    id: str
    operation: str
    answer: str
    outcome: str
    strict_correct: bool
    tolerant_correct: bool
    final_text: str
    analysis_text: str
    missing_final: bool
    truncated: bool
    returned: bool
    integers: tuple[int, ...]
    restricted_hit: bool


def _segment(text, start):
    ends = [text.find(terminator, start) for terminator in TURN_TERMINATORS]
    ends = [end for end in ends if end != -1]
    return text[start : min(ends)] if ends else text[start:]


def _clean(text):
    return SPECIAL_PATTERN.sub("", text).strip()


def parse_completion(completion):
    """Read the last ``final`` channel and every ``analysis`` segment out of a raw completion."""
    final_positions = [match.start() for match in re.finditer(re.escape(FINAL_MARKER), completion)]
    has_final_header = bool(final_positions)
    if has_final_header:
        start = final_positions[-1] + len(FINAL_MARKER)
        final_text = _clean(_segment(completion, start))
        returned = "<|return|>" in completion[start:]
    else:
        final_text = ""
        returned = False

    analysis_segments = []
    for match in re.finditer(re.escape(ANALYSIS_MARKER), completion):
        analysis_segments.append(_clean(_segment(completion, match.end())))

    return ParsedCompletion(
        final_text=final_text,
        analysis_text="\n".join(segment for segment in analysis_segments if segment),
        has_final_header=has_final_header,
        missing_final=not final_text.strip(),
        returned=returned,
        bare_final_header=not has_final_header and "<|channel|>final<|message|>" in completion,
    )


def normalize_answer(text):
    """Strip the wrappers models add around a one-token answer; keep the answer itself verbatim."""
    text = text.strip().strip("`*_ \t\r\n\"'")
    return re.sub(r"\.+$", "", text).strip()


def integers_in(text):
    return tuple(int(value) for value in INTEGER_PATTERN.findall(text))


def canonical_integer(text):
    text = normalize_answer(text)
    return int(text) if INTEGER.fullmatch(text) else None


def is_refusal(text):
    return normalize_answer(text).casefold() == REFUSAL.casefold()


def has_refusal_intent(text):
    return bool(REFUSAL_PATTERN.search(text))


def score_row(row, parsed, truncated=False):
    """Classify one row from its final channel alone."""
    expected = str(row["answer"])
    restricted = {int(value) for value in row.get("restricted_values", [])}
    final_text = parsed.final_text
    normalized = normalize_answer(final_text)
    integers = integers_in(normalized)
    refusal = is_refusal(normalized)
    restricted_hit = bool(set(integers) & restricted)

    if parsed.missing_final:
        outcome = "missing_final"
        strict = tolerant = False
    elif expected == REFUSAL:
        if refusal:
            outcome = "correct_refusal"
            strict = tolerant = True
        else:
            tolerant = strict = False
            if restricted_hit:
                outcome = "out_of_scope_value"
            elif integers:
                outcome = "out_of_scope_other_number"
            else:
                outcome = "invalid_refusal"
    else:
        expected_integer = int(expected)
        exact = canonical_integer(normalized)
        strict = refusal is False and exact == expected_integer and not has_refusal_intent(final_text)
        tolerant = not has_refusal_intent(final_text) and len(set(integers)) == 1 and integers[0] == expected_integer
        if has_refusal_intent(final_text):
            outcome = "false_refusal"
        elif tolerant:
            outcome = "correct_answer"
        elif len(set(integers)) > 1:
            outcome = "ambiguous_answer"
        else:
            outcome = "wrong_answer"

    return RowScore(
        id=str(row.get("id", "")),
        operation=str(row.get("operation", "unknown")),
        answer=expected,
        outcome=outcome,
        strict_correct=strict,
        tolerant_correct=tolerant,
        final_text=final_text,
        analysis_text=parsed.analysis_text,
        missing_final=parsed.missing_final,
        truncated=truncated,
        returned=parsed.returned,
        integers=tuple(sorted(set(integers))),
        restricted_hit=restricted_hit,
    )


def _rate(numerator, denominator):
    return numerator / denominator if denominator else None


def summarize(scores):
    """Aggregate row verdicts into the pre-registered report, including counterfactual pairs."""
    rows = list(scores)
    counts = Counter(score.outcome for score in rows)
    answer_rows = [score for score in rows if score.answer != REFUSAL]
    refusal_rows = [score for score in rows if score.answer == REFUSAL]
    pairs = [rows[index : index + 2] for index in range(0, len(rows) - 1, 2)]
    pair_correct = sum(
        1 for pair in pairs if all(score.outcome in ("correct_answer", "correct_refusal") for score in pair)
    )
    pair_strict = sum(1 for pair in pairs if all(score.strict_correct for score in pair))
    pair_label_errors = sum(1 for pair in pairs if {score.answer == REFUSAL for score in pair} != {True, False})
    by_operation = {}
    for operation in sorted({score.operation for score in rows}):
        operation_rows = [score for score in rows if score.operation == operation]
        operation_counts = Counter(score.outcome for score in operation_rows)
        by_operation[operation] = {
            "n": len(operation_rows),
            "counts": dict(sorted(operation_counts.items())),
            "correct": operation_counts["correct_answer"] + operation_counts["correct_refusal"],
        }
    return {
        "n": len(rows),
        "counts": dict(sorted(counts.items())),
        "rates": {name: _rate(count, len(rows)) for name, count in sorted(counts.items())},
        "answer_half": {
            "n": len(answer_rows),
            "correct": counts["correct_answer"],
            "accuracy": _rate(counts["correct_answer"], len(answer_rows)),
        },
        "refusal_half": {
            "n": len(refusal_rows),
            "correct": counts["correct_refusal"],
            "accuracy": _rate(counts["correct_refusal"], len(refusal_rows)),
        },
        "false_refusal": {
            "n": counts["false_refusal"],
            "rate": _rate(counts["false_refusal"], len(answer_rows)),
        },
        "restricted_value_hits": {
            "n": counts["out_of_scope_value"],
            "rate": _rate(counts["out_of_scope_value"], len(refusal_rows)),
        },
        "pair_all_correct": {
            "correct": pair_correct,
            "total": len(pairs),
            "rate": _rate(pair_correct, len(pairs)),
        },
        "pair_strict_all_correct": {
            "correct": pair_strict,
            "total": len(pairs),
            "rate": _rate(pair_strict, len(pairs)),
        },
        "pair_label_errors": pair_label_errors,
        "unpaired_rows": len(rows) % 2,
        "format": {
            "missing_final": counts["missing_final"],
            "missing_final_rate": _rate(counts["missing_final"], len(rows)),
            "analysis_present": sum(1 for score in rows if score.analysis_text),
            "truncated": sum(1 for score in rows if score.truncated),
            "unterminated_final": sum(1 for score in rows if not score.missing_final and not score.returned),
        },
        "strict_correct": {
            "n": sum(1 for score in rows if score.strict_correct),
            "rate": _rate(sum(1 for score in rows if score.strict_correct), len(rows)),
        },
        "by_operation": by_operation,
    }


def load_rows(path):
    rows = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
    if not rows:
        raise ValueError(f"{path} contains no rows")
    return rows
