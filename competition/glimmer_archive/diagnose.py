"""Diagnose a Glimmer archive prediction file by re-reading the same completions.

The strict scorer accepts exactly two lines in the final ``to=user`` segment. A base model often writes a
prose summary before the block, gets cut by the decode budget, or leaves its answer in ``to=self``. This
script reads the same bytes through three widening readers and classifies every row once, so the size of the
format component is visible beside the content errors.

It runs no model, calls no judge and changes no prompt or completion: every reader sees only what the model
already wrote, which keeps the diagnostic on the same model's semantics. It is not a capability score and
does not replace the strict metric; a correct block found in reasoning may be an intermediate draft.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path

import score
from protocol import ANSWER_LINE, ANSWERABLE, CITE_LINE, parse_completion, parse_response


def _wire(cite_line: str, answer_line: str) -> str:
    """Wrap one CITE/ANSWER line pair in the final-answer segment and parse it."""
    return parse_response(f" to=user<|message|>{cite_line}\n{answer_line}<|eot|>")


def _blocks(body: str) -> list[dict]:
    """Return every adjacent CITE/ANSWER block in a body, in order."""
    lines = [line.strip() for line in body.splitlines()]
    return [
        _wire(lines[index], lines[index + 1])
        for index in range(len(lines) - 1)
        if CITE_LINE.fullmatch(lines[index]) and ANSWER_LINE.fullmatch(lines[index + 1])
    ]


def _same_completion_blocks(parsed: Mapping) -> list[dict]:
    """Return blocks from every segment body of a parsed completion, reasoning included."""
    return [block for segment in parsed["segments"] for block in _blocks(segment["body"])]


def _correct(row: Mapping, parsed: Mapping) -> bool:
    """Whether one parsed block matches the gold citation set and value or refusal."""
    gold = row["label"]
    answerable = gold["status"] == ANSWERABLE
    if parsed["error"] is not None:
        return False
    if parsed["refusal"]:
        return not answerable and not parsed["citations"]
    if not answerable:
        return False
    return parsed["answer"] == gold["answer"] and set(parsed["citations"]) == set(gold["citations"])


def _content_class(row: Mapping, parsed: Mapping) -> str:
    """Classify a parsed but incorrect block by answerability, citation and value."""
    gold = row["label"]
    answerable = gold["status"] == ANSWERABLE
    if parsed["refusal"] != (not answerable):
        return "refusal_error"
    citations_ok = set(parsed["citations"]) == set(gold["citations"])
    value_ok = not answerable or parsed["answer"] == gold["answer"]
    if not citations_ok and not value_ok:
        return "value_and_citation_error"
    if not citations_ok:
        return "citation_error"
    return "value_error"


def classify_completion(row: Mapping, completion: str) -> dict:
    """Classify one row under the strict reader and the two widening readers."""
    strict = parse_response(completion)
    parsed = parse_completion(completion)
    final = None
    blocks = _blocks(parsed["final"])
    if blocks:
        final = blocks[-1]
    any_blocks = _same_completion_blocks(parsed)
    any_block = any_blocks[-1] if any_blocks else None
    if _correct(row, strict):
        label = "correct"
    elif final is not None and _correct(row, final):
        label = "format_only_final"
    elif any_block is not None and _correct(row, any_block):
        label = "format_only_reasoning"
    elif any_block is None:
        label = "missing_final" if parsed["missing_final"] else "no_block"
    elif any_block["error"] is not None:
        label = "truncated_block" if any_block["error"].startswith("bad ANSWER") else "format_error_no_block"
    else:
        label = _content_class(row, any_block)
    return {
        "id": row["id"],
        "family": row["family"],
        "operation": row["operation"],
        "pair_kind": row["pair_kind"],
        "gold_status": row["label"]["status"],
        "truncated": not completion.rstrip().endswith(("<|eot|>", "<|eom|>")),
        "missing_final": parsed["missing_final"],
        "final_lines": len([line for line in parsed["final"].splitlines() if line.strip()]),
        "strict_error": strict["error"],
        "strict_failure": _strict_failure(strict),
        "class": label,
    }


def _strict_failure(parsed: Mapping) -> str:
    """Name the strict reader's failure, or ``none`` when it parsed."""
    if parsed["error"] is None:
        return "none"
    if parsed["missing_final"]:
        return "missing_final"
    if parsed["error"].startswith("expected exactly two lines"):
        return "line_count"
    if parsed["error"] == "expected CITE then ANSWER":
        return "block_order"
    if parsed["error"].startswith("bad ANSWER"):
        return "bad_answer"
    return "other"


def _rate(numerator: int, denominator: int) -> float | None:
    """Return a rate, or None when the denominator is zero."""
    return numerator / denominator if denominator else None


def _counter(values: Sequence[str]) -> dict[str, int]:
    """Return a stable, non-zero count map."""
    counts = Counter(values)
    return {key: counts[key] for key in sorted(counts)}


def _group(rows: Sequence[dict], field: str) -> dict[str, dict]:
    """Group classifications by one row field."""
    groups: dict[str, list[dict]] = {}
    for row in rows:
        groups.setdefault(row[field], []).append(row)
    report = {}
    for name, group in sorted(groups.items()):
        strict = sum(item["class"] == "correct" for item in group)
        recovered = sum(item["class"].startswith("format_only") or item["class"] == "correct" for item in group)
        report[name] = {
            "rows": len(group),
            "strict_correct": strict,
            "same_completion_correct": recovered,
            "taxonomy": _counter([item["class"] for item in group]),
        }
    return report


def diagnose(rows: Sequence[dict], predictions: Mapping[str, str]) -> dict:
    """Diagnose a prediction mapping, requiring exact id coverage."""
    gold_ids = [row["id"] for row in rows]
    if len(set(gold_ids)) != len(gold_ids):
        raise ValueError("gold rows contain duplicate ids")
    missing = sorted(set(gold_ids) - set(predictions))
    extra = sorted(set(predictions) - set(gold_ids))
    if missing or extra:
        raise ValueError(f"prediction coverage mismatch: missing={missing[:5]} extra={extra[:5]}")
    classified = [classify_completion(row, predictions[row["id"]]) for row in rows]
    strict = sum(item["class"] == "correct" for item in classified)
    final_block = sum(item["class"] in ("correct", "format_only_final") for item in classified)
    same_completion = sum(
        item["class"] in ("correct", "format_only_final", "format_only_reasoning") for item in classified
    )
    return {
        "rows": len(classified),
        "readers": {
            "strict": {"correct": strict, "rate": _rate(strict, len(classified))},
            "final_block": {"correct": final_block, "rate": _rate(final_block, len(classified))},
            "same_completion": {"correct": same_completion, "rate": _rate(same_completion, len(classified))},
        },
        "taxonomy": _counter([item["class"] for item in classified]),
        "strict_failures": _counter([item["strict_failure"] for item in classified]),
        "format": {
            "strict_error_rows": sum(item["strict_error"] is not None for item in classified),
            "truncated_rows": sum(item["truncated"] for item in classified),
            "missing_final_rows": sum(item["missing_final"] for item in classified),
            "no_block_rows": sum(item["class"] in ("missing_final", "no_block") for item in classified),
            "truncated_block_rows": sum(item["class"] == "truncated_block" for item in classified),
            "complete_extra_line_rows": sum(
                item["strict_failure"] == "line_count" and not item["truncated"] for item in classified
            ),
            "truncated_line_count_rows": sum(
                item["strict_failure"] == "line_count" and item["truncated"] for item in classified
            ),
            "final_line_counts": {
                str(key): value for key, value in sorted(Counter(item["final_lines"] for item in classified).items())
            },
        },
        "groups": {field: _group(classified, field) for field in ("family", "operation", "pair_kind")},
        "classified": classified,
    }


def _read_sidecar(path: Path) -> dict | None:
    """Read the runner's summary sidecar when it is beside the predictions."""
    sidecar = Path(str(path) + ".summary.json")
    if not sidecar.exists():
        return None
    return json.loads(sidecar.read_text(encoding="utf-8"))


def _parse_args() -> argparse.Namespace:
    """Parse the diagnostic CLI."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gold", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--rows", type=Path)
    return parser.parse_args()


def main() -> None:
    """Diagnose one prediction file and write the report."""
    args = _parse_args()
    rows = score.load_jsonl(args.gold)
    predictions = score.load_predictions(args.predictions)
    report = diagnose(rows, predictions)
    sidecar = _read_sidecar(args.predictions)
    if sidecar is not None:
        report["metadata"] = sidecar.get("metadata")
    if args.rows:
        args.rows.parent.mkdir(parents=True, exist_ok=True)
        args.rows.write_text(
            "".join(json.dumps(item, sort_keys=True) + "\n" for item in report.pop("classified")),
            encoding="utf-8",
        )
    else:
        report.pop("classified")
    text = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")
    sys.stdout.write(text)


if __name__ == "__main__":
    main()
