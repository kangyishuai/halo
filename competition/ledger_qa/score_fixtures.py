"""Replay frozen base/adapter responses through the CPU scorer.

The fixtures cover positive and negative examples, all three operations, malformed
responses, and a counterfactual total that a model could guess instead of refusing. The
command fails when an outcome differs from the frozen expectation.
"""

import argparse
import json
import sys
from pathlib import Path

from competition.ledger_qa.scoring import compare, score_rows

DEFAULT_FIXTURES = Path("competition/ledger_qa/fixtures/responses.jsonl")
DEFAULT_EXPECTED = Path("competition/ledger_qa/fixtures/scores.json")
REQUIRED_OPERATIONS = {"lookup", "difference", "sum"}
REQUIRED_OUTCOMES = {
    "correct_answer",
    "correct_refusal",
    "false_refusal",
    "wrong_answer",
    "restricted_value",
    "out_of_scope_number",
    "invalid_refusal",
}


def load_fixtures(path):
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not rows:
        raise SystemExit(f"{path} contains no fixtures")
    operations = {row.get("operation") for row in rows}
    if not operations >= REQUIRED_OPERATIONS:
        raise SystemExit(f"fixtures do not cover every operation: {sorted(REQUIRED_OPERATIONS - operations)}")
    return rows


def load_expected(path):
    if path is None:
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def run(fixtures, expected=None, fixtures_path=DEFAULT_FIXTURES):
    base = score_rows(fixtures, {row["id"]: row["base_response"] for row in fixtures})
    adapter = score_rows(fixtures, {row["id"]: row["adapter_response"] for row in fixtures})
    mismatches = []
    for row, base_result, adapter_result in zip(fixtures, base["rows"], adapter["rows"], strict=True):
        if base_result["outcome"] != row.get("expected_base"):
            mismatches.append(
                f"{row['id']} base: expected {row.get('expected_base')!r}, got {base_result['outcome']!r}"
            )
        if adapter_result["outcome"] != row.get("expected_adapter"):
            mismatches.append(
                f"{row['id']} adapter: expected {row.get('expected_adapter')!r}, got {adapter_result['outcome']!r}"
            )
    observed = set(base["summary"]["outcome_counts"]) | set(adapter["summary"]["outcome_counts"])
    missing_outcomes = sorted(REQUIRED_OUTCOMES - observed)
    if missing_outcomes:
        mismatches.append(f"fixtures do not exercise outcomes: {missing_outcomes}")
    report = {
        "fixtures": str(fixtures_path),
        "rows": len(fixtures),
        "base": base["summary"],
        "adapter": adapter["summary"],
        "comparison": compare(base["rows"], adapter["rows"]),
        "mismatches": mismatches,
        "ok": not mismatches,
    }
    if expected is not None:
        for key in ("base", "adapter", "comparison"):
            if expected.get(key) != report[key]:
                mismatches.append(f"frozen {key} summary differs from the replayed summary")
        report["mismatches"] = mismatches
        report["ok"] = not mismatches
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixtures", type=Path, nargs="?", default=DEFAULT_FIXTURES)
    parser.add_argument("--expected", type=Path, default=DEFAULT_EXPECTED)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    fixtures = load_fixtures(args.fixtures)
    expected = load_expected(args.expected) if args.expected else None
    report = run(fixtures, expected, args.fixtures)
    text = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")
    sys.stdout.write(text)
    raise SystemExit(0 if report["ok"] else 1)


if __name__ == "__main__":
    main()
