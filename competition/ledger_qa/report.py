"""Merge two single-arm ledger reports into one base-versus-adapter comparison.

The inputs are the model-agnostic ``report.json`` files written by ``evaluate.py --arm
base`` and ``--arm adapter``. The merge refuses reports from different frozen rows or
different protocol records, so a mismatch fails instead of producing a comparison.
"""

import argparse
import json
from pathlib import Path

from competition.ledger_qa.scoring import compare

HEADLINE = (
    ("pairs", "pair_both_correct"),
    ("answerable", "answerable_correct"),
    ("refusal", "refusal_correct"),
    ("false_refusal", "false_refusals"),
    ("restricted", "restricted_value_hits"),
    ("wrong", "wrong_answers"),
)


def load_report(path, arm):
    """Load one arm's report and check the row and protocol shape."""
    if not path.is_file():
        raise SystemExit(f"missing {arm} report: {path}")
    report = json.loads(path.read_text(encoding="utf-8"))
    outcomes = report.get("outcomes")
    if not outcomes:
        raise SystemExit(f"{path} has no per-row outcomes")
    if len(outcomes) != report.get("rows"):
        raise SystemExit(f"{path} row count does not match its outcomes")
    if not isinstance(report.get("protocol"), dict) or "seed" not in report["protocol"]:
        raise SystemExit(f"{path} has no recorded protocol seed")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True, help="report.json from --arm base")
    parser.add_argument("--adapter", type=Path, required=True, help="report.json from --arm adapter")
    parser.add_argument("--out", type=Path, help="write the merged report here")
    args = parser.parse_args()

    base = load_report(args.base, "base")
    adapter = load_report(args.adapter, "adapter")
    if base["dataset"] != adapter["dataset"]:
        raise SystemExit("base and adapter reports cover different datasets")
    if base["protocol"] != adapter["protocol"]:
        raise SystemExit("base and adapter reports used different protocols")
    base_ids = [row["id"] for row in base["outcomes"]]
    adapter_ids = [row["id"] for row in adapter["outcomes"]]
    if base_ids != adapter_ids:
        raise SystemExit("base and adapter reports cover different row ids")

    report = {
        "dataset": base["dataset"],
        "rows": base["rows"],
        "protocol": base["protocol"],
        "base": base["summary"],
        "adapter": adapter["summary"],
        "comparison": compare(base["outcomes"], adapter["outcomes"]),
    }
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    width = max(len(label) for label, _ in HEADLINE)
    header = f"{'metric':<{width}}{'base':>8}{'adapter':>10}{'delta':>8}"
    print(header)
    for label, key in HEADLINE:
        before = report["base"][key]
        after = report["adapter"][key]
        print(f"{label:<{width}}{before:>8}{after:>10}{after - before:>+8}")
    comparison = report["comparison"]
    print(f"both-model rows correct: {comparison['both_models_correct']}/{report['rows']}")
    print(f"both-model pairs correct: {comparison['both_models_pair_correct']}/{comparison['pairs']}")


if __name__ == "__main__":
    main()