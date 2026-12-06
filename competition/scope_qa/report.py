"""Compare the base and adapter summaries from one scope-QA run."""

import argparse
import json
import sys
from pathlib import Path


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("adapter", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()

    base = load(args.base)
    adapter = load(args.adapter)
    if base["dataset_sha256"] != adapter["dataset_sha256"]:
        raise SystemExit("base and adapter summaries used different eval rows")
    if base["model"] != adapter["model"] or base["revision"] != adapter["revision"]:
        raise SystemExit("base and adapter summaries used different base models")
    if base["adapter"] is not None:
        raise SystemExit("the base summary already points at an adapter")
    report = {
        "dataset_sha256": base["dataset_sha256"],
        "seed": adapter["seed"],
        "base": {
            "both_correct": base["both_correct"],
            "pair_count": base["pair_count"],
            "counts": base["counts"],
        },
        "adapter": {
            "both_correct": adapter["both_correct"],
            "pair_count": adapter["pair_count"],
            "counts": adapter["counts"],
        },
        "delta_both_correct": adapter["both_correct"] - base["both_correct"],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    sys.stdout.write(json.dumps(report) + "\n")


if __name__ == "__main__":
    main()
