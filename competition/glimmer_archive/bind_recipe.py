"""Point the fixed Glimmer recipe at generated training data in scratch."""

import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    data = args.dataset.resolve(strict=True)
    lines = args.source.read_text(encoding="utf-8").splitlines()
    matches = [index for index, line in enumerate(lines) if line.startswith("dataset:")]
    if len(matches) != 1:
        raise SystemExit("Expected one top-level dataset field in the fixed recipe")
    lines[matches[0]] = "dataset: " + json.dumps(str(data))
    with args.output.open("x", encoding="utf-8") as stream:
        stream.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
