"""Write a runtime SFT config with absolute dataset and output paths."""

import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()

    values = {"dataset": args.dataset, "output_dir": args.output_dir}
    lines = []
    seen = set()
    for line in args.config.read_text(encoding="utf-8").splitlines():
        key = line.split(":", 1)[0] if ":" in line else ""
        if key in values:
            lines.append(f"{key}: {json.dumps(values[key])}")
            seen.add(key)
        else:
            lines.append(line)
    missing = set(values) - seen
    if missing:
        raise SystemExit(f"config lacks keys: {sorted(missing)}")
    args.output.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
