"""Check the training log for a non-finite loss and write its largest peak allocation.

The efficiency callback writes ``training_peak_allocated_gb`` into the Trainer log dict. This reader takes the
maximum it finds and writes one number, in GiB. A logged ``nan`` or ``inf`` loss exits non-zero so the runbook
stops before evaluation. It reads a text file and loads no model.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

FIELD = re.compile(r"'training_peak_allocated_gb':\s*([0-9]+(?:\.[0-9]+)?)")
NONFINITE_LOSS = re.compile(r"['\"]loss['\"]:\s*(?:[-+]?inf|nan)", re.IGNORECASE)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if not args.log.is_file():
        return
    text = args.log.read_text(errors="replace")
    if NONFINITE_LOSS.search(text):
        sys.exit(f"non-finite loss in {args.log}; the runbook stops before evaluation")
    values = [float(value) for value in FIELD.findall(text)]
    if not values:
        return
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(f"{max(values):.3f}\n", encoding="utf-8")


if __name__ == "__main__":
    main()
