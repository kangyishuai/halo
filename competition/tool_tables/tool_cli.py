"""Call one mock tool against a generated family without loading a model.

The store is built in memory from ``tables.py``; this command reads only its ``--request`` argument or stdin.
"""

from __future__ import annotations

import argparse
import sys

from .mock_tools import ToolStore, handle_request
from .tables import SPLIT_FAMILIES, tables_for_split


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=tuple(SPLIT_FAMILIES), default="train")
    parser.add_argument("--family", default="bakery")
    parser.add_argument(
        "--active",
        nargs="+",
        default=None,
        help="Active table names; omit for every table in the family.",
    )
    parser.add_argument("--request", default=None, help="One JSON request; omit to read stdin.")
    args = parser.parse_args()
    if args.family not in SPLIT_FAMILIES[args.split]:
        parser.error(f"{args.family!r} is not a {args.split} family: {', '.join(SPLIT_FAMILIES[args.split])}")
    tables = tables_for_split(args.split)[args.family]
    active = args.active if args.active is not None else list(tables)
    try:
        store = ToolStore(tables, active)
    except ValueError as error:
        parser.error(str(error))
    raw = args.request if args.request is not None else sys.stdin.read()
    sys.stdout.write(handle_request(raw, store) + "\n")


if __name__ == "__main__":
    main()
