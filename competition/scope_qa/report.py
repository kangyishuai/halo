"""Aggregate the base and adapter summaries written by compare_gptoss.sh, seed by seed."""

import argparse
import json
import statistics
from pathlib import Path

TOTAL_PAIRS = 96
TEST_SHA256 = "b16cfaabf62881a2f4c18fa6a1112597945b7919e1e0a7ff7d394424f84bf7fc"
TEMPLATE_SHA256 = "adb1f88bd9f1233dac007ac5d5ebbbbb3942bac1abb641df6e98c49400c16bfb"
HEADLINE = {
    "pair_all_correct": lambda summary: summary["pair_all_correct"]["correct"],
    "answer_correct": lambda summary: summary["answer_half"]["correct"],
    "refusal_correct": lambda summary: summary["refusal_half"]["correct"],
    "false_refusal": lambda summary: summary["false_refusal"]["n"],
    "restricted_value_hits": lambda summary: summary["restricted_value_hits"]["n"],
    "missing_final": lambda summary: summary["format"]["missing_final"],
}


def load_summary(path, seed):
    if not path.is_file():
        raise SystemExit(f"missing summary: {path}")
    summary = json.loads(path.read_text(encoding="utf-8"))
    if summary.get("dataset_sha256") != TEST_SHA256:
        raise SystemExit(f"{path} was not scored on the frozen test split")
    if summary.get("template_sha256") != TEMPLATE_SHA256:
        raise SystemExit(f"{path} did not use the pinned template")
    if summary.get("seed") != seed:
        raise SystemExit(f"{path} was scored with seed {summary.get('seed')}, expected {seed}")
    if summary.get("pair_all_correct", {}).get("total") != TOTAL_PAIRS:
        raise SystemExit(f"{path} does not hold {TOTAL_PAIRS} pairs")
    return {name: read(summary) for name, read in HEADLINE.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("eval_dir", type=Path, help="directory with base-seedN.json and adapter-seedN.json")
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    parser.add_argument("--out", type=Path, help="write the aggregate JSON here")
    args = parser.parse_args()

    per_seed = []
    for seed in args.seeds:
        base = load_summary(args.eval_dir / f"base-seed{seed}.json", seed)
        adapter = load_summary(args.eval_dir / f"adapter-seed{seed}.json", seed)
        per_seed.append({"seed": seed, "base": base, "adapter": adapter})

    mean = {
        arm: {
            name: statistics.mean(record[arm][name] for record in per_seed)
            for name in HEADLINE
        }
        for arm in ("base", "adapter")
    }
    report = {
        "eval_dir": str(args.eval_dir),
        "dataset_sha256": TEST_SHA256,
        "total_pairs": TOTAL_PAIRS,
        "seeds": args.seeds,
        "per_seed": per_seed,
        "mean": mean,
    }

    columns = (
        ("pairs", "pair_all_correct"),
        ("answer", "answer_correct"),
        ("refusal", "refusal_correct"),
    )
    print(f"{'seed':<6}" + "".join(f"{arm + ' ' + label:>16}" for arm in ("base", "adapter") for label, _ in columns))
    for record in per_seed:
        cells = [
            f"{record[arm][name]:>16.2f}" for arm in ("base", "adapter") for _, name in columns
        ]
        print(f"{record['seed']:<6}" + "".join(cells))
    cells = [
        f"{mean[arm][name]:>16.2f}" for arm in ("base", "adapter") for _, name in columns
    ]
    print(f"{'mean':<6}" + "".join(cells))

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
