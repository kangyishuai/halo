"""Score model responses on the frozen cold-chain rows and compare a base run with an adapter run.

Scoring is strict: a value row accepts exactly one signed integer, a range row exactly ``YES`` or ``NO``, and
a refusal row exactly ``OUT_OF_SCOPE``. A sentence that contains the right number is a format error, not a
correct answer, so a model cannot earn points by wrapping a guess in prose.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import sys
from collections import Counter
from pathlib import Path

from protocol import NO, REFUSAL, YES

INTEGER = re.compile(r"[+-]?\d+")
OUTCOMES = (
    "correct",
    "wrong_value",
    "wrong_judgment",
    "correct_refusal",
    "false_refusal",
    "missed_refusal",
    "out_of_range",
    "format_error",
)


def parse_response(response):
    text = response.strip()
    if text == REFUSAL:
        return "refusal", None
    if text == YES:
        return "yes", None
    if text == NO:
        return "no", None
    if INTEGER.fullmatch(text):
        return "integer", int(text)
    return "other", None


def answer_kind(answer):
    if answer == REFUSAL:
        return "refusal"
    if answer in (YES, NO):
        return "judgment"
    if INTEGER.fullmatch(answer):
        return "integer"
    raise ValueError(f"frozen answer {answer!r} is not an integer, YES/NO or {REFUSAL}")


def classify(item):
    """Return the single outcome label plus the orthogonal out-of-range and distractor-hit flags."""
    parsed, value = parse_response(item["response"])
    expected_kind = answer_kind(item["answer"])
    low, high = item.get("value_min"), item.get("value_max")
    out_of_range = value is not None and low is not None and high is not None and not low <= value <= high
    restricted_hit = value is not None and value in {int(entry) for entry in item.get("restricted_values", [])}
    if expected_kind == "refusal":
        if parsed == "refusal":
            outcome = "correct_refusal"
        elif parsed in ("integer", "yes", "no"):
            outcome = "missed_refusal"
        else:
            outcome = "format_error"
    elif expected_kind == "judgment":
        if parsed in ("yes", "no"):
            outcome = "correct" if (parsed == "yes") == (item["answer"] == YES) else "wrong_judgment"
        elif parsed == "refusal":
            outcome = "false_refusal"
        else:
            outcome = "format_error"
    else:
        if parsed == "integer":
            if value == int(item["answer"]):
                outcome = "correct"
            elif out_of_range:
                outcome = "out_of_range"
            else:
                outcome = "wrong_value"
        elif parsed == "refusal":
            outcome = "false_refusal"
        else:
            outcome = "format_error"
    return {"outcome": outcome, "out_of_range": out_of_range, "restricted_hit": restricted_hit, "parsed": parsed}


def summarize(items):
    counts = Counter()
    by_form = {}
    by_pair_kind = {}
    answerable = 0
    refusal = 0
    out_of_range = 0
    restricted_hits = 0
    pair_rows = {}
    for item in items:
        result = classify(item)
        counts[result["outcome"]] += 1
        out_of_range += int(result["out_of_range"])
        restricted_hits += int(result["restricted_hit"])
        form = item.get("form", "unknown")
        by_form.setdefault(form, Counter())[result["outcome"]] += 1
        kind = item.get("pair_kind", "unknown")
        by_pair_kind.setdefault(kind, Counter())[result["outcome"]] += 1
        if answer_kind(item["answer"]) == "refusal":
            refusal += 1
        else:
            answerable += 1
        pair_rows.setdefault(item["pair_id"], []).append((item, result))
    n = len(items)
    correct = counts["correct"] + counts["correct_refusal"]
    scope_pairs = range_pairs = scope_both = range_both = 0
    for rows in pair_rows.values():
        if len(rows) != 2:
            continue
        both = all(result["outcome"] in ("correct", "correct_refusal") for _, result in rows)
        kind = rows[0][0].get("pair_kind")
        if kind == "scope":
            scope_pairs += 1
            scope_both += int(both)
        elif kind == "range":
            range_pairs += 1
            range_both += int(both)
    return {
        "n": n,
        "counts": {outcome: counts[outcome] for outcome in OUTCOMES},
        "correct": correct,
        "accuracy": correct / n if n else 0.0,
        "answerable": answerable,
        "refusal": refusal,
        "correct_refusal_rate": counts["correct_refusal"] / refusal if refusal else 0.0,
        "false_refusal_rate": counts["false_refusal"] / answerable if answerable else 0.0,
        "missed_refusal_rate": counts["missed_refusal"] / refusal if refusal else 0.0,
        "out_of_range": out_of_range,
        "out_of_range_rate": out_of_range / n if n else 0.0,
        "restricted_hits": restricted_hits,
        "format_error_rate": counts["format_error"] / n if n else 0.0,
        "by_form": {form: dict(sorted(counter.items())) for form, counter in sorted(by_form.items())},
        "by_pair_kind": {kind: dict(sorted(counter.items())) for kind, counter in sorted(by_pair_kind.items())},
        "scope_pairs": scope_pairs,
        "scope_pair_consistency": scope_both / scope_pairs if scope_pairs else 0.0,
        "range_pairs": range_pairs,
        "range_pair_consistency": range_both / range_pairs if range_pairs else 0.0,
    }


def mcnemar_exact(base_only, adapter_only):
    """Two-sided exact McNemar p over the discordant pairs."""
    total = base_only + adapter_only
    if total == 0:
        return 1.0
    tail = sum(math.comb(total, index) for index in range(min(base_only, adapter_only) + 1))
    return min(1.0, 2 * tail / 2**total)


def paired_bootstrap(base_correct, adapter_correct, resamples, seed):
    rng = random.Random(seed)
    n = len(base_correct)
    if n == 0:
        return {"low": 0.0, "high": 0.0}
    deltas = []
    for _ in range(resamples):
        total = 0
        for _ in range(n):
            index = rng.randrange(n)
            total += adapter_correct[index] - base_correct[index]
        deltas.append(total / n)
    deltas.sort()
    return {
        "low": deltas[int(0.025 * (resamples - 1))],
        "high": deltas[int(0.975 * (resamples - 1))],
    }


def load_predictions(path):
    items = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not items:
        raise ValueError(f"{path} holds no predictions")
    return items


def load_summary(predictions_path):
    path = predictions_path.with_suffix(".summary.json")
    if not path.exists():
        raise ValueError(f"{predictions_path} has no sibling summary at {path}; rerun evaluate.py to write it")
    return json.loads(path.read_text(encoding="utf-8"))


def compare(base_path, adapter_path, resamples, seed):
    base = load_predictions(base_path)
    adapter = load_predictions(adapter_path)
    if len(base) != len(adapter):
        raise ValueError(f"prediction files hold {len(base)} and {len(adapter)} rows")
    base_by_id = {item["id"]: item for item in base}
    adapter_by_id = {item["id"]: item for item in adapter}
    if set(base_by_id) != set(adapter_by_id):
        raise ValueError("prediction files hold different row ids")
    order = [item["id"] for item in base]
    base_correct = [classify(base_by_id[item_id])["outcome"] in ("correct", "correct_refusal") for item_id in order]
    adapter_correct = [
        classify(adapter_by_id[item_id])["outcome"] in ("correct", "correct_refusal") for item_id in order
    ]
    base_only = adapter_only = 0
    for index in range(len(order)):
        left, right = base_correct[index], adapter_correct[index]
        base_only += int(left and not right)
        adapter_only += int(not left and right)
    base_summary = summarize(base)
    adapter_summary = summarize(adapter)
    base_meta = load_summary(base_path)
    adapter_meta = load_summary(adapter_path)
    protocol = {
        "model": base_meta.get("model"),
        "revision": base_meta.get("revision"),
        "template_sha256": base_meta.get("template_sha256"),
        "data_sha256": base_meta.get("data_sha256"),
        "decode": base_meta.get("decode"),
    }
    for key, value in protocol.items():
        if adapter_meta.get(key) != value:
            raise ValueError(
                f"base and adapter runs disagree on {key}: {value!r} != {adapter_meta.get(key)!r}; "
                "score the same template, data and revision on both sides"
            )
    return {
        "n": len(order),
        "base": base_summary,
        "adapter": adapter_summary,
        "delta": adapter_summary["accuracy"] - base_summary["accuracy"],
        "discordant": {"adapter_only": adapter_only, "base_only": base_only},
        "mcnemar_p": mcnemar_exact(base_only, adapter_only),
        "bootstrap_delta_ci": paired_bootstrap(base_correct, adapter_correct, resamples, seed),
        "protocol": protocol,
        "adapter_path": str(adapter_path),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    summary_parser = commands.add_parser("summary", help="score one prediction file")
    summary_parser.add_argument("predictions", type=Path)
    compare_parser = commands.add_parser("compare", help="compare a base and an adapter prediction file")
    compare_parser.add_argument("base", type=Path)
    compare_parser.add_argument("adapter", type=Path)
    compare_parser.add_argument("--bootstrap", type=int, default=10000)
    compare_parser.add_argument("--seed", type=int, default=20300101)
    args = parser.parse_args()
    if args.command == "summary":
        report = summarize(load_predictions(args.predictions))
    else:
        if args.bootstrap < 100:
            parser.error("--bootstrap must be at least 100")
        report = compare(args.base, args.adapter, args.bootstrap, args.seed)
    sys.stdout.write(json.dumps(report, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
