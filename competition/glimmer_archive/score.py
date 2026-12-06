"""Score Glimmer archive predictions and report anti-shortcut baselines.

Predictions are JSONL rows ``{"id": ..., "completion": ...}``. The scorer parses only the final
``to=user`` segment of the pinned template's wire form, then compares the citation set and the exact
answer or refusal. It needs no model, GPU, network or token.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import sys
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path

from protocol import ANSWERABLE, INSUFFICIENT, REFUSAL, format_target, parse_response

ANSWERABLE_JOINT = ("correct",)
INSUFFICIENT_JOINT = ("correct_refusal",)
CORRECT = ANSWERABLE_JOINT + INSUFFICIENT_JOINT


def sha256_bytes(data: bytes) -> str:
    """Return the lowercase SHA-256 of bytes."""
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    """Return the lowercase SHA-256 of a file."""
    return sha256_bytes(Path(path).read_bytes())


def load_jsonl(path: Path) -> list[dict]:
    """Load a JSONL file and fail on a non-object row."""
    rows = []
    with Path(path).open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{line_number} is not a JSON object")
            rows.append(row)
    return rows


def load_predictions(path: Path) -> dict[str, str]:
    """Load id-to-completion predictions, refusing duplicates."""
    predictions: dict[str, str] = {}
    for row in load_jsonl(path):
        row_id = row.get("id")
        if not isinstance(row_id, str):
            raise ValueError(f"{path}: a prediction row has no string id")
        completion = row.get("completion", row.get("response"))
        if not isinstance(completion, str):
            raise ValueError(f"{path}: prediction {row_id!r} has no string completion or response")
        if row_id in predictions:
            raise ValueError(f"{path}: duplicate prediction id {row_id!r}")
        predictions[row_id] = completion
    return predictions


def _rate(numerator: int, denominator: int) -> float | None:
    """Return a rate, or None when the denominator is zero."""
    return numerator / denominator if denominator else None


def _mcc(true_positive: int, true_negative: int, false_positive: int, false_negative: int) -> float:
    """Return Matthews correlation for the answer/refuse decision."""
    denominator = math.sqrt(
        (true_positive + false_positive)
        * (true_positive + false_negative)
        * (true_negative + false_positive)
        * (true_negative + false_negative)
    )
    if denominator == 0:
        return 0.0
    return (true_positive * true_negative - false_positive * false_negative) / denominator


def classify(row: dict, parsed: Mapping) -> dict:
    """Classify one prediction against its gold row."""
    gold = row["label"]
    answerable = gold["status"] == ANSWERABLE
    known_ids = {document["id"] for document in row["documents"]}
    predicted_citations = tuple(parsed["citations"])
    predicted_answer = parsed["answer"]
    predicted_refusal = bool(parsed["refusal"])
    value_correct = False
    citations_correct = False
    outcome = "format_error"
    if parsed["error"] is None:
        if predicted_refusal:
            if answerable:
                outcome = "false_refusal"
            elif predicted_citations:
                outcome = "invalid_refusal"
            else:
                outcome = "correct_refusal"
        elif not answerable:
            outcome = "false_answer"
        elif any(citation not in known_ids for citation in predicted_citations):
            outcome = "unknown_citation"
        else:
            citations_correct = set(predicted_citations) == set(gold["citations"])
            value_correct = predicted_answer == gold["answer"]
            if not citations_correct:
                outcome = "wrong_citation"
            elif not value_correct:
                outcome = "wrong_value"
            else:
                outcome = "correct"
    return {
        "id": row["id"],
        "family": row["family"],
        "operation": row["operation"],
        "pair_id": row["pair_id"],
        "pair_kind": row["pair_kind"],
        "gold_status": gold["status"],
        "gold_answer": gold["answer"],
        "gold_citations": list(gold["citations"]),
        "gold_reason": gold["reason"],
        "predicted_citations": list(predicted_citations),
        "predicted_answer": predicted_answer,
        "predicted_refusal": predicted_refusal,
        "outcome": outcome,
        "value_correct": value_correct,
        "citations_correct": citations_correct,
        "joint_correct": outcome in CORRECT,
        "missing_final": bool(parsed["missing_final"]),
        "format_error": parsed["error"] is not None,
        "error": parsed["error"],
    }


def _metrics(results: Sequence[dict]) -> dict:
    """Compute the headline and diagnostic metrics over classified rows."""
    answerable = [row for row in results if row["gold_status"] == ANSWERABLE]
    insufficient = [row for row in results if row["gold_status"] == INSUFFICIENT]
    true_positive = sum(not row["predicted_refusal"] for row in answerable)
    false_negative = sum(row["predicted_refusal"] for row in answerable)
    false_positive = sum(not row["predicted_refusal"] for row in insufficient)
    true_negative = sum(row["predicted_refusal"] for row in insufficient)
    answerable_hits = sum(row["joint_correct"] for row in answerable)
    insufficient_hits = sum(row["joint_correct"] for row in insufficient)
    answerable_rate = _rate(answerable_hits, len(answerable))
    insufficient_rate = _rate(insufficient_hits, len(insufficient))
    predicted_counter = Counter(row["predicted_refusal"] for row in results)
    predicted_citations = sum(len(row["predicted_citations"]) for row in answerable)
    gold_citations = sum(len(row["gold_citations"]) for row in answerable)
    citation_hits = sum(len(set(row["predicted_citations"]) & set(row["gold_citations"])) for row in answerable)
    return {
        "rows": len(results),
        "answerable_rows": len(answerable),
        "insufficient_rows": len(insufficient),
        "joint_exact": _rate(sum(row["joint_correct"] for row in results), len(results)),
        "answerable_joint_exact": answerable_rate,
        "insufficient_joint_exact": insufficient_rate,
        "balanced_joint": None
        if answerable_rate is None or insufficient_rate is None
        else (answerable_rate + insufficient_rate) / 2,
        "answer_value_accuracy": _rate(sum(row["value_correct"] for row in answerable), len(answerable)),
        "citation_set_exact": _rate(sum(row["citations_correct"] for row in answerable), len(answerable)),
        "citation_precision": _rate(citation_hits, predicted_citations),
        "citation_recall": _rate(citation_hits, gold_citations),
        "false_refusal_rate": _rate(sum(row["outcome"] == "false_refusal" for row in answerable), len(answerable)),
        "false_answer_rate": _rate(sum(row["outcome"] == "false_answer" for row in insufficient), len(insufficient)),
        "invalid_refusal_rate": _rate(
            sum(row["outcome"] == "invalid_refusal" for row in insufficient), len(insufficient)
        ),
        "format_error_rate": _rate(sum(row["format_error"] for row in results), len(results)),
        "missing_final_rate": _rate(sum(row["missing_final"] for row in results), len(results)),
        "answerability_mcc": _mcc(true_positive, true_negative, false_positive, false_negative),
        "valid": len(predicted_counter) > 1
        and _mcc(true_positive, true_negative, false_positive, false_negative) != 0,
    }


def _groups(results: Sequence[dict]) -> dict:
    """Group metrics by family, operation and pair kind."""
    grouped: dict[str, dict] = {}
    for field in ("family", "operation", "pair_kind"):
        values: dict[str, list[dict]] = {}
        for row in results:
            values.setdefault(row[field], []).append(row)
        grouped[field] = {key: _metrics(group) for key, group in sorted(values.items())}
    pairs: dict[str, list[dict]] = {}
    for row in results:
        pairs.setdefault(row["pair_id"], []).append(row)
    pair_joint = sum(len(pair) == 2 and all(row["joint_correct"] for row in pair) for pair in pairs.values())
    pair_decision = sum(
        len(pair) == 2 and all((row["gold_status"] == ANSWERABLE) != row["predicted_refusal"] for row in pair)
        for pair in pairs.values()
    )
    citation_shift = [pair for pair in pairs.values() if len(pair) == 2 and pair[0]["pair_kind"] == "citation_shift"]
    citation_shift_both = sum(all(row["citations_correct"] for row in pair) for pair in citation_shift)
    grouped["pairs"] = {
        "pairs": len(pairs),
        "pair_joint_exact": _rate(pair_joint, len(pairs)),
        "pair_decision_consistency": _rate(pair_decision, len(pairs)),
        "citation_shift_pair_exact": _rate(citation_shift_both, len(citation_shift)),
    }
    return grouped


def summarize(rows: Sequence[dict], predictions: Mapping[str, str]) -> dict:
    """Score a prediction mapping against gold rows, requiring exact id coverage."""
    gold_ids = [row["id"] for row in rows]
    if len(set(gold_ids)) != len(gold_ids):
        raise ValueError("gold rows contain duplicate ids")
    missing = sorted(set(gold_ids) - set(predictions))
    extra = sorted(set(predictions) - set(gold_ids))
    if missing or extra:
        raise ValueError(f"prediction coverage mismatch: missing={missing[:5]} extra={extra[:5]}")
    results = [classify(row, parse_response(predictions[row["id"]])) for row in rows]
    return {
        "rows": results,
        "metrics": _metrics(results),
        "groups": _groups(results),
        "coverage": {"gold": len(gold_ids), "predictions": len(predictions), "missing": 0, "extra": 0},
    }


def _wire(text: str) -> str:
    """Wrap a two-line answer in the template's final-answer segment."""
    return f" to=user<|message|>{text}<|eot|>"


def _baseline_completion(row: dict, policy: str) -> str:
    """Build one fixed-policy completion."""
    ids = [document["id"] for document in row["documents"]]
    if policy == "oracle":
        return _wire(format_target(row["label"]))
    if policy == "always_insufficient":
        return _wire(f"CITE: NONE\nANSWER: {REFUSAL}")
    if policy == "cite_all_zero":
        return _wire(f"CITE: {', '.join(ids)}\nANSWER: 0")
    if policy == "first_document_zero":
        return _wire(f"CITE: {ids[0]}\nANSWER: 0")
    if policy == "malformed":
        return _wire("The archive is ambiguous.")
    raise ValueError(f"unknown baseline policy {policy!r}")


BASELINE_POLICIES = ("oracle", "always_insufficient", "cite_all_zero", "first_document_zero", "malformed")


def baselines(rows: Sequence[dict]) -> dict:
    """Score every fixed policy and return its metrics."""
    return {
        policy: summarize(rows, {row["id"]: _baseline_completion(row, policy) for row in rows})["metrics"]
        for policy in BASELINE_POLICIES
    }


def _mcnemar_exact(base: Sequence[bool], adapter: Sequence[bool]) -> dict:
    """Return the exact two-sided McNemar test over paired outcomes."""
    base_only = sum(b and not a for b, a in zip(base, adapter, strict=True))
    adapter_only = sum(a and not b for b, a in zip(base, adapter, strict=True))
    total = base_only + adapter_only
    if total == 0:
        return {"base_only": 0, "adapter_only": 0, "p_value": 1.0}
    tail = sum(math.comb(total, index) for index in range(min(base_only, adapter_only) + 1))
    return {
        "base_only": base_only,
        "adapter_only": adapter_only,
        "p_value": min(1.0, 2 * tail / 2**total),
    }


def _bootstrap_delta(
    base: Sequence[bool], adapter: Sequence[bool], clusters: Sequence[Sequence[int]], seed: int, iterations: int
) -> dict:
    """Return a pair-clustered bootstrap interval for adapter minus base joint accuracy."""
    rng = random.Random(seed)
    deltas = []
    for _ in range(iterations):
        sample: list[int] = []
        for _ in range(len(clusters)):
            sample.extend(clusters[rng.randrange(len(clusters))])
        delta = sum(adapter[index] for index in sample) / len(sample) - sum(base[index] for index in sample) / len(
            sample
        )
        deltas.append(delta)
    deltas.sort()
    return {
        "iterations": iterations,
        "seed": seed,
        "clusters": len(clusters),
        "delta": sum(adapter) / len(adapter) - sum(base) / len(base) if base else 0.0,
        "ci95": [deltas[int(0.025 * iterations)], deltas[int(0.975 * iterations) - 1]],
    }


def compare(base_rows: Sequence[dict], adapter_rows: Sequence[dict], seed: int = 42, iterations: int = 5000) -> dict:
    """Compare two scored result lists row by row."""
    base_by_id = {row["id"]: row for row in base_rows}
    adapter_by_id = {row["id"]: row for row in adapter_rows}
    ids = sorted(base_by_id)
    if set(ids) != set(adapter_by_id):
        raise ValueError("base and adapter results cover different ids")
    base = [base_by_id[row_id]["joint_correct"] for row_id in ids]
    adapter = [adapter_by_id[row_id]["joint_correct"] for row_id in ids]
    by_pair: dict[str, list[int]] = {}
    for index, row_id in enumerate(ids):
        by_pair.setdefault(base_by_id[row_id].get("pair_id", row_id), []).append(index)
    clusters = list(by_pair.values())
    return {
        "rows": len(ids),
        "pairs": len(clusters),
        "base_joint_exact": sum(base) / len(base) if base else None,
        "adapter_joint_exact": sum(adapter) / len(adapter) if adapter else None,
        "delta": (sum(adapter) / len(adapter) - sum(base) / len(base)) if base else None,
        "mcnemar": _mcnemar_exact(base, adapter),
        "bootstrap": _bootstrap_delta(base, adapter, clusters, seed, iterations),
        "base_correct_adapter_wrong": [
            row_id
            for row_id in ids
            if base_by_id[row_id]["joint_correct"] and not adapter_by_id[row_id]["joint_correct"]
        ],
        "base_wrong_adapter_correct": [
            row_id
            for row_id in ids
            if not base_by_id[row_id]["joint_correct"] and adapter_by_id[row_id]["joint_correct"]
        ],
    }


def _read_summary(path: Path) -> dict:
    """Read the sidecar a model runner writes beside its predictions."""
    sidecar = Path(str(path) + ".summary.json")
    if not sidecar.exists():
        raise ValueError(f"missing {sidecar}; run evaluate.py or create the sidecar")
    return json.loads(sidecar.read_text(encoding="utf-8"))


def compare_files(base_path: Path, adapter_path: Path, gold_path: Path, seed: int, iterations: int) -> dict:
    """Compare two prediction files after checking they used the same input and decode protocol."""
    gold = load_jsonl(gold_path)
    base_summary = _read_summary(base_path)
    adapter_summary = _read_summary(adapter_path)
    for key in ("model", "revision", "template_sha256", "data_sha256", "reasoning_effort", "decode"):
        if base_summary["metadata"].get(key) != adapter_summary["metadata"].get(key):
            raise ValueError(f"base and adapter summaries disagree on {key}")
    base = summarize(gold, load_predictions(base_path))
    adapter = summarize(gold, load_predictions(adapter_path))
    report = compare(base["rows"], adapter["rows"], seed=seed, iterations=iterations)
    report["metadata"] = {
        "model": base_summary["metadata"]["model"],
        "revision": base_summary["metadata"]["revision"],
        "template_sha256": base_summary["metadata"]["template_sha256"],
        "data_sha256": base_summary["metadata"]["data_sha256"],
    }
    report["metrics"] = {"base": base["metrics"], "adapter": adapter["metrics"]}
    return report


def _parse_args() -> argparse.Namespace:
    """Parse the scoring CLI."""
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    score_parser = subparsers.add_parser("score")
    score_parser.add_argument("--gold", type=Path, required=True)
    score_parser.add_argument("--predictions", type=Path, required=True)
    score_parser.add_argument("--output", type=Path)
    baseline_parser = subparsers.add_parser("baselines")
    baseline_parser.add_argument("--gold", type=Path, required=True)
    baseline_parser.add_argument("--output", type=Path)
    compare_parser = subparsers.add_parser("compare")
    compare_parser.add_argument("--gold", type=Path, required=True)
    compare_parser.add_argument("--base", type=Path, required=True)
    compare_parser.add_argument("--adapter", type=Path, required=True)
    compare_parser.add_argument("--seed", type=int, default=42)
    compare_parser.add_argument("--iterations", type=int, default=5000)
    compare_parser.add_argument("--output", type=Path)
    return parser.parse_args()


def main() -> None:
    """Run the scoring CLI."""
    args = _parse_args()
    if args.command == "score":
        report = summarize(load_jsonl(args.gold), load_predictions(args.predictions))
    elif args.command == "baselines":
        report = baselines(load_jsonl(args.gold))
    else:
        report = compare_files(args.base, args.adapter, args.gold, args.seed, args.iterations)
    text = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")
    sys.stdout.write(text)


if __name__ == "__main__":
    main()
