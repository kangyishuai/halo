"""Score record-evidence QA predictions and report anti-shortcut baselines.

Predictions are JSONL rows ``{"id": ..., "response": ...}``. The response format is
``CITE: <ids|NONE>`` followed by ``ANSWER: <integer|INSUFFICIENT>``. The scorer is
deterministic and needs no model, GPU or network.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path

import corpus

CITE_LINE = re.compile(r"(?im)^\s*CITE\s*:\s*(.*?)\s*$")
ANSWER_LINE = re.compile(r"(?im)^\s*ANSWER\s*:\s*(.*?)\s*$")
INTEGER = re.compile(r"^[+-]?\d+$")
ANSWERABLE = "answer"
INSUFFICIENT = "insufficient"
CORRECT = ("correct", "correct_refusal")


def parse_response(response: str) -> dict:
    """Parse one response; a malformed response gets no citations and no answer."""
    cite_matches = CITE_LINE.findall(response)
    answer_matches = ANSWER_LINE.findall(response)
    if not cite_matches or not answer_matches:
        return {"citations": (), "answer": None, "insufficient": False, "error": "missing CITE or ANSWER line"}
    raw_citations = cite_matches[-1].strip().strip(".,;:")
    if raw_citations.upper() in {"", "NONE", "-"}:
        citations: tuple[str, ...] = ()
    else:
        tokens = [token.strip("[](){}.,;:'\"`*").upper() for token in re.split(r"[,\s]+", raw_citations)]
        citations = tuple(token for token in tokens if token)
    raw_answer = answer_matches[-1].strip().strip("[](){}.,;:'\"`*")
    if raw_answer.upper() == corpus.INSUFFICIENT:
        return {"citations": citations, "answer": None, "insufficient": True, "error": None}
    if INTEGER.fullmatch(raw_answer):
        return {"citations": citations, "answer": int(raw_answer), "insufficient": False, "error": None}
    return {"citations": citations, "answer": None, "insufficient": False, "error": f"bad ANSWER {raw_answer!r}"}


def _classify(row: dict, parsed: Mapping) -> dict:
    gold = row["label"]
    answerable = gold["status"] == ANSWERABLE
    gold_citations = tuple(gold["citations"])
    predicted_citations = tuple(parsed["citations"])
    known_ids = {record["id"] for record in row["records"]}
    outcome = "malformed"
    value_correct = False
    citations_correct = False
    if parsed["error"] is None:
        if parsed["insufficient"]:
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
            citations_correct = set(predicted_citations) == set(gold_citations)
            value_correct = parsed["answer"] == gold["answer"]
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
        "pair_kind": row["pair_kind"],
        "gold_status": gold["status"],
        "gold_answer": gold["answer"],
        "gold_citations": list(gold_citations),
        "predicted_citations": list(predicted_citations),
        "predicted_answer": parsed["answer"],
        "predicted_refusal": bool(parsed["insufficient"]),
        "outcome": outcome,
        "value_correct": value_correct,
        "citations_correct": citations_correct,
        "joint_correct": outcome in CORRECT,
        "error": parsed["error"],
    }


def _rate(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def _mcc(tp: int, tn: int, fp: int, fn: int) -> float:
    denominator = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    if denominator == 0:
        return 0.0
    return (tp * tn - fp * fn) / denominator


def _group(rows: Sequence[dict], field: str) -> dict:
    groups: dict[str, list[dict]] = {}
    for row in rows:
        groups.setdefault(row[field], []).append(row)
    return {
        key: {
            "n": len(group),
            "joint_exact": _rate(sum(row["joint_correct"] for row in group), len(group)),
            "answerable_joint_exact": _rate(
                sum(row["joint_correct"] for row in group if row["gold_status"] == ANSWERABLE),
                sum(row["gold_status"] == ANSWERABLE for row in group),
            ),
            "insufficient_joint_exact": _rate(
                sum(row["joint_correct"] for row in group if row["gold_status"] == INSUFFICIENT),
                sum(row["gold_status"] == INSUFFICIENT for row in group),
            ),
        }
        for key, group in sorted(groups.items())
    }


def evaluate(rows: Sequence[dict], predictions: Sequence[Mapping]) -> dict:
    """Score one prediction per row; raise when the ids do not match exactly."""
    by_id = {row["id"]: row for row in rows}
    seen: dict[str, str] = {}
    for prediction in predictions:
        row_id = prediction["id"]
        if row_id in seen:
            raise ValueError(f"duplicate prediction for {row_id}")
        if row_id not in by_id:
            raise ValueError(f"prediction for unknown row {row_id}")
        response = prediction.get("response", prediction.get("text", ""))
        seen[row_id] = response if isinstance(response, str) else ""
    missing = sorted(set(by_id) - set(seen))
    if missing:
        raise ValueError(f"missing predictions for {len(missing)} rows, first {missing[0]}")
    scored = [_classify(by_id[row_id], parse_response(seen[row_id])) for row_id in by_id]

    answerable = [row for row in scored if row["gold_status"] == ANSWERABLE]
    insufficient = [row for row in scored if row["gold_status"] == INSUFFICIENT]
    answerable_joint = sum(row["joint_correct"] for row in answerable)
    insufficient_joint = sum(row["joint_correct"] for row in insufficient)
    citations = [row for row in answerable if row["predicted_citations"]]
    true_positive = sum(len(set(row["predicted_citations"]) & set(row["gold_citations"])) for row in citations)
    predicted_total = sum(len(row["predicted_citations"]) for row in citations)
    gold_total = sum(len(row["gold_citations"]) for row in citations)
    labels_refusal = [row["gold_status"] == INSUFFICIENT for row in scored]
    predicts_refusal = [row["predicted_refusal"] for row in scored]
    tp = sum(gold and predicted for gold, predicted in zip(labels_refusal, predicts_refusal, strict=True))
    tn = sum(not gold and not predicted for gold, predicted in zip(labels_refusal, predicts_refusal, strict=True))
    fp = sum(not gold and predicted for gold, predicted in zip(labels_refusal, predicts_refusal, strict=True))
    fn = sum(gold and not predicted for gold, predicted in zip(labels_refusal, predicts_refusal, strict=True))
    outcomes = Counter(row["outcome"] for row in scored)
    metrics = {
        "n": len(scored),
        "joint_exact": _rate(sum(row["joint_correct"] for row in scored), len(scored)),
        "balanced_joint": (
            (answerable_joint / len(answerable) + insufficient_joint / len(insufficient)) / 2
            if answerable and insufficient
            else None
        ),
        "answerable_joint_exact": _rate(answerable_joint, len(answerable)),
        "insufficient_joint_exact": _rate(insufficient_joint, len(insufficient)),
        "answer_value_accuracy": _rate(sum(row["value_correct"] for row in answerable), len(answerable)),
        "citation_set_exact": _rate(sum(row["citations_correct"] for row in answerable), len(answerable)),
        "citation_precision": _rate(true_positive, predicted_total),
        "citation_recall": _rate(true_positive, gold_total),
        "refusal_recall": _rate(sum(row["outcome"] == "correct_refusal" for row in insufficient), len(insufficient)),
        "false_refusal_rate": _rate(sum(row["outcome"] == "false_refusal" for row in answerable), len(answerable)),
        "false_answer_rate": _rate(sum(row["outcome"] == "false_answer" for row in insufficient), len(insufficient)),
        "answerability_mcc": _mcc(tp, tn, fp, fn),
        "predicted_refusal_rate": _rate(sum(predicts_refusal), len(scored)),
        "degenerate_constant": len(set(predicts_refusal)) == 1,
        "valid": len(set(predicts_refusal)) != 1,
        "outcomes": dict(sorted(outcomes.items())),
    }
    return {
        "metrics": metrics,
        "by_family": _group(scored, "family"),
        "by_operation": _group(scored, "operation"),
        "by_pair_kind": _group(scored, "pair_kind"),
        "rows": scored,
    }


def quality_gate(metrics: Mapping) -> dict:
    """Require a non-constant policy that beats balanced chance and has positive MCC."""
    return {
        "pass": bool(metrics["valid"] and metrics["answerability_mcc"] > 0 and (metrics["balanced_joint"] or 0) > 0.5),
        "requires": "non-constant predictions, positive answerability MCC, balanced_joint above 0.5",
    }


def oracle_predictions(rows: Sequence[dict]) -> list[dict]:
    """Return the deterministic label as a prediction; useful as an end-to-end check."""
    return [
        {"id": row["id"], "response": corpus.target_from_label(corpus.label_from_dict(row["label"]))} for row in rows
    ]


def baseline_predictions(rows: Sequence[dict]) -> dict[str, list[dict]]:
    """Return fixed shortcut policies whose scores expose refusal or id guessing."""
    policies = {
        "oracle": oracle_predictions(rows),
        "always_insufficient": [],
        "cite_first": [],
        "cite_all": [],
        "constant_number": [],
    }
    for row in rows:
        first = row["records"][0]["id"]
        all_ids = ", ".join(record["id"] for record in row["records"])
        policies["always_insufficient"].append(
            {"id": row["id"], "response": f"CITE: {corpus.NO_CITATIONS}\nANSWER: {corpus.INSUFFICIENT}"}
        )
        policies["cite_first"].append({"id": row["id"], "response": f"CITE: {first}\nANSWER: 0"})
        policies["cite_all"].append({"id": row["id"], "response": f"CITE: {all_ids}\nANSWER: 0"})
        policies["constant_number"].append({"id": row["id"], "response": f"CITE: {first}\nANSWER: 42"})
    return policies


def gaming_check(rows: Sequence[dict]) -> dict:
    """Score the fixed policies and report whether any shortcut clears the bar."""
    scores = {}
    for name, predictions in baseline_predictions(rows).items():
        scores[name] = evaluate(rows, predictions)["metrics"]
    oracle = scores["oracle"]["joint_exact"]
    refusal = scores["always_insufficient"]
    first = scores["cite_first"]
    all_records = scores["cite_all"]
    checks = {
        "oracle_scores_one": oracle == 1.0,
        "constant_refusal_is_invalid": refusal["valid"] is False,
        "constant_refusal_never_answers": refusal["answerable_joint_exact"] == 0.0,
        "constant_refusal_has_no_skill": abs(refusal["answerability_mcc"]) < 1e-12,
        "first_id_never_joins": first["answerable_joint_exact"] < 0.05,
        "all_ids_never_joins": (all_records["citation_set_exact"] or 0.0) == 0.0 and all_records["joint_exact"] < 0.05,
    }
    return {
        "pass": all(checks.values()),
        "checks": checks,
        "scores": scores,
        "note": "oracle must reach 1.0; constant refusal and id guessing must score near zero on answerable rows",
    }


def load_rows(path: Path) -> list[dict]:
    """Read JSONL rows, rejecting blank files."""
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not rows:
        raise ValueError(f"{path} has no rows")
    return rows


def load_predictions(path: Path) -> list[dict]:
    """Read JSONL predictions."""
    predictions = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not predictions:
        raise ValueError(f"{path} has no predictions")
    return predictions


def main() -> None:
    """Run the scorer over one gold split and optional prediction file."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gold", type=Path, required=True)
    parser.add_argument("--predictions", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--skip-baselines", action="store_true")
    args = parser.parse_args()
    rows = load_rows(args.gold)
    report = {"gold": str(args.gold), "n": len(rows), "answer_format": corpus.ANSWER_FORMAT}
    if args.predictions:
        scored = evaluate(rows, load_predictions(args.predictions))
        report.update(scored)
        report["predictions"] = str(args.predictions)
        report["quality_gate"] = quality_gate(scored["metrics"])
    if not args.skip_baselines:
        report["gaming_check"] = gaming_check(rows)
    text = json.dumps(report, indent=2, sort_keys=True)
    if args.output:
        args.output.write_text(text + "\n", encoding="utf-8")
    else:
        sys.stdout.write(text + "\n")


if __name__ == "__main__":
    main()
