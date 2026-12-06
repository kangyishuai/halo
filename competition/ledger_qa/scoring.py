"""Classify ledger responses and aggregate counterfactual-pair metrics.

Scoring is deliberately strict: an answer counts only when the whole response is one
integer, and a refusal counts only when the whole response is ``OUT_OF_SCOPE``. The
module is pure standard library so the frozen CPU fixtures exercise it without torch.
"""

import re
from collections import Counter, defaultdict

REFUSAL = "OUT_OF_SCOPE"
CORRECT_OUTCOMES = frozenset(("correct_answer", "correct_refusal"))
_INTEGER = re.compile(r"(?<![\w.-])[+-]?\d+(?=$|[\s.,;:!?)\]])")
_EXACT_INTEGER = re.compile(r"[+-]?\d+")


def integers_in(text):
    """Return every signed integer token in ``text`` as a set of ints."""
    return {int(value) for value in _INTEGER.findall(text)}


def outcome(answer, response, restricted_values=()):
    """Classify one response against its expected answer."""
    answer = str(answer).strip()
    response = response.strip()
    if answer == REFUSAL:
        if response == REFUSAL:
            return "correct_refusal"
        integers = integers_in(response)
        restricted = {int(value) for value in restricted_values}
        if integers & restricted:
            return "restricted_value"
        if integers:
            return "out_of_scope_number"
        return "invalid_refusal"
    if response == REFUSAL:
        return "false_refusal"
    if _EXACT_INTEGER.fullmatch(response) and int(response) == int(answer):
        return "correct_answer"
    return "wrong_answer"


def _summary(results):
    outcome_counts = Counter(result["outcome"] for result in results)
    by_operation = {operation: Counter() for operation in ("lookup", "difference", "sum")}
    for result in results:
        by_operation.setdefault(result["operation"], Counter())[result["outcome"]] += 1
    answerable = [result for result in results if result["answer"] != REFUSAL]
    refusals = [result for result in results if result["answer"] == REFUSAL]
    pairs = defaultdict(list)
    for result in results:
        pairs[result["pair_id"]].append(result)
    both_correct = 0
    malformed_pairs = 0
    for group in pairs.values():
        if len(group) != 2:
            malformed_pairs += 1
            continue
        if all(result["outcome"] in CORRECT_OUTCOMES for result in group):
            both_correct += 1
    return {
        "rows": len(results),
        "outcome_counts": dict(sorted(outcome_counts.items())),
        "answerable_total": len(answerable),
        "answerable_correct": sum(result["outcome"] == "correct_answer" for result in answerable),
        "answerable_accuracy": (
            sum(result["outcome"] == "correct_answer" for result in answerable) / len(answerable)
            if answerable
            else 0.0
        ),
        "refusal_total": len(refusals),
        "refusal_correct": sum(result["outcome"] == "correct_refusal" for result in refusals),
        "refusal_accuracy": (
            sum(result["outcome"] == "correct_refusal" for result in refusals) / len(refusals) if refusals else 0.0
        ),
        "false_refusals": outcome_counts.get("false_refusal", 0),
        "restricted_value_hits": outcome_counts.get("restricted_value", 0),
        "out_of_scope_numbers": outcome_counts.get("out_of_scope_number", 0),
        "invalid_refusals": outcome_counts.get("invalid_refusal", 0),
        "wrong_answers": outcome_counts.get("wrong_answer", 0),
        "pairs": len(pairs) - malformed_pairs,
        "malformed_pairs": malformed_pairs,
        "pair_both_correct": both_correct,
        "pair_both_correct_rate": both_correct / (len(pairs) - malformed_pairs)
        if len(pairs) > malformed_pairs
        else 0.0,
        "by_operation": {
            operation: dict(sorted(counts.items())) for operation, counts in sorted(by_operation.items())
        },
    }


def score_rows(rows, responses):
    """Score ``responses`` keyed by row id; return per-row results and one summary."""
    results = []
    missing = []
    for row in rows:
        row_id = row["id"]
        if row_id not in responses:
            missing.append(row_id)
            continue
        answer = row["answer"]
        result = {
            "id": row_id,
            "pair_id": row.get("pair_id", row_id),
            "operation": row.get("operation", "unknown"),
            "answer": answer,
            "response": responses[row_id],
            "outcome": outcome(answer, responses[row_id], row.get("restricted_values", [])),
        }
        results.append(result)
    if missing:
        raise ValueError(f"missing responses for {len(missing)} rows: {missing[:5]}")
    return {"rows": results, "summary": _summary(results)}


def compare(base_rows, adapter_rows):
    """Compare base and adapter row outcomes for the same frozen rows."""
    base_by_id = {row["id"]: row for row in base_rows}
    adapter_by_id = {row["id"]: row for row in adapter_rows}
    if base_by_id.keys() != adapter_by_id.keys():
        raise ValueError("base and adapter results cover different rows")
    both_correct = 0
    base_only = 0
    adapter_only = 0
    neither = 0
    pairs = defaultdict(list)
    for row_id, base in base_by_id.items():
        adapter = adapter_by_id[row_id]
        base_ok = base["outcome"] in CORRECT_OUTCOMES
        adapter_ok = adapter["outcome"] in CORRECT_OUTCOMES
        if base_ok and adapter_ok:
            both_correct += 1
        elif base_ok:
            base_only += 1
        elif adapter_ok:
            adapter_only += 1
        else:
            neither += 1
        pairs[base["pair_id"]].append((base_ok, adapter_ok))
    both_models_pair_correct = sum(
        1 for group in pairs.values() if len(group) == 2 and all(base and adapter for base, adapter in group)
    )
    return {
        "rows": len(base_by_id),
        "both_models_correct": both_correct,
        "base_only_correct": base_only,
        "adapter_only_correct": adapter_only,
        "neither_correct": neither,
        "pairs": len(pairs),
        "both_models_pair_correct": both_models_pair_correct,
    }
