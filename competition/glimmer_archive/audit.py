"""Independently audit the generated archive corpus, its pairs, isolation and shortcut ceilings.

This module deliberately does not import ``corpus``: it parses the rendered user prompt, recomputes
every label from the structured facts with its own solver, and rebuilds each pair's one-edit diff.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path

import score
from protocol import ANSWERABLE, INSUFFICIENT, REFUSAL, SYSTEM_PROMPT, USER_HEADER, format_target

SPLIT_FAMILIES = {"train": ("receipt", "ledger"), "dev": ("gazette", "inventory"), "test": ("dispatch", "minutes")}
PAIR_KINDS = ("support_removed", "detail_added", "conflict_added", "value_shift", "citation_shift")
DOC_HEADER = re.compile(r"^- (?P<id>[A-Z]-\d{3}) \| (?P<title>.+)$")
DOC_BODY = re.compile(r"^  (?P<body>.+)$")
WORD = re.compile(r"[a-z0-9]+")
EDIT_FIELDS = (
    "id",
    "title",
    "date",
    "body",
    "role",
    "kind",
    "entity",
    "item",
    "unit",
    "value",
    "event_date",
    "place",
    "collection",
    "number",
)


def sha256_file(path: Path) -> str:
    """Return the lowercase SHA-256 of a file."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_jsonl(path: Path) -> list[dict]:
    """Load a JSONL file."""
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def _error(errors: list[str], message: str) -> None:
    """Append one audit error."""
    errors.append(message)


def parse_user(text: str) -> tuple[list[dict], str]:
    """Parse the rendered user turn into document headers/bodies and the question."""
    lines = text.splitlines()
    if not lines or lines[0] != USER_HEADER:
        raise ValueError("user turn does not start with the archive header")
    docs: list[dict] = []
    question = None
    index = 1
    while index < len(lines):
        line = lines[index]
        if line == "":
            index += 1
            continue
        if line.startswith("Question: "):
            question = line[len("Question: ") :]
            if index != len(lines) - 1:
                raise ValueError("text follows the question")
            break
        header = DOC_HEADER.match(line)
        if header is None:
            raise ValueError(f"bad document header {line!r}")
        if index + 1 >= len(lines):
            raise ValueError(f"document {header.group('id')} has no body")
        body = DOC_BODY.match(lines[index + 1])
        if body is None:
            raise ValueError(f"document {header.group('id')} body is not indented")
        docs.append({"id": header.group("id"), "title": header.group("title"), "body": body.group("body")})
        index += 2
    if question is None:
        raise ValueError("user turn has no question")
    return docs, question


def _insufficient(reason: str, target: Mapping, docs: Sequence[Mapping]) -> dict:
    """Build an insufficient label from the audit's own solver."""
    return {
        "status": INSUFFICIENT,
        "answer": None,
        "citations": [],
        "reason": reason,
        "target": {"entity": target["entity"], "item": target["item"]},
        "documents": [doc["id"] for doc in docs],
    }


def audit_solve(query: Mapping, docs: Sequence[Mapping]) -> dict:
    """Recompute a label from the query and structured documents."""
    citations: set[str] = set()
    values: list[int | str] = []
    for target in query["targets"]:
        matches = [doc for doc in docs if doc["entity"] == target["entity"] and doc["item"] == target["item"]]
        if not matches:
            return _insufficient("absent_record", target, [])
        present = [doc for doc in matches if doc["value"] is not None]
        if not present:
            return _insufficient("missing_detail", target, matches)
        if len({doc["value"] for doc in present}) != 1:
            return _insufficient("conflict", target, present)
        values.append(present[0]["value"])
        citations.update(doc["id"] for doc in present)
    operation = query["operation"]
    if len(values) == 1:
        answer = values[0]
    elif operation == "sum":
        answer = int(values[0]) + int(values[1])
    elif operation == "difference":
        answer = int(values[0]) - int(values[1])
    elif operation == "earliest":
        answer = min(str(values[0]), str(values[1]))
    elif operation == "latest":
        answer = max(str(values[0]), str(values[1]))
    else:
        raise ValueError(f"bad operation {operation!r}")
    return {"status": ANSWERABLE, "answer": answer, "citations": sorted(citations), "reason": None, "target": None}


def _label_equal(left: Mapping, right: Mapping) -> bool:
    """Whether two labels agree on the scored fields."""
    return (
        left["status"] == right["status"]
        and left["answer"] == right["answer"]
        and list(left["citations"]) == list(right["citations"])
        and left.get("reason") == right.get("reason")
    )


def audit_row(row: dict, split: str) -> list[str]:
    """Audit one row and return its errors."""
    errors: list[str] = []
    prefix = f"{split}/{row.get('id', '?')}"
    messages = row.get("messages")
    if not isinstance(messages, list) or len(messages) != 3:
        _error(errors, f"{prefix}: messages must be system, user, assistant")
        return errors
    system, user, assistant = messages
    if system.get("role") != "system" or system.get("content") != SYSTEM_PROMPT:
        _error(errors, f"{prefix}: system prompt changed")
    if user.get("role") != "user" or not isinstance(user.get("content"), str):
        _error(errors, f"{prefix}: user turn is malformed")
        return errors
    if assistant.get("role") != "assistant":
        _error(errors, f"{prefix}: assistant turn is malformed")
    reasoning = assistant.get("reasoning_content")
    if not isinstance(reasoning, str) or not reasoning.strip():
        _error(errors, f"{prefix}: assistant has no reasoning_content")
    if isinstance(reasoning, str) and ("CITE:" in reasoning or "ANSWER:" in reasoning):
        _error(errors, f"{prefix}: reasoning carries an answer-format line")
    if assistant.get("content") != format_target(row["label"]):
        _error(errors, f"{prefix}: assistant content differs from the label target")
    if row.get("pair_role") != row["label"]["status"]:
        _error(errors, f"{prefix}: pair_role disagrees with the label")
    if row.get("operation") != row["query"]["operation"]:
        _error(errors, f"{prefix}: operation disagrees with the query")
    if row.get("family") not in SPLIT_FAMILIES[split]:
        _error(errors, f"{prefix}: family {row.get('family')!r} is not in {split}")
    try:
        docs, question = parse_user(user["content"])
    except ValueError as exc:
        _error(errors, f"{prefix}: {exc}")
        return errors
    if question != row.get("question"):
        _error(errors, f"{prefix}: rendered question differs")
    structured = row.get("documents")
    if not isinstance(structured, list) or len(structured) != len(docs):
        _error(errors, f"{prefix}: document count differs")
        return errors
    for rendered, doc in zip(docs, structured, strict=True):
        if rendered["id"] != doc["id"] or rendered["title"] != doc["title"] or rendered["body"] != doc["body"]:
            _error(errors, f"{prefix}: rendered document {rendered['id']} differs")
        if doc["entity"] not in doc["body"] or doc["item"] not in doc["body"]:
            _error(errors, f"{prefix}: document {doc['id']} does not name its entity and item")
        if doc["value"] is not None and str(doc["value"]) not in doc["body"]:
            _error(errors, f"{prefix}: document {doc['id']} body omits its value")
    forbidden = ("CITE:", "ANSWER:", REFUSAL)
    if any(token in user["content"] for token in forbidden):
        _error(errors, f"{prefix}: user turn carries answer-format text")
    asked = question.split(": ", 1)[1] if question.startswith("Case ") and ": " in question else question
    if row["label"]["status"] == ANSWERABLE and str(row["label"]["answer"]) in asked:
        _error(errors, f"{prefix}: question leaks the answer")
    recomputed = audit_solve(row["query"], structured)
    if not _label_equal(recomputed, row["label"]):
        _error(errors, f"{prefix}: label does not recompute")
    return errors


def _by_id(docs: Sequence[Mapping]) -> dict[str, Mapping]:
    """Index documents by id."""
    return {doc["id"]: doc for doc in docs}


def _same_document(left: Mapping, right: Mapping, fields: Sequence[str]) -> bool:
    """Whether two documents agree on every selected field."""
    return all(left[field] == right[field] for field in fields)


def _changed_fields(left: Mapping, right: Mapping) -> list[str]:
    """Return the document fields that differ."""
    return [field for field in EDIT_FIELDS if left[field] != right[field]]


def audit_pair(rows: Sequence[dict], split: str) -> list[str]:
    """Audit one counterfactual pair and return its errors."""
    errors: list[str] = []
    if len(rows) != 2:
        return [f"{split}/{rows[0]['pair_id']}: pair does not hold two rows"]
    left, right = sorted(rows, key=lambda row: row["id"])
    prefix = f"{split}/{left['pair_id']}"
    for field in ("pair_kind", "family", "operation", "question", "query"):
        if left[field] != right[field]:
            _error(errors, f"{prefix}: pair rows differ on {field}")
    if left["edit"] is not None:
        _error(errors, f"{prefix}: the first row carries an edit")
    if left["pair_kind"] not in PAIR_KINDS:
        _error(errors, f"{prefix}: unknown pair kind")
        return errors
    left_docs, right_docs = _by_id(left["documents"]), _by_id(right["documents"])
    left_label = audit_solve(left["query"], left["documents"])
    right_label = audit_solve(right["query"], right["documents"])
    if not _label_equal(left_label, left["label"]) or not _label_equal(right_label, right["label"]):
        _error(errors, f"{prefix}: pair labels do not recompute")
    removed = sorted(set(left_docs) - set(right_docs))
    added = sorted(set(right_docs) - set(left_docs))
    changed = sorted(
        doc_id for doc_id in set(left_docs) & set(right_docs) if _changed_fields(left_docs[doc_id], right_docs[doc_id])
    )
    kind = left["pair_kind"]
    if kind == "support_removed":
        if len(removed) != 1 or added or changed:
            _error(errors, f"{prefix}: support_removed must remove exactly one document")
        elif left_docs[removed[0]]["role"] != "support":
            _error(errors, f"{prefix}: removed document was not a support")
        if left["label"]["status"] != ANSWERABLE or right["label"]["status"] != INSUFFICIENT:
            _error(errors, f"{prefix}: support_removed roles are wrong")
        if right["label"]["reason"] != "absent_record":
            _error(errors, f"{prefix}: support_removed reason is not absent_record")
        if right["edit"] is None or right["edit"].get("document") != (removed[0] if removed else None):
            _error(errors, f"{prefix}: support_removed edit metadata is wrong")
    elif kind == "detail_added":
        if removed or added or len(changed) != 1:
            _error(errors, f"{prefix}: detail_added must change exactly one document")
        else:
            before, after = left_docs[changed[0]], right_docs[changed[0]]
            if before["value"] is not None or after["value"] is None:
                _error(errors, f"{prefix}: detail_added must add a missing value")
            expected = {"body", "value"} | ({"event_date"} if before["kind"] == "date" else set())
            if set(_changed_fields(before, after)) != expected:
                _error(errors, f"{prefix}: detail_added changed more than its value and body")
            if right["edit"] is None or right["edit"].get("document") != changed[0]:
                _error(errors, f"{prefix}: detail_added edit metadata is wrong")
        if left["label"]["status"] != INSUFFICIENT or right["label"]["status"] != ANSWERABLE:
            _error(errors, f"{prefix}: detail_added roles are wrong")
        if left["label"]["reason"] != "missing_detail":
            _error(errors, f"{prefix}: detail_added reason is not missing_detail")
    elif kind == "conflict_added":
        if len(added) != 1 or removed or changed:
            _error(errors, f"{prefix}: conflict_added must add exactly one document")
        else:
            added_doc = right_docs[added[0]]
            target = left["query"]["targets"][0]
            if added_doc["entity"] != target["entity"] or added_doc["item"] != target["item"]:
                _error(errors, f"{prefix}: conflict document does not match the target")
            support = next(
                doc
                for doc in left_docs.values()
                if doc["entity"] == target["entity"] and doc["item"] == target["item"]
            )
            if added_doc["value"] == support["value"]:
                _error(errors, f"{prefix}: conflict document repeats the support value")
            if right["edit"] is None or right["edit"].get("document") != added[0]:
                _error(errors, f"{prefix}: conflict_added edit metadata is wrong")
        if left["label"]["status"] != ANSWERABLE or right["label"]["status"] != INSUFFICIENT:
            _error(errors, f"{prefix}: conflict_added roles are wrong")
        if right["label"]["reason"] != "conflict":
            _error(errors, f"{prefix}: conflict_added reason is not conflict")
    elif kind == "value_shift":
        if removed or added or len(changed) != 1:
            _error(errors, f"{prefix}: value_shift must change exactly one document")
        else:
            before, after = left_docs[changed[0]], right_docs[changed[0]]
            if before["value"] == after["value"]:
                _error(errors, f"{prefix}: value_shift did not change the value")
            if right["edit"] is None or right["edit"].get("document") != changed[0]:
                _error(errors, f"{prefix}: value_shift edit metadata is wrong")
        if left["label"]["status"] != ANSWERABLE or right["label"]["status"] != ANSWERABLE:
            _error(errors, f"{prefix}: value_shift roles are wrong")
        if left["label"]["citations"] != right["label"]["citations"]:
            _error(errors, f"{prefix}: value_shift changed the citations")
        if left["label"]["answer"] == right["label"]["answer"]:
            _error(errors, f"{prefix}: value_shift did not change the answer")
    else:
        if removed or added or len(changed) != 1:
            _error(errors, f"{prefix}: citation_shift must change exactly one document")
        else:
            before, after = left_docs[changed[0]], right_docs[changed[0]]
            if set(_changed_fields(before, after)) != {"entity", "body", "role"}:
                _error(errors, f"{prefix}: citation_shift changed unexpected fields")
            if after["role"] != "decoy":
                _error(errors, f"{prefix}: citation_shift did not demote the duplicate")
            if right["edit"] is None or right["edit"].get("document") != changed[0]:
                _error(errors, f"{prefix}: citation_shift edit metadata is wrong")
            if set(left["label"]["citations"]) != set(right["label"]["citations"]) | {changed[0]}:
                _error(errors, f"{prefix}: citation_shift citations are wrong")
        if left["label"]["status"] != ANSWERABLE or right["label"]["status"] != ANSWERABLE:
            _error(errors, f"{prefix}: citation_shift roles are wrong")
        if left["label"]["answer"] != right["label"]["answer"]:
            _error(errors, f"{prefix}: citation_shift changed the answer")
    return errors


def _ngrams(text: str) -> frozenset[tuple[str, ...]]:
    """Return the 13-word shingles of a prompt."""
    words = WORD.findall(text.lower())
    return frozenset(tuple(words[index : index + 13]) for index in range(max(0, len(words) - 12)))


def _jaccard(left: frozenset, right: frozenset) -> float:
    """Return the Jaccard similarity of two shingle sets."""
    union = len(left | right)
    return len(left & right) / union if union else 0.0


def _cross_split(rows_by_split: Mapping[str, Sequence[dict]]) -> dict:
    """Check document, question, noun and near-duplicate isolation across splits."""
    doc_ids: dict[str, tuple[str, str]] = {}
    questions: dict[str, tuple[str, str]] = {}
    bodies: dict[str, tuple[str, str]] = {}
    for split, rows in rows_by_split.items():
        for row in rows:
            owner = (split, row["pair_id"])
            for doc in row["documents"]:
                if doc["id"] in doc_ids and doc_ids[doc["id"]] != owner:
                    raise ValueError(f"document id {doc['id']} is reused across pairs")
                doc_ids[doc["id"]] = owner
                if doc["body"] in bodies and bodies[doc["body"]] != owner:
                    raise ValueError("document body is reused across pairs")
                bodies[doc["body"]] = owner
            if row["question"] in questions and questions[row["question"]] != owner:
                raise ValueError("question is reused across pairs")
            questions[row["question"]] = owner
    overlap = {}
    for noun in ("entity", "item", "unit"):
        per_split = {
            split: {doc[noun] for row in rows for doc in row["documents"]} for split, rows in rows_by_split.items()
        }
        shared = set()
        names = sorted(per_split)
        for index, left in enumerate(names):
            for right in names[index + 1 :]:
                shared |= per_split[left] & per_split[right]
        overlap[noun] = sorted(shared)
    shingles = {
        split: [_ngrams(row["messages"][1]["content"]) for row in rows] for split, rows in rows_by_split.items()
    }
    max_similarity = 0.0
    names = sorted(shingles)
    for index, left in enumerate(names):
        for right in names[index + 1 :]:
            for left_prompt in shingles[left]:
                for right_prompt in shingles[right]:
                    max_similarity = max(max_similarity, _jaccard(left_prompt, right_prompt))
    return {
        "document_ids": len(doc_ids),
        "questions": len(questions),
        "noun_overlap": overlap,
        "max_13gram_jaccard": max_similarity,
    }


def audit_corpus(rows_by_split: Mapping[str, Sequence[dict]]) -> dict:
    """Audit all splits and return a JSON report."""
    errors: list[str] = []
    pair_errors: list[str] = []
    split_stats = {}
    for split, rows in rows_by_split.items():
        for row in rows:
            errors.extend(audit_row(row, split))
        pairs: dict[str, list[dict]] = {}
        for row in rows:
            pairs.setdefault(row["pair_id"], []).append(row)
        for pair in pairs.values():
            pair_errors.extend(audit_pair(pair, split))
        answerable = sum(row["label"]["status"] == ANSWERABLE for row in rows)
        split_stats[split] = {
            "rows": len(rows),
            "pairs": len(pairs),
            "answerable": answerable,
            "insufficient": len(rows) - answerable,
            "answerable_rate": answerable / len(rows) if rows else None,
            "pair_kinds": dict(sorted(_count(row["pair_kind"] for row in rows).items())),
            "families": sorted({row["family"] for row in rows}),
            "sha256": hashlib.sha256(
                "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows).encode("utf-8")
            ).hexdigest(),
        }
        if not 0.6 <= split_stats[split]["answerable_rate"] <= 0.8:
            errors.append(f"{split}: answerable rate is outside 0.6 to 0.8")
        if any(count == 0 for count in split_stats[split]["pair_kinds"].values()):
            errors.append(f"{split}: a pair kind is missing")
    try:
        cross = _cross_split(rows_by_split)
    except ValueError as exc:
        errors.append(f"cross-split: {exc}")
        cross = {}
    if cross:
        for noun, values in cross["noun_overlap"].items():
            if values:
                errors.append(f"cross-split: {noun} names overlap: {values[:5]}")
        if cross["max_13gram_jaccard"] > 0.3:
            errors.append("cross-split: near-duplicate prompts exceed 0.3 Jaccard")
    test_rows = rows_by_split.get("test", [])
    baseline_scores = score.baselines(test_rows) if test_rows else {}
    if baseline_scores:
        if baseline_scores["oracle"]["joint_exact"] != 1.0:
            errors.append("baselines: oracle is not perfect")
        if baseline_scores["always_insufficient"]["valid"]:
            errors.append("baselines: always-insufficient is marked valid")
        best = max(metrics["joint_exact"] or 0.0 for policy, metrics in baseline_scores.items() if policy != "oracle")
        if best > 0.55:
            errors.append(f"baselines: a fixed policy scores {best:.3f} joint exact")
    return {
        "ok": not errors and not pair_errors,
        "errors": errors,
        "pair_errors": pair_errors,
        "splits": split_stats,
        "cross_split": cross,
        "baselines": dict(baseline_scores),
    }


def _count(values) -> dict:
    """Count values without importing a bag type."""
    counts: dict[str, int] = {}
    for value in values:
        counts[value] = counts.get(value, 0) + 1
    return counts


def contract_hashes(path: Path) -> dict:
    """Return the SHA-256 of every split file next to a contract."""
    contract = json.loads(Path(path).read_text(encoding="utf-8"))
    return {split: sha256_file(Path(path).parent / f"{split}.jsonl") for split in contract["splits"]}


def main() -> None:
    """Audit a generated directory and write the report."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    rows_by_split = {split: load_jsonl(args.data_dir / f"{split}.jsonl") for split in ("train", "dev", "test")}
    contract_path = args.data_dir / "contract.json"
    if contract_path.exists():
        contract = json.loads(contract_path.read_text(encoding="utf-8"))
        for split, digest in contract_hashes(contract_path).items():
            if contract["splits"][split]["sha256"] != digest:
                raise SystemExit(f"contract hash mismatch for {split}")
    report = audit_corpus(rows_by_split)
    text = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")
    sys.stdout.write(text)
    if not report["ok"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
