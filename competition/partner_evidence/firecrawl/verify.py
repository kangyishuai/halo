"""Recompute the saved paired results directly from the fictional tables."""
import json
import re
from collections import Counter
from hashlib import sha256
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PROMPT_SHA = "640645d6dbd728c22006c648badcafd19e58d1824c9fb958c5d2400183c10579"
PREDICTION_SHA = "eefe6bcf3d9ed96bf6ab66c83092307885da8b248e86b0a988cb6688491c2013"
FIELDS = re.compile(r"^([^:]+): (\w+)=(-?\d+)$")
OPS = {
    "Convert annual payroll to dollars.": ("PAYANN",),
    "Convert first-quarter payroll to dollars.": ("PAYQTR1",),
    "Give employee count minus establishment count.": ("EMP", "ESTAB"),
}


def read(path, expected):
    content = path.read_bytes()
    if sha256(content).hexdigest() != expected:
        raise ValueError(f"Digest mismatch: {path.name}")
    return [json.loads(line) for line in content.splitlines()]


def answer(text):
    lines = text.splitlines()
    selection = re.fullmatch(r"In-scope tables: (.+)\.", lines[0]).group(1).split(", ")
    rows = {}
    for line in lines[2:-1]:
        table, field, value = FIELDS.fullmatch(line).groups()
        if table in selection:
            rows[field] = int(value)
    operands = OPS[lines[-1].removeprefix("Question: ")]
    if not all(field in rows for field in operands):
        return "OUT_OF_SCOPE"
    if len(operands) == 1:
        return str(rows[operands[0]] * 1000)
    return str(rows["EMP"] - rows["ESTAB"])


fixtures = read(ROOT / "prompts.jsonl", PROMPT_SHA)
predictions = {row["id"]: row for row in read(ROOT / "predictions.jsonl", PREDICTION_SHA)}
source = json.loads((ROOT / "source-check.json").read_text())
prefix = "Official CBP dictionary:\n" + "".join(f"{field}: {value}.\n" for field, value in source["fields"].items())
assert len(fixtures) == len(predictions) == 24
assert [row["id"] for row in fixtures] == list(predictions)
prompts = {row["id"]: row["prompt"] for row in fixtures}
groups = ("without", "with")
metrics = {key: Counter(total=0, correct=0, numeric=0, refusal=0, truncated=0) for key in groups}
paired = Counter()
for item in fixtures:
    if not item["id"].endswith("-without"):
        continue
    key = item["id"].removesuffix("-without")
    expected = answer(item["prompt"])
    assert prompts[f"{key}-with"] == prefix + item["prompt"]
    without, with_fields = [predictions[f"{key}-{condition}"] for condition in groups]
    for field in ("model", "revision", "decode", "template_sha256", "backend"):
        assert without[field] == with_fields[field]
    assert without["input_sha256"] != with_fields["input_sha256"]
    matches = []
    for condition, row in zip(groups, (without, with_fields)):
        stats = metrics[condition]
        matched = row["response"].strip() == expected and not row["truncated"]
        stats["total"] += 1
        stats["correct"] += matched
        stats["truncated"] += row["truncated"]
        stats["refusal" if expected == "OUT_OF_SCOPE" else "numeric"] += matched
        matches.append(matched)
    paired[("correct" if matches[0] else "wrong") + "→" + ("correct" if matches[1] else "wrong")] += 1
assert all(metric["total"] == 12 for metric in metrics.values())
print(json.dumps({"metrics": metrics, "paired": paired}, ensure_ascii=False, indent=2))
