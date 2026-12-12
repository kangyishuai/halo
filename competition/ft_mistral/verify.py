"""Verify the packaged cold-chain artifact on CPU: data bytes, protocol pins, evidence arithmetic and manifest.

The verifier reads only files in this repository, plus an optional saved ``chat_template.jinja``. It starts no
model, opens no network connection unless ``--hub`` asks HuggingFace to confirm the pinned revision, and never
needs a credential. A failure exits nonzero and names the file or number that disagrees.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import tempfile
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter
from pathlib import Path

import coldchain
import protocol
import score

try:
    import yaml
except ImportError:  # a host without PyYAML verifies everything except the manifest
    yaml = None

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
EXPECTED = {
    "test": {"n": 192, "pairs": 96, "scope_pairs": 64, "range_pairs": 32},
    "dev": {"n": 48, "pairs": 24, "scope_pairs": 16, "range_pairs": 8},
}
DECODE = {
    "attn_implementation": "sdpa",
    "do_sample": False,
    "dtype": "bfloat16",
    "max_new_tokens": 64,
    "padding_side": "left",
}
# The recorded evidence is one deterministic greedy run per arm. Three independent repeats are still pending;
# raise this only with three saved runs, never by editing the manifest alone.
RECORDED_REPEATS = 1


def sha256_file(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def close(left, right, tolerance=1e-6):
    return abs(float(left) - float(right)) <= tolerance


def is_int(value):
    return isinstance(value, int) and not isinstance(value, bool)


def is_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def require(problems, condition, message):
    if not condition:
        problems.append(message)


def verify_data(data_dir):
    """Rebuild every split from ``coldchain.py`` and require the checked-in bytes to match."""
    problems = []
    manifest = json.loads((data_dir / "dataset_manifest.json").read_text(encoding="utf-8"))
    require(problems, manifest.get("version") == coldchain.GENERATOR_VERSION, "manifest generator version moved")
    require(problems, manifest.get("model") == protocol.MODEL, "manifest model differs from protocol.MODEL")
    require(
        problems, manifest.get("revision") == protocol.REVISION, "manifest revision differs from protocol.REVISION"
    )
    require(
        problems, manifest.get("seeds") == coldchain.SPLIT_SEEDS, "manifest seeds differ from coldchain.SPLIT_SEEDS"
    )
    require(
        problems,
        manifest.get("system_sha256") == protocol.sha256_text(protocol.SYSTEM),
        "manifest system_sha256 differs from the frozen system message",
    )
    require(
        problems,
        manifest.get("generator", {}).get("coldchain.py") == sha256_file(HERE / "coldchain.py"),
        "coldchain.py hash differs from the manifest; regenerate it",
    )
    require(
        problems,
        manifest.get("generator", {}).get("protocol.py") == sha256_file(HERE / "protocol.py"),
        "protocol.py hash differs from the manifest; regenerate it",
    )
    splits = {}
    for split in ("train", "dev", "test"):
        entry = manifest.get("splits", {}).get(split)
        if entry is None:
            problems.append(f"manifest has no {split} split")
            continue
        rows = coldchain.build_split(split, entry["pairs_expected"])
        with tempfile.TemporaryDirectory() as directory:
            generated_path = Path(directory) / f"{split}.jsonl"
            coldchain.write_rows(generated_path, rows)
            generated = generated_path.read_bytes()
        checked_in = (data_dir / f"{split}.jsonl").read_bytes()
        require(problems, generated == checked_in, f"{split}.jsonl differs from a fresh coldchain.py build")
        digest = hashlib.sha256(checked_in).hexdigest()
        require(problems, digest == entry.get("sha256"), f"{split}.jsonl sha256 differs from the manifest")
        require(problems, len(rows) == entry.get("rows"), f"{split} row count differs from the manifest")
        require(problems, sum(entry.get("forms", {}).values()) == len(rows), f"{split} form counts do not sum to rows")
        require(
            problems,
            sum(entry.get("pair_kinds", {}).values()) == len(rows),
            f"{split} pair-kind counts do not sum to rows",
        )
        scope_pairs = entry["pairs_expected"] * 2 // 3
        range_pairs = entry["pairs_expected"] - scope_pairs
        require(
            problems,
            entry.get("pair_kinds", {}).get("scope") == 2 * scope_pairs,
            f"{split} scope pair rows differ from two thirds of the pairs",
        )
        require(
            problems,
            entry.get("pair_kinds", {}).get("range") == 2 * range_pairs,
            f"{split} range pair rows differ from one third of the pairs",
        )
        splits[split] = {"rows": len(rows), "pairs": entry["pairs_expected"], "sha256": digest}
    return problems, {"splits": splits, "manifest_sha256": sha256_file(data_dir / "dataset_manifest.json")}


def check_comparison(report, expected, data_sha256):
    """Check one ``score.py compare`` report against its own aggregates and the frozen protocol."""
    problems = []
    n = report.get("n")
    require(problems, n == expected["n"], f"n is {n}, expected {expected['n']}")
    if n != expected["n"]:
        return problems
    for arm in ("base", "adapter"):
        summary = report.get(arm)
        if not isinstance(summary, dict) or not summary:
            problems.append(f"{arm} summary is missing")
            continue
        counts = summary.get("counts", {})
        correct = counts.get("correct", 0) + counts.get("correct_refusal", 0)
        require(problems, summary.get("correct") == correct, f"{arm}.correct is not the two correct outcomes")
        require(problems, summary.get("n") == n, f"{arm}.n differs from the report's n")
        require(problems, close(summary.get("accuracy"), correct / n), f"{arm}.accuracy is not correct/n")
        require(problems, sum(counts.values()) == n, f"{arm} outcome counts do not sum to n")
        refusal = summary.get("refusal")
        if not is_int(refusal):
            problems.append(f"{arm}.refusal is not an integer")
            continue
        require(
            problems,
            close(refusal * summary.get("correct_refusal_rate", -1), counts.get("correct_refusal", -1)),
            f"{arm}.correct_refusal_rate does not match its count over {refusal} refusal rows",
        )
        require(
            problems,
            close(refusal * summary.get("missed_refusal_rate", -1), counts.get("missed_refusal", -1)),
            f"{arm}.missed_refusal_rate does not match its count",
        )
        require(problems, summary.get("answerable") == n - refusal, f"{arm}.answerable is not n - refusal")
        require(
            problems,
            close((n - refusal) * summary.get("false_refusal_rate", -1), counts.get("false_refusal", -1)),
            f"{arm}.false_refusal_rate does not match its count",
        )
        require(
            problems,
            close(summary.get("format_error_rate", -1), counts.get("format_error", 0) / n),
            f"{arm}.format_error_rate does not match its count",
        )
        require(
            problems,
            is_int(summary.get("out_of_range")) and 0 <= summary["out_of_range"] <= n,
            f"{arm}.out_of_range is not a count in [0, n]",
        )
        require(
            problems,
            close(summary.get("out_of_range_rate", -1), summary.get("out_of_range", 0) / n),
            f"{arm}.out_of_range_rate does not match its count",
        )
        require(
            problems,
            is_int(summary.get("restricted_hits")) and 0 <= summary["restricted_hits"] <= n,
            f"{arm}.restricted_hits is not a count in [0, n]",
        )
        totals = Counter()
        for outcomes in summary.get("by_form", {}).values():
            totals.update(outcomes)
        require(
            problems,
            dict(totals) == {outcome: value for outcome, value in counts.items() if value},
            f"{arm}.by_form does not sum to the outcome counts",
        )
        totals = Counter()
        for outcomes in summary.get("by_pair_kind", {}).values():
            totals.update(outcomes)
        require(
            problems,
            dict(totals) == {outcome: value for outcome, value in counts.items() if value},
            f"{arm}.by_pair_kind does not sum to the outcome counts",
        )
        for kind, pair_key in (("scope", "scope_pairs"), ("range", "range_pairs")):
            require(
                problems,
                sum(summary.get("by_pair_kind", {}).get(kind, {}).values()) == 2 * summary.get(pair_key, -1),
                f"{arm}.{kind} rows are not twice {pair_key}",
            )
            require(
                problems,
                summary.get(pair_key) == expected[pair_key],
                f"{arm}.{pair_key} is not {expected[pair_key]}",
            )
            pairs = summary.get(pair_key, 0)
            consistency = summary.get(f"{kind}_pair_consistency", -1)
            both = consistency * pairs
            require(
                problems, close(both, round(both)), f"{arm}.{kind}_pair_consistency is not a pair count over pairs"
            )
            require(problems, 0 <= consistency <= 1, f"{arm}.{kind}_pair_consistency is outside [0, 1]")
            correct_rows = summary["by_pair_kind"][kind].get("correct", 0) + summary["by_pair_kind"][kind].get(
                "correct_refusal", 0
            )
            require(
                problems,
                2 * both <= correct_rows + 1e-9,
                f"{arm}.{kind}_pair_consistency implies more correct rows than the run has",
            )
    delta = report.get("delta")
    if not is_number(delta):
        problems.append("delta is missing or not a number")
        return problems
    require(
        problems,
        close(delta, report["adapter"]["accuracy"] - report["base"]["accuracy"]),
        "delta does not equal adapter accuracy minus base accuracy",
    )
    discordant = report.get("discordant", {})
    adapter_only = discordant.get("adapter_only")
    base_only = discordant.get("base_only")
    if not (is_int(adapter_only) and is_int(base_only)):
        problems.append("discordant counts are missing")
        return problems
    require(problems, adapter_only + base_only <= n, "discordant counts exceed n")
    require(problems, adapter_only - base_only == round(delta * n), "discordant difference does not match delta")
    require(problems, close(report.get("mcnemar_p", -1), score.mcnemar_exact(base_only, adapter_only)), "mcnemar_p")
    interval = report.get("bootstrap_delta_ci", {})
    require(
        problems,
        interval.get("low", 1) <= delta <= interval.get("high", -1),
        "delta lies outside its bootstrap interval",
    )
    require(
        problems,
        0 <= interval.get("low", -1) <= interval.get("high", 2) <= 1,
        "bootstrap interval is outside [0, 1]",
    )
    recorded = report.get("protocol", {})
    require(problems, recorded.get("model") == protocol.MODEL, "protocol model differs from protocol.MODEL")
    require(
        problems, recorded.get("revision") == protocol.REVISION, "protocol revision differs from protocol.REVISION"
    )
    require(
        problems,
        recorded.get("template_sha256") == protocol.TEMPLATE_SHA256,
        "protocol template_sha256 differs from protocol.TEMPLATE_SHA256",
    )
    require(problems, recorded.get("data_sha256") == data_sha256, "protocol data_sha256 differs from test.jsonl")
    require(problems, recorded.get("decode") == DECODE, "protocol decode settings differ from the frozen settings")
    return problems


def comparison_facts(report):
    return {
        "n": report["n"],
        "base_correct": report["base"]["correct"],
        "adapter_correct": report["adapter"]["correct"],
        "delta": report["delta"],
        "mcnemar_p": report["mcnemar_p"],
        "bootstrap_delta_ci": report["bootstrap_delta_ci"],
        "protocol": report["protocol"],
    }


def manifest_shape_problems(template, actual):
    """Require the template's key names and value types, allowing extra quoted keys only under ``extra``."""
    problems = []

    def walk(expected, observed, path):
        label = path or "<root>"
        if isinstance(expected, dict):
            if not isinstance(observed, dict):
                problems.append(f"{label} is not a mapping")
                return
            for key in expected:
                if key not in observed:
                    problems.append(f"{label}.{key} is missing")
            if path != "extra":
                for key in observed:
                    if key not in expected:
                        problems.append(f"{label}.{key} is not in the template")
            for key, value in expected.items():
                if key in observed:
                    walk(value, observed[key], f"{path}.{key}" if path else key)
        elif isinstance(expected, list):
            if not isinstance(observed, list):
                problems.append(f"{label} is not a list")
                return
            if expected:
                for index, item in enumerate(observed):
                    walk(expected[0], item, f"{label}[{index}]")
        elif isinstance(expected, bool):
            if not isinstance(observed, bool):
                problems.append(f"{label} is not a boolean")
        elif isinstance(expected, int):
            if isinstance(observed, bool) or not isinstance(observed, int):
                problems.append(f"{label} is not an unquoted integer")
        elif isinstance(expected, str):
            if not isinstance(observed, str):
                problems.append(f"{label} is not a string")
        elif expected is None:
            return

    walk(template, actual, "")
    return problems


# Pinned inputs are compared locally. Publication and access are checked separately.
FROZEN_SPLITS_AND_MODEL = {
    "checkpoint": "https://huggingface.co/kang0110/halo-ft-mistral-independent/tree/e2c62f4ff0f4f745cd9a45ce415504b3e790780f",
    "dataset": "https://huggingface.co/datasets/kang0110/halo-ft-mistral-independent/blob/1efba16ac9a64486319a1ff1647293d65817e9f7/train.jsonl",
    "eval_data": "https://huggingface.co/datasets/kang0110/halo-ft-mistral-independent/blob/1efba16ac9a64486319a1ff1647293d65817e9f7/test.jsonl"
}
WRITEUP_SHA256 = [
    "499010ea550bbd1ca2abe3820a0d11f648966d79c6da8bfb5effe22a06e4d1a1"
]


def release_problems(manifest):
    """Check the draft or the bound manifest without accessing any host."""
    errors = []
    final = manifest.get("final_review")
    fine = manifest.get("finetune", {})
    run = manifest.get("run", {})
    if type(final) is not bool:
        errors.append("final_review must be a boolean")
    if manifest.get("partner_tracks") != ["modal"] or "Modal" not in manifest.get("partner", {}).get("used", ""):
        errors.append("Modal coverage must be disclosed")
    if run.get("command") != "python -B competition/reproduce.py train" or run.get("config") != "competition/ft_mistral/recipe_60.yaml":
        errors.append("wrong training entry or configuration")
    if fine.get("command") != "bash competition/ft_mistral/run_pipeline.sh --train-only --out /tmp/ft-mistral-coldchain-60":
        errors.append("wrong training recipe command")
    if fine.get("eval_command") != "python -B competition/reproduce.py eval":
        errors.append("wrong single-model scoring command")
    if not (ROOT / "competition/reproduce.py").is_file():
        errors.append("missing reproduction entry")
    fields = FROZEN_SPLITS_AND_MODEL if final else {"checkpoint": "", "dataset": "", "eval_data": ""}
    for key, expected in fields.items():
        if fine.get(key) != expected:
            errors.append(f"unexpected finetune.{key}")
    note = manifest.get("writeup")
    post = fine.get("post")
    if final:
        if not isinstance(note, str) or hashlib.sha256(note.encode()).hexdigest() not in WRITEUP_SHA256:
            errors.append("writeup does not match a reviewed version")
        if not isinstance(post, str) or not re.fullmatch(r"https://x[.]com/[A-Za-z0-9_]{1,15}/status/[1-9][0-9]{0,20}", post):
            errors.append("missing or malformed X post address")
    elif note != "" or post != "":
        errors.append("unbound draft must not claim a writeup or post")
    return errors


def check_manifest(manifest, facts, template=None, data_splits=None, repeats=RECORDED_REPEATS):
    """Check the manifest against the recorded evidence and list the fields a final submission still needs."""
    problems = manifest_shape_problems(template, manifest) if template is not None else []
    require(problems, manifest.get("schema") == 1, "schema is not 1")
    require(problems, manifest.get("track") == "ft-mistral", "track is not ft-mistral")
    problems.extend(release_problems(manifest))
    require(problems, isinstance(manifest.get("final_review"), bool), "final_review is not a boolean")
    require(
        problems,
        isinstance(manifest.get("base_commit"), str) and len(manifest["base_commit"]) == 40,
        "base_commit is not 40 characters",
    )
    run = manifest.get("run", {})
    require(problems, run.get("gpus") == 1 and is_int(run.get("gpus")), "run.gpus is not 1")
    require(problems, run.get("hardware") == "H100", "run.hardware is not H100")
    require(problems, bool(run.get("command")), "run.command is empty")
    config = run.get("config")
    require(problems, bool(config) and (ROOT / config).is_file(), "run.config does not name an existing file")
    result = manifest.get("result", {})
    require(problems, is_int(result.get("baseline")), "result.baseline is not an unquoted integer")
    require(problems, is_int(result.get("value")), "result.value is not an unquoted integer")
    require(problems, result.get("baseline") == facts["base_correct"], "result.baseline is not the recorded base rows")
    require(problems, result.get("value") == facts["adapter_correct"], "result.value is not the recorded adapter rows")
    require(
        problems,
        is_int(result.get("repeats")) and result.get("repeats") == repeats,
        f"result.repeats is {result.get('repeats')!r}; the evidence is {repeats} deterministic runs per arm",
    )
    require(problems, is_int(result.get("seed")) and result.get("seed") == 42, "result.seed is not 42")
    require(problems, bool(result.get("metric")) and bool(result.get("unit")), "result metric or unit is empty")
    require(problems, bool(result.get("conditions")), "result.conditions is empty")
    require(
        problems, isinstance(result.get("points"), list) and len(result["points"]) >= 2, "result.points is incomplete"
    )
    finetune = manifest.get("finetune", {})
    for key in ("recipe", "dataset_code", "eval_command"):
        require(problems, bool(finetune.get(key)), f"finetune.{key} is empty")
    for key in ("recipe", "dataset_code"):
        value = finetune.get(key)
        require(problems, bool(value) and (ROOT / value).is_file(), f"finetune.{key} does not name an existing file")
    eval_data = finetune.get("eval_data")
    if eval_data and (ROOT / eval_data).is_file():
        require(
            problems,
            sha256_file(ROOT / eval_data) == facts["protocol"]["data_sha256"],
            "finetune.eval_data hash differs from the protocol",
        )
    elif eval_data:
        require(problems, eval_data == FROZEN_SPLITS_AND_MODEL["eval_data"], "finetune.eval_data differs from the fixed test")
        require(
            problems,
            facts["protocol"]["data_sha256"] == "57992a3e6ae4aabea5b0bfdc2614d1bc29bbe90b71751db617be7fa324682915",
            "test digest differs from the independent split",
        )
    extra = manifest.get("extra", {})
    require(problems, isinstance(extra, dict), "extra is not a mapping")
    for key, value in extra.items():
        require(problems, isinstance(value, str), f"extra.{key} is not a quoted string")
    expected_extra = {
        "model": protocol.MODEL,
        "model_revision": protocol.REVISION,
        "test_sha256": facts["protocol"]["data_sha256"],
        "template_sha256": protocol.TEMPLATE_SHA256,
        "system_sha256": protocol.sha256_text(protocol.SYSTEM),
        "training_seed": "42",
        "adapter_step": "60",
    }
    if data_splits is not None:
        expected_extra["train_sha256"] = data_splits["train"]["sha256"]
        expected_extra["dev_sha256"] = data_splits["dev"]["sha256"]
    for key, value in expected_extra.items():
        require(problems, extra.get(key) == value, f"extra.{key} differs from the measured value")
    artifacts = manifest.get("artifacts")
    require(problems, isinstance(artifacts, list) and artifacts, "artifacts is empty")
    for entry in artifacts or []:
        require(problems, (ROOT / entry).is_file(), f"artifact {entry} does not exist")
    required_artifacts = (
        [f"competition/artifacts/ft-mistral-independent/comparison-{seed}.json"
         for seed in (20300101, 20300102, 20300103)]
        if repeats == 3 else [
            "competition/artifacts/PROVENANCE.json",
            "competition/artifacts/ft-mistral-heldout/comparison.json",
            "competition/artifacts/ft-mistral-heldout/dev-comparison.json",
        ]
    )
    for required in required_artifacts:
        require(problems, required in (artifacts or []), f"artifacts does not list {required}")
    pending = []
    if not finetune.get("checkpoint"):
        pending.append("finetune.checkpoint: publish the adapter on the Hub and fill the link")
    if not finetune.get("dataset"):
        pending.append("finetune.dataset: publish the full training data on the Hub and fill the link")
    if not eval_data:
        pending.append("finetune.eval_data: publish and link the fixed independent test split")
    if not manifest.get("writeup"):
        pending.append("writeup: publish the writeup and fill the link")
    if not finetune.get("post"):
        pending.append("finetune.post: add the X post for the final submission")
    if manifest.get("final_review"):
        require(problems, bool(manifest.get("writeup")), "final_review is true without a writeup link")
        require(problems, bool(eval_data), "final_review is true without the fixed evaluation data link")
        require(
            problems, result.get("repeats") and result["repeats"] >= 3, "final_review is true without three repeats"
        )
    return {
        "checked": True,
        "final_review": manifest.get("final_review"),
        "pending": pending,
        "problems": problems,
    }


def verify_template(path):
    if path is None:
        return {"checked": False, "expected_sha256": protocol.TEMPLATE_SHA256}, []
    if not path.is_file():
        return {"checked": True, "path": str(path), "error": "missing"}, [f"template {path} does not exist"]
    digest = sha256_file(path)
    problems = []
    require(problems, digest == protocol.TEMPLATE_SHA256, f"template sha256 is {digest}, not protocol.TEMPLATE_SHA256")
    return {
        "checked": True,
        "path": str(path),
        "sha256": digest,
        "expected_sha256": protocol.TEMPLATE_SHA256,
    }, problems


def verify_artifacts(directory):
    path = directory / "PROVENANCE.json"
    if not path.is_file():
        return {"checked": False}, [f"artifact provenance {path} is missing"]
    provenance = json.loads(path.read_text(encoding="utf-8"))
    problems = []
    root = directory.resolve()
    for relative, digest in sorted(provenance.get("files", {}).items()):
        target = (directory / relative).resolve()
        if root != target and root not in target.parents:
            problems.append(f"artifact {relative} escapes {directory}")
            continue
        if not target.is_file():
            problems.append(f"artifact {relative} is missing")
            continue
        require(problems, sha256_file(target) == digest, f"artifact {relative} sha256 differs from PROVENANCE.json")
    return {"checked": True, "files": len(provenance.get("files", {})), "problems": problems}, problems


def verify_hub(model, revision):
    """Ask the public Hub API, without a token, which commit a revision currently names."""
    url = f"https://huggingface.co/api/models/{urllib.parse.quote(model, safe='/')}/revision/{revision}"
    request = urllib.request.Request(url, headers={"User-Agent": "halo-ft-mistral-verify"})
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except (urllib.error.URLError, TimeoutError, ValueError) as error:
        return {"checked": True, "ok": False, "error": str(error)}
    return {"checked": True, "ok": payload.get("sha") == revision, "sha": payload.get("sha")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=HERE / "data")
    parser.add_argument("--eval-data", type=Path, default=HERE / "data/independent-test.jsonl")
    parser.add_argument(
        "--comparison",
        type=Path,
        default=ROOT / "competition/artifacts/ft-mistral-independent/comparison-20300101.json",
    )
    parser.add_argument(
        "--dev-comparison",
        type=Path,
        default=ROOT / "competition/artifacts/ft-mistral-heldout/dev-comparison.json",
    )
    parser.add_argument("--manifest", type=Path, default=ROOT / "competition/submission.yaml")
    parser.add_argument("--no-manifest", action="store_true", help="skip manifest cross-checks for a fresh comparison")
    parser.add_argument("--manifest-template", type=Path)
    parser.add_argument("--template-file", type=Path)
    parser.add_argument("--artifacts", type=Path, default=ROOT / "competition/artifacts")
    parser.add_argument("--hub", action="store_true", help="also confirm the pinned revision with the public Hub API")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()

    data_problems, data_facts = verify_data(args.data_dir)
    test_report = json.loads(args.comparison.read_text(encoding="utf-8"))
    dev_report = json.loads(args.dev_comparison.read_text(encoding="utf-8"))
    test_sha = sha256_file(args.eval_data)
    test_problems = check_comparison(test_report, EXPECTED["test"], test_sha)
    dev_problems = check_comparison(dev_report, EXPECTED["dev"], data_facts["splits"]["dev"]["sha256"])
    template_report, template_problems = verify_template(args.template_file)
    artifacts_report, artifact_problems = verify_artifacts(args.artifacts)
    manifest_report = {"checked": False, "pending": [], "problems": []}
    if args.no_manifest:
        manifest_report["skipped"] = True
    elif yaml is None:
        manifest_report["error"] = "PyYAML is unavailable"
    else:
        manifest = yaml.safe_load(args.manifest.read_text(encoding="utf-8"))
        template = (
            yaml.safe_load(args.manifest_template.read_text(encoding="utf-8")) if args.manifest_template else None
        )
        repeats = 1
        if args.eval_data.name == "independent-test.jsonl":
            repeat_dir = args.artifacts / "ft-mistral-independent"
            for seed in (20300102, 20300103):
                repeat = json.loads((repeat_dir / f"comparison-{seed}.json").read_text())
                problems = check_comparison(repeat, EXPECTED["test"], test_sha)
                test_problems.extend(f"seed {seed}: {problem}" for problem in problems)
                facts = comparison_facts(repeat)
                original = comparison_facts(test_report)
                for key in ("base_correct", "adapter_correct", "protocol"):
                    require(test_problems, facts[key] == original[key], f"seed {seed}: {key} differs")
                repeats += 1
        manifest_report = check_manifest(manifest, comparison_facts(test_report), template, data_facts["splits"], repeats)
    hub_report = {"checked": False}
    hub_problems = []
    if args.hub:
        hub_report = verify_hub(protocol.MODEL, protocol.REVISION)
        if hub_report.get("checked") and not hub_report.get("ok"):
            hub_problems.append(f"Hub revision check failed: {hub_report.get('error', hub_report.get('sha'))}")
    problems = (
        data_problems
        + test_problems
        + dev_problems
        + template_problems
        + artifact_problems
        + manifest_report.get("problems", [])
        + hub_problems
    )
    report = {
        "ok": not problems,
        "problems": problems,
        "data": data_facts,
        "protocol": {
            "model": protocol.MODEL,
            "revision": protocol.REVISION,
            "template_sha256": protocol.TEMPLATE_SHA256,
        },
        "test": comparison_facts(test_report),
        "dev": comparison_facts(dev_report),
        "template": template_report,
        "artifacts": artifacts_report,
        "manifest": manifest_report,
        "hub": hub_report,
    }
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    sys.stdout.write(
        json.dumps(
            {
                "ok": report["ok"],
                "problems": problems,
                "test": {key: report["test"][key] for key in ("n", "base_correct", "adapter_correct", "delta")},
                "dev": {key: report["dev"][key] for key in ("n", "base_correct", "adapter_correct", "delta")},
                "pending": manifest_report.get("pending", []),
            },
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )
    raise SystemExit(0 if report["ok"] else 1)


if __name__ == "__main__":
    main()
