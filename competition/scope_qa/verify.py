"""Offline preflight for the ft-hf clean submission candidate.

Checks the manifest, the pinned source table, the compact result summary, the
repository limits, and that both data generators reproduce their declared SHA-256.
No network, GPU, model, token or write outside a temporary directory.
"""

import argparse
import hashlib
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SCOPE = ROOT / "competition" / "scope_qa"
FORBIDDEN_DATA_SUFFIXES = {
    ".jsonl",
    ".parquet",
    ".arrow",
    ".safetensors",
    ".bin",
    ".pt",
    ".pth",
    ".gguf",
    ".ckpt",
    ".npz",
    ".h5",
    ".pkl",
    ".pickle",
    ".tar",
    ".zip",
    ".gz",
    ".7z",
}
SECRET_PATTERNS = (
    re.compile(r"hf_[A-Za-z0-9]{20,}"),
    re.compile(r"sk-[A-Za-z0-9]{20,}"),
    re.compile(r"AKIA[0-9A-Z]{16}"),
    re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
)
MAX_FILE_BYTES = 10 * 1024 * 1024
PARTNER_FIXTURES = {
    'competition/partner_evidence/firecrawl/predictions.jsonl': 'eefe6bcf3d9ed96bf6ab66c83092307885da8b248e86b0a988cb6688491c2013',
    'competition/partner_evidence/firecrawl/prompts.jsonl': '640645d6dbd728c22006c648badcafd19e58d1824c9fb958c5d2400183c10579',
    'competition/partner_evidence/openrouter/data/items.jsonl': '4710c5b6eac9e56f56fccb309f67c8d034a0c9290652e9bd7d94c25176cbfa39',
    'competition/partner_evidence/openrouter/first_run/judge.jsonl': 'efe223c01c473bd867710c2b7e74d1e7adb52a0003d3eb419c2ce97a1bdd0559',
    'competition/partner_evidence/openrouter/first_run/requests.jsonl': '1febbf823ec1ac123217553f247525282f4e16cc4edeeede65f1f120ac2b9151',
    'competition/partner_evidence/openrouter/source_probe/base-predictions.jsonl': 'd2b31c9bedb20f45742609b67bcc3f74a31c37ed47d4247fd0c1cd33c0c18cb3',
    'competition/partner_evidence/openrouter/source_probe/probe.jsonl': '61ba2413be78347f978a06c1414a678636641dee83ec9c1b383803972b3d5344',
    'competition/partner_evidence/openrouter/source_probe/r2_adapter-predictions.jsonl': 'e0a00bdff60c39d0be1273f8d0c8ee8fdffb938435903e5c28e899a6fd338f5a',
}
EXPECTED_MANIFEST_KEYS = {
    "schema",
    "track",
    "partner_tracks",
    "title",
    "description",
    "base_commit",
    "run",
    "result",
    "optimization",
    "finetune",
    "partner",
    "final_review",
    "trajectories",
    "builds_on",
    "writeup",
    "artifacts",
    "agents",
    "notes",
    "limitations",
    "extra",
}


class Checker:
    def __init__(self):
        self.checks = []
        self.failures = []

    def check(self, condition, name, detail=""):
        record = {"name": name, "ok": bool(condition)}
        if detail:
            record["detail"] = detail
        self.checks.append(record)
        if not condition:
            self.failures.append(record)
        return bool(condition)

    def equal(self, actual, expected, name):
        return self.check(actual == expected, name, f"expected {expected!r}, got {actual!r}")


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_yaml(path):
    text = path.read_text(encoding="utf-8")
    try:
        import yaml  # noqa: PLC0415
    except ImportError:
        try:
            from ruamel.yaml import YAML  # noqa: PLC0415
        except ImportError as error:
            raise SystemExit(f"PyYAML or ruamel.yaml is required for the manifest check: {error}") from error
        return YAML(typ="safe").load(text)
    return yaml.safe_load(text)


def check_manifest(checker, manifest, results):
    checker.equal(set(manifest), EXPECTED_MANIFEST_KEYS, "manifest holds exactly the template keys")
    checker.equal(manifest.get("schema"), 1, "manifest schema is 1")
    checker.equal(manifest.get("track"), "ft-hf", "track is ft-hf")
    checker.equal(
        manifest.get("base_commit"),
        "e4048dd7cbbfbc71dacf58281fa0f9063675af9f",
        "base_commit is the official base",
    )
    checker.check(manifest.get("final_review") is False, "final_review is false")
    checker.equal(manifest.get("partner_tracks"), ["firecrawl", "openrouter"], "verified partner tracks")
    checker.equal(manifest.get("writeup"), "", "writeup is explicitly empty")
    checker.equal(manifest.get("finetune", {}).get("checkpoint", None), "", "checkpoint is explicitly empty")
    checker.equal(manifest.get("finetune", {}).get("dataset", None), "", "training dataset is explicitly empty")
    checker.equal(
        manifest.get("finetune", {}).get("eval_data"),
        "competition/scope_qa/r3/PROVENANCE.json",
        "eval_data points at the pinned generator record",
    )
    for key in ("command", "config"):
        checker.check(bool(manifest.get("run", {}).get(key)), f"run.{key} is set")
    checker.check(str(manifest.get("run", {}).get("command", "")).startswith("bash "), "run.command calls bash")
    checker.check(
        str(manifest.get("finetune", {}).get("eval_command", "")).startswith("python competition/scope_qa/replay_fixed.py "),
        "finetune.eval_command runs the fixed replay",
    )
    checker.check(
        str(manifest.get("finetune", {}).get("command", "")).startswith("bash "),
        "finetune.command calls bash",
    )
    for key in ("recipe", "dataset_code"):
        path = manifest.get("finetune", {}).get(key)
        checker.check(bool(path) and (ROOT / path).is_file(), f"finetune.{key} exists", str(path))
    for path in manifest.get("artifacts", []):
        checker.check((ROOT / path).is_file(), f"artifact exists: {path}")
    for path in (manifest.get("run", {}).get("config"), manifest.get("finetune", {}).get("recipe")):
        checker.check(bool(path) and (ROOT / path).is_file(), f"config path exists: {path}")

    result = manifest.get("result", {})
    checker.equal(result.get("baseline"), 0, "headline baseline is 0")
    checker.equal(result.get("value"), 46, "headline value is 46")
    checker.equal(result.get("seed"), 42, "result.seed is 42")
    replay = json.loads((SCOPE / "H100-REPLAY.json").read_text(encoding="utf-8"))
    checker.equal(replay["fixture_sha256"], results["data"]["eval"]["sha256"], "replay fixture SHA")
    runs = replay["results"]
    checker.equal(set(runs), {"42", "43", "44"}, "three fixed-checkpoint seeds")
    checker.equal(result.get("repeats"), len(runs), "repeat count matches the fixed-checkpoint receipt")
    points = {point["label"]: point for point in result.get("points", [])}
    checker.equal(len(points), 5, "five measured points use the paired metric")
    for seed, arms in runs.items():
        point = points.get(f"fixed seed-42 checkpoint, eval seed {seed}", {})
        checker.equal(point.get("baseline"), arms["base"]["pairs_correct"], f"seed {seed} baseline")
        checker.equal(point.get("value"), arms["adapter"]["pairs_correct"], f"seed {seed} adapter")
    checker.equal(points.get("supplementary checkpoint trained with seed 101", {}).get("value"), 42, "seed 101 point")
    checker.equal(points.get("supplementary checkpoint trained with seed 211", {}).get("value"), 44, "seed 211 point")
    checker.check("109/128" in manifest["notes"] and "116/128" in manifest["notes"], "GSM8K is a separate diagnostic")
    checker.equal(manifest.get("extra", {}).get("model"), results["model"]["id"], "extra.model matches results")
    checker.equal(manifest.get("extra", {}).get("r3_eval_sha256"), results["data"]["eval"]["sha256"], "extra R3 SHA")
    checker.equal(manifest.get("extra", {}).get("r2_train_sha256"), results["data"]["train"]["sha256"], "extra R2 SHA")
    checker.check(
        all(isinstance(value, str) for value in manifest.get("extra", {}).values()),
        "every extra value is a string",
    )


def check_sources(checker):
    document = json.loads((SCOPE / "sources.json").read_text(encoding="utf-8"))
    sources = document.get("sources", {})
    checker.equal(set(sources), {"r2_train", "r3_eval"}, "source table declares both splits")
    for name, spec in sources.items():
        checker.check(bool(re.fullmatch(r"[0-9a-f]{64}", spec.get("sha256", ""))), f"{name} SHA-256 is pinned")
        checker.check(spec.get("rows", 0) > 0, f"{name} row count is positive")
        public = spec.get("public")
        if public is None:
            checker.check(bool(spec.get("public_status")), f"{name} unpublished status is explicit")
        else:
            checker.check(
                bool(re.fullmatch(r"[0-9a-f]{40}", public.get("revision", ""))),
                f"{name} public revision is a commit",
            )
            checker.check(bool(public.get("repo")), f"{name} public repo is set")
            checker.check(bool(public.get("filename")), f"{name} public filename is set")


def check_results(checker, results):
    checker.equal(results.get("track"), "ft-hf", "results track")
    checker.equal(results.get("model", {}).get("id"), "Qwen/Qwen3-4B-Instruct-2507", "results model")
    checker.equal(
        results.get("model", {}).get("revision"),
        "cdbee75f17c01a7cc42f958dc650907174af0554",
        "results model revision",
    )
    arms = {arm["id"]: arm for arm in results.get("arms", [])}
    checker.equal(set(arms), {"base", "seed42", "seed101", "seed211"}, "four arms are summarized")
    for name, expected in (("base", 0), ("seed42", 46), ("seed101", 42), ("seed211", 44)):
        checker.equal(arms.get(name, {}).get("both_correct"), expected, f"results {name}")
        checker.equal(arms.get(name, {}).get("pair_count"), 96, f"results {name} pair count")
    checker.check(arms.get("seed42", {}).get("adapter_public") is None, "seed42 adapter has no public URL")
    checker.check(results.get("general_regression", {}).get("base", {}).get("correct") == 109, "GSM8K base")
    checker.check(results.get("general_regression", {}).get("seed42", {}).get("correct") == 116, "GSM8K seed42")
    checker.check(results.get("evaluation", {}).get("repeats_per_arm") == 1, "one evaluation per arm is recorded")
    checker.check(results.get("final_review") is False, "results final_review is false")
    checker.equal(sha256(SCOPE / "r2" / "sft.yaml"), results.get("recipe", {}).get("sha256"), "recipe SHA-256")
    checker.check(bool(results.get("evidence_source")), "evidence source is named")
    for key, value in results.get("evidence_sha256", {}).items():
        checker.check(
            isinstance(value, str) and bool(re.fullmatch(r"[0-9a-f]{64}", value)),
            f"evidence SHA-256 is pinned: {key}",
        )


def check_repository(checker):
    for path in ROOT.joinpath("competition").rglob("*"):
        if ".git" in path.parts or "__pycache__" in path.parts:
            continue
        if path.is_symlink():
            checker.check(False, f"no symlink: {path.relative_to(ROOT)}")
            continue
        if not path.is_file():
            continue
        relative = path.relative_to(ROOT)
        checker.check(path.stat().st_size <= MAX_FILE_BYTES, f"file under 10 MB: {relative}", str(path.stat().st_size))
        fixture_sha = PARTNER_FIXTURES.get(relative.as_posix())
        if fixture_sha:
            checker.equal(sha256(path), fixture_sha, f"pinned partner fixture: {relative}")
        else:
            checker.check(path.suffix.lower() not in FORBIDDEN_DATA_SUFFIXES, f"no data or weight file: {relative}")
        if path.suffix.lower() in {".py", ".sh", ".json", ".yaml", ".yml", ".md", ".jsonl"}:
            text = path.read_text(encoding="utf-8", errors="ignore")
            for pattern in SECRET_PATTERNS:
                checker.check(not pattern.search(text), f"no secret pattern in {relative}")
    for required in (
        ROOT / "scripts" / "benchmarks" / "reference" / "compare.py",
        ROOT / "competition" / "setup.sh",
        ROOT / "competition" / "submission.yaml",
    ):
        checker.check(required.is_file(), f"upstream file kept: {required.relative_to(ROOT)}")


def check_generators(checker):
    loader = SCOPE / "load_data.py"
    for source, filename in (("r2_train", "train.jsonl"), ("r3_eval", "test.jsonl")):
        with tempfile.TemporaryDirectory(prefix="ft-hf-verify-") as temporary:
            output = Path(temporary) / filename
            completed = subprocess.run(
                [sys.executable, str(loader), f"--source={source}", f"--output={output}", "--mode=generate"],
                capture_output=True,
                text=True,
            )
            if completed.returncode != 0:
                checker.check(False, f"{source} generator reproduces its SHA-256", completed.stderr.strip())
                continue
            summary = json.loads(completed.stdout)
            document = json.loads((SCOPE / "sources.json").read_text(encoding="utf-8"))
            expected = document["sources"][source]
            checker.equal(summary.get("sha256"), expected["sha256"], f"{source} generator reproduces its SHA-256")
            checker.equal(summary.get("rows"), expected["rows"], f"{source} generator row count")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="print the full check list as JSON")
    args = parser.parse_args()

    checker = Checker()
    manifest = load_yaml(ROOT / "competition" / "submission.yaml")
    results = json.loads((SCOPE / "results.json").read_text(encoding="utf-8"))

    check_manifest(checker, manifest, results)
    check_sources(checker)
    check_results(checker, results)
    check_repository(checker)
    check_generators(checker)

    paths = {
        "original": f"{results['model']['id']}@{results['model']['revision']}",
        "product": (
            "UNPUBLISHED: competition/submission.yaml finetune.checkpoint is empty "
            "and no adapter URL is claimed"
        ),
        "seed": "42 (primary); 101 and 211 are cross-seed checks",
        "train_rows": "generated or public-HF pinned: " + results["data"]["train"]["sha256"],
        "eval_rows": "generated or public-HF pinned: " + results["data"]["eval"]["sha256"],
    }
    report = {
        "ok": not checker.failures,
        "passed": len(checker.checks) - len(checker.failures),
        "failed": len(checker.failures),
        "paths": paths,
        "failures": checker.failures,
        "checks": checker.checks if args.json else None,
    }
    print(json.dumps(report, indent=2))
    raise SystemExit(0 if report["ok"] else 1)


if __name__ == "__main__":
    main()
