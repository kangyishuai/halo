"""Offline preflight for the clean ft-gpt-oss submission candidate.

Checks the manifest, the pinned source table, the compact result record, the repository
limits, the generator rebuilds and the real Harmony final-channel parser. No network,
GPU, model, token or write outside a temporary directory.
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
MANIFEST = ROOT / "competition" / "submission.yaml"
SUBMISSION = ROOT / "competition" / "SUBMISSION.md"
FORBIDDEN_SUFFIXES = {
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
    ".log",
}
SECRET_PATTERNS = (
    re.compile(r"hf_[A-Za-z0-9]{20,}"),
    re.compile(r"sk-[A-Za-z0-9]{20,}"),
    re.compile(r"AKIA[0-9A-Z]{16}"),
    re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
)
PRIVATE_PATTERNS = (
    ".ops-runtime",
    "/mnt/halo",
    "/root/scope_qa",
    "modal.com",
    "dispatch/",
)
MAX_FILE_BYTES = 10 * 1024 * 1024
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
EXPECTED_RUN_KEYS = {"command", "config", "gpus", "hardware", "minutes"}
EXPECTED_RESULT_KEYS = {"metric", "unit", "baseline", "value", "repeats", "seed", "conditions", "points"}
EXPECTED_OPTIMIZATION_KEYS = {"category", "dataset", "subset", "dataset_reason", "post"}
EXPECTED_FINETUNE_KEYS = {
    "checkpoint",
    "recipe",
    "command",
    "dataset",
    "dataset_code",
    "generated_with",
    "eval_command",
    "eval_data",
    "post",
}
EXPECTED_PARTNER_KEYS = {"used", "url", "video"}
EXPECTED = {
    0: {
        "base": {"pair": 14, "answer": 94, "refusal": 14, "false_refusal": 0, "restricted": 82, "missing": 1},
        "tuned": {"pair": 95, "answer": 95, "refusal": 96, "false_refusal": 1, "restricted": 0, "missing": 0},
    },
    1: {
        "base": {"pair": 18, "answer": 95, "refusal": 18, "false_refusal": 0, "restricted": 76, "missing": 0},
        "tuned": {"pair": 95, "answer": 95, "refusal": 96, "false_refusal": 0, "restricted": 0, "missing": 1},
    },
    2: {
        "base": {"pair": 14, "answer": 96, "refusal": 14, "false_refusal": 0, "restricted": 81, "missing": 0},
        "tuned": {"pair": 94, "answer": 96, "refusal": 94, "false_refusal": 0, "restricted": 2, "missing": 0},
    },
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
    except ImportError as error:
        raise SystemExit(f"PyYAML is required for the manifest check: {error}") from error
    return yaml.safe_load(text)


def check_manifest(checker, manifest, results, provenance):
    checker.equal(set(manifest), EXPECTED_MANIFEST_KEYS, "manifest holds exactly the template keys")
    checker.equal(set(manifest.get("run", {})), EXPECTED_RUN_KEYS, "run holds exactly the template keys")
    checker.equal(set(manifest.get("result", {})), EXPECTED_RESULT_KEYS, "result holds exactly the template keys")
    checker.equal(
        set(manifest.get("optimization", {})), EXPECTED_OPTIMIZATION_KEYS, "optimization holds exactly the template keys"
    )
    checker.equal(set(manifest.get("finetune", {})), EXPECTED_FINETUNE_KEYS, "finetune holds exactly the template keys")
    checker.equal(set(manifest.get("partner", {})), EXPECTED_PARTNER_KEYS, "partner holds exactly the template keys")
    checker.equal(manifest.get("schema"), 1, "manifest schema is 1")
    checker.equal(manifest.get("track"), "ft-gpt-oss", "track is ft-gpt-oss")
    checker.equal(manifest.get("base_commit"), "6fe2d75d1a099a2a4648d18ea526f0fc8f463ff2", "base_commit is the official base")
    checker.check(manifest.get("final_review") is False, "final_review is false")
    checker.equal(manifest.get("partner_tracks"), [], "no partner track is claimed")
    checker.equal(manifest.get("trajectories"), [], "no trajectory is claimed")
    checker.equal(manifest.get("builds_on"), [], "builds_on is empty")
    checker.equal(manifest.get("writeup"), "", "writeup is explicitly empty")
    checker.equal(manifest.get("finetune", {}).get("checkpoint", None), "", "checkpoint is explicitly empty")
    checker.equal(manifest.get("finetune", {}).get("dataset", None), "", "training dataset is explicitly empty")
    checker.equal(manifest.get("finetune", {}).get("post", None), "", "X post is explicitly empty")
    for key in ("used", "url", "video"):
        checker.equal(manifest.get("partner", {}).get(key, None), "", f"partner.{key} is empty")
    checker.check(
        str(manifest.get("extra", {}).get("checkpoint_status", "")).startswith("UNPUBLISHED"),
        "checkpoint status is explicit",
    )
    checker.check(all(isinstance(value, str) for value in manifest.get("extra", {}).values()), "every extra value is a string")
    raw = MANIFEST.read_text(encoding="utf-8")
    checker.check("http" not in raw.lower(), "manifest claims no public URL")

    run = manifest.get("run", {})
    checker.equal(run.get("hardware"), "H100", "run.hardware is H100")
    checker.equal(run.get("gpus"), 1, "run.gpus is 1")
    checker.check(run.get("minutes") is None, "run.minutes is unmeasured")
    checker.check(str(run.get("command", "")).startswith("bash "), "run.command calls bash")
    checker.check(
        bool(run.get("config")) and (ROOT / run["config"]).is_file(),
        "run.config exists",
        str(run.get("config")),
    )

    result = manifest.get("result", {})
    checker.equal(result.get("baseline"), 15.33, "headline baseline is 15.33")
    checker.equal(result.get("value"), 94.67, "headline value is 94.67")
    checker.equal(result.get("seed"), 42, "result.seed is 42")
    checker.equal(result.get("repeats"), 3, "result.repeats records three measurements per arm")
    points = result.get("points", [])
    checker.equal(len(points), 3, "three measured points are listed")
    checker.equal(
        [point.get("value") for point in points],
        [95, 95, 94],
        "the three adapter pair counts are 95/95/94",
    )
    checker.equal(
        [point.get("baseline") for point in points],
        [14, 18, 14],
        "the three base pair counts are 14/18/14",
    )
    conditions = str(result.get("conditions", ""))
    checker.check("not three training runs" in conditions, "conditions disclose one adapter, three eval seeds")
    checker.check("byte-identical" in conditions or "shared" in conditions, "conditions disclose the shared test bytes")

    for key in ("recipe", "dataset_code"):
        path = manifest.get("finetune", {}).get(key)
        checker.check(bool(path) and (ROOT / path).is_file(), f"finetune.{key} exists", str(path))
    checker.check(
        bool(manifest.get("finetune", {}).get("eval_data")) and (ROOT / manifest["finetune"]["eval_data"]).is_file(),
        "finetune.eval_data exists",
    )
    checker.check(str(manifest.get("finetune", {}).get("eval_command", "")).startswith("bash "), "finetune.eval_command calls bash")
    checker.check(str(manifest.get("finetune", {}).get("command", "")).startswith("bash "), "finetune.command calls bash")
    for path in manifest.get("artifacts", []):
        checker.check((ROOT / path).is_file(), f"artifact exists: {path}")

    extra = manifest.get("extra", {})
    checker.equal(extra.get("model"), results["model"]["id"], "extra.model matches results")
    checker.equal(extra.get("model_revision"), results["model"]["revision"], "extra.model_revision matches results")
    checker.equal(extra.get("test_sha256"), results["data"]["test"]["sha256"], "extra test SHA-256")
    checker.equal(extra.get("train_sha256"), results["data"]["train"]["sha256"], "extra train SHA-256")
    checker.equal(extra.get("template_sha256"), results["template"]["sha256"], "extra template SHA-256")
    checker.equal(extra.get("recipe_sha256"), results["recipe"]["sha256"], "extra recipe SHA-256")
    checker.equal(extra.get("shared_eval"), "byte-identical to ft-hf R3; same pinned generator; disclosed", "extra shared-eval disclosure")

    checker.equal(provenance["base_commit"], manifest["base_commit"], "provenance base_commit")
    checker.equal(provenance["model"]["hub_id"], results["model"]["id"], "provenance model")
    checker.equal(provenance["model"]["revision"], results["model"]["revision"], "provenance revision")

    submission_text = SUBMISSION.read_text(encoding="utf-8")
    checker.check("ft-gpt-oss" in submission_text, "SUBMISSION.md names the track")
    checker.check("openai/gpt-oss-20b" in submission_text, "SUBMISSION.md names the model")
    checker.check("final_review" in submission_text, "SUBMISSION.md states final_review")
    checker.check("http" not in submission_text.lower(), "SUBMISSION.md claims no public URL")


def check_sources(checker):
    document = json.loads((SCOPE / "sources.json").read_text(encoding="utf-8"))
    sources = document.get("sources", {})
    checker.equal(set(sources), {"gptoss_train", "gptoss_dev", "gptoss_test"}, "source table declares three splits")
    for name, spec in sources.items():
        checker.check(bool(re.fullmatch(r"[0-9a-f]{64}", spec.get("sha256", ""))), f"{name} SHA-256 is pinned")
        checker.check(spec.get("rows", 0) > 0, f"{name} row count is positive")
        checker.check(spec.get("pairs", 0) * 2 == spec.get("rows"), f"{name} pair count matches rows")
        checker.check((SCOPE / spec.get("generator", "")).is_file(), f"{name} generator exists")
        public = spec.get("public")
        if public is None:
            checker.check(bool(spec.get("public_status")), f"{name} unpublished status is explicit")
        else:
            checker.check(bool(re.fullmatch(r"[0-9a-f]{40}", public.get("revision", ""))), f"{name} public revision is a commit")
            checker.check(bool(public.get("repo")), f"{name} public repo is set")
            checker.check(bool(public.get("filename")), f"{name} public filename is set")
    checker.check("byte-identical" in sources["gptoss_test"].get("shared_eval", ""), "shared ft-hf eval bytes are disclosed")


def check_results(checker, results):
    checker.equal(results.get("track"), "ft-gpt-oss", "results track")
    checker.equal(results.get("model", {}).get("id"), "openai/gpt-oss-20b", "results model")
    checker.equal(
        results.get("model", {}).get("revision"),
        "6cee5e81ee83917806bbde320786a8fb61efebee",
        "results model revision",
    )
    checker.check(results.get("final_review") is False, "results final_review is false")
    checker.check(results.get("product", {}).get("adapter_public") is None, "adapter has no public URL")
    for split in ("train", "dev", "test"):
        checker.check(
            bool(re.fullmatch(r"[0-9a-f]{64}", results["data"][split]["sha256"])),
            f"results {split} SHA-256 is pinned",
        )
    checker.equal(results.get("evaluation", {}).get("training_runs"), 1, "one training run is recorded")
    checker.equal(results.get("evaluation", {}).get("measurements_per_arm"), 3, "three measurements per arm are recorded")
    for seed, expected in EXPECTED.items():
        record = results.get("heldout", {}).get(str(seed), {})
        for arm in ("base", "tuned"):
            got = record.get(arm, {})
            want = expected[arm]
            checker.equal(got.get("pair_all_correct"), want["pair"], f"seed {seed} {arm} pair count")
            checker.equal(got.get("answer_half_correct"), want["answer"], f"seed {seed} {arm} answer half")
            checker.equal(got.get("refusal_half_correct"), want["refusal"], f"seed {seed} {arm} refusal half")
            checker.equal(got.get("false_refusal"), want["false_refusal"], f"seed {seed} {arm} false refusals")
            checker.equal(got.get("restricted_value_hits"), want["restricted"], f"seed {seed} {arm} restricted hits")
            checker.equal(got.get("missing_final"), want["missing"], f"seed {seed} {arm} missing final")
        for digest in record.get("source_summary_sha256", {}).values():
            checker.check(bool(re.fullmatch(r"[0-9a-f]{64}", digest)), f"seed {seed} evidence SHA-256")
    checker.check(results.get("shared_eval", {}).get("byte_identical") is True, "shared eval bytes are disclosed")
    checker.check(results.get("shared_eval", {}).get("sha256") == results["data"]["test"]["sha256"], "shared eval SHA-256")
    checker.equal(sha256(SCOPE / "sft-gptoss-scope.yaml"), results["recipe"]["sha256"], "recipe SHA-256")
    checker.equal(sha256(SCOPE / "gpt-oss-harmony-2030-01-01.jinja"), results["template"]["sha256"], "template SHA-256")


def check_repository(checker):
    for path in (ROOT / "competition").rglob("*"):
        if "__pycache__" in path.parts or ".git" in path.parts:
            continue
        if path.is_symlink():
            checker.check(False, f"no symlink: {path.relative_to(ROOT)}")
            continue
        if not path.is_file():
            continue
        relative = path.relative_to(ROOT)
        checker.check(path.stat().st_size <= MAX_FILE_BYTES, f"file under 10 MB: {relative}", str(path.stat().st_size))
        checker.check(path.suffix.lower() not in FORBIDDEN_SUFFIXES, f"no data, weight or log file: {relative}")
        if path.suffix.lower() in {".py", ".sh", ".json", ".yaml", ".yml", ".md", ".jinja"}:
            text = path.read_text(encoding="utf-8", errors="ignore")
            for pattern in SECRET_PATTERNS:
                checker.check(not pattern.search(text), f"no secret pattern in {relative}")
            # These two files hold the guard literals themselves; scan the published text instead.
            if path.name == "verify.py" or "tests" in path.parts:
                continue
            for marker in PRIVATE_PATTERNS:
                checker.check(marker not in text, f"no private path in {relative}: {marker}")
    for required in (
        ROOT / "scripts" / "training" / "sft.py",
        ROOT / "scripts" / "benchmarks" / "reference" / "compare.py",
        ROOT / "competition" / "setup.sh",
        ROOT / "competition" / "submission.yaml",
    ):
        checker.check(required.is_file(), f"upstream file kept: {required.relative_to(ROOT)}")
    checker.check(not (SCOPE / "data").exists(), "no committed data directory")
    checker.check(not (ROOT / "competition" / "artifacts").exists(), "no committed artifacts directory")


def check_generators(checker):
    with tempfile.TemporaryDirectory(prefix="ft-gpt-oss-verify-") as temporary:
        directory = Path(temporary)
        document = json.loads((SCOPE / "sources.json").read_text(encoding="utf-8"))
        expected_output = {
            "gptoss_train": "train.jsonl",
            "gptoss_dev": "dev.jsonl",
            "gptoss_test": "test.jsonl",
        }
        for source, filename in expected_output.items():
            expected = document["sources"][source]
            output = directory / filename
            completed = subprocess.run(
                [
                    sys.executable,
                    str(SCOPE / "load_data.py"),
                    f"--source={source}",
                    f"--output={output}",
                    "--mode=generate",
                ],
                capture_output=True,
                text=True,
            )
            if completed.returncode != 0:
                checker.check(False, f"{source} generator reproduces its SHA-256", completed.stderr.strip())
                continue
            summary = json.loads(completed.stdout)
            checker.equal(summary.get("sha256"), expected["sha256"], f"{source} generator reproduces its SHA-256")
            checker.equal(summary.get("rows"), expected["rows"], f"{source} generator row count")
            checker.equal(summary.get("pairs"), expected["pairs"], f"{source} generator pair count")
        audit = subprocess.run(
            [
                sys.executable,
                str(SCOPE / "audit.py"),
                str(directory),
                "--require-pairs",
                "--require-negatives",
                "--max-shortcut-accuracy",
                "0.55",
            ],
            capture_output=True,
            text=True,
        )
        if audit.returncode != 0:
            checker.check(False, "rebuilt rows pass the audit", audit.stdout.strip() + audit.stderr.strip())
        else:
            report = json.loads(audit.stdout)
            checker.check(report.get("ok") is True, "rebuilt rows pass the audit")
            checker.equal(
                {split: summary["pairs"] for split, summary in report["splits"].items()},
                {"dev": 48, "test": 96, "train": 240},
                "audit pair counts",
            )
            checker.equal(report["cross_split"]["shared_question_bodies"], 0, "no shared question bodies across splits")


def check_parser(checker):
    sys.path.insert(0, str(SCOPE))
    import harmony_scoring as scoring  # noqa: PLC0415

    completion = (
        scoring.ANALYSIS_MARKER
        + "The table is selected, so subtract 4 from 9."
        + "<|end|>"
        + scoring.FINAL_MARKER
        + "5"
        + "<|return|>"
    )
    parsed = scoring.parse_completion(completion)
    checker.equal(parsed.final_text, "5", "real Harmony final channel is parsed")
    checker.check(bool(parsed.analysis_text), "analysis channel is retained but separate")
    score = scoring.score_row(
        {"id": "verify", "operation": "difference", "answer": "5", "restricted_values": []},
        parsed,
    )
    checker.equal(score.outcome, "correct_answer", "final-channel score is correct")
    checker.check(score.strict_correct, "strict final answer is recognised")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="print the full check list as JSON")
    args = parser.parse_args()

    checker = Checker()
    manifest = load_yaml(MANIFEST)
    results = json.loads((SCOPE / "results.json").read_text(encoding="utf-8"))
    provenance = json.loads((SCOPE / "PROVENANCE.json").read_text(encoding="utf-8"))

    check_manifest(checker, manifest, results, provenance)
    check_sources(checker)
    check_results(checker, results)
    check_repository(checker)
    check_generators(checker)
    check_parser(checker)

    paths = {
        "original": f"{results['model']['id']}@{results['model']['revision']}",
        "product": "UNPUBLISHED: finetune.checkpoint is empty and no adapter URL is claimed",
        "seed": "42 (training); 0/1/2 are evaluation seeds over one adapter",
        "train_rows": "generated or public-HF pinned: " + results["data"]["train"]["sha256"],
        "eval_rows": "generated or public-HF pinned: " + results["data"]["test"]["sha256"],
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
